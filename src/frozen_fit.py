import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from feature_math import OLD_NAMES
from recipes import masked_recipe_context
from routing import from_logits
from scoring_math import compact_residuals, crps_residuals as CRPS, distribution_errors, fuse
from stage import require as check


ROSTER = range(10)
BUDGETS = ()
STATIC_K = (2, 3, 5, 10)
TRAIN_K = (10, 2, 3, 5)
SEEDS = (2021, 2022, 2023)


def train_grams(scorer, part, block_size=32):
    grams, distances = [], []
    for start in range(0, len(part["y"]), block_size):
        lead = slice(start, start + block_size)
        quantiles, truth, mask, scale = (np.ascontiguousarray(part[key][lead]) for key in ("q", "y", "mask", "scales"))
        gram, _, _, _, _ = scorer.kernel.grams(quantiles, truth, mask, scale)
        _, distance, _, _, _ = scorer.kernel.grams(quantiles, None, np.ones_like(mask), scale)
        grams.append(gram)
        distances.append(distance)
    return np.concatenate(grams), np.concatenate(distances)


def metric_ratio(values, base):
    return [float(value / denom) if denom > 0 else (1. if value == 0 else None)
            for value, denom in zip(values, base, strict=True)]


def geometric(values):
    if any(value is None for value in values):
        return None
    if any(value == 0. for value in values):
        return 0.
    return float(np.exp(np.log(values).mean()))


def fixed_single(scorer, part):
    truth, mask, scales = (part[key] for key in ("y", "mask", "scales"))
    count = len(truth)
    members = part["q"].shape[2]
    equal, _ = fuse(part["q"], np.full((count, members), 1. / members), scorer)
    base, _ = scorer.stage.config_scores(scorer.rows(equal, truth, mask, scales))
    scores = []
    for curve in np.moveaxis(part["q"], 2, 0):
        absolute, _ = scorer.stage.config_scores(scorer.rows(curve, truth, mask, scales))
        scores.append(geometric(metric_ratio(absolute, base)))
    check(all(value is not None for value in scores), "Train fixed single comparison has an undefined denominator")
    return int(np.argmin(scores)), scores


def fit_static(stage, part, budget=None):
    windows, leads = np.nonzero(part["mask"])
    residuals = ((part["q"][windows, leads] - part["y"][windows, leads, None, None])
                 / part["scales"][windows, None, None]).transpose(0, 2, 1)
    residuals = torch.from_numpy(np.ascontiguousarray(residuals)).flatten(0, 1)
    lead_weights = torch.from_numpy(1. / (len(part["y"]) * part["mask"].sum(axis=1)[windows]))
    bias = nn.Parameter(torch.zeros(part["q"].shape[2], dtype=torch.float64))
    masks = STATIC_K if budget is None else (budget,)
    multiplier = bias.new_tensor((.25, .25, .25, 1.) if budget is None else (1.,))
    optimizer = torch.optim.Adam([bias], lr=.05)
    best_loss, best, best_step = float("inf"), None, None
    for step in range(301):
        optimizer.zero_grad(set_to_none=True)
        weights = torch.stack([stage.masked_weights(bias, width) for width in masks], dim=1)
        mass = weights.detach().requires_grad_(step < 300)
        current = 0.
        for start in range(0, len(lead_weights), 32768):
            block = slice(start, start + 32768)
            lead_block = slice(block.start * 9, block.stop * 9)
            errors = (residuals[lead_block] @ mass).reshape(-1, 9, len(masks)).transpose(1, 2)
            loss = (CRPS(torch, errors) @ multiplier) @ lead_weights[block]
            current += float(loss.detach())
            if step < 300:
                loss.backward()
        if current < best_loss:
            best_loss, best, best_step = current, bias.detach().tolist(), step
        if step < 300:
            weights.backward(mass.grad)
            optimizer.step()
            with torch.no_grad():
                bias.sub_(bias.mean())
    check(best is not None and np.isfinite(best_loss), "Nonfinite fixed-group calibration")
    result = {"bias": best, "objective": best_loss, "step": best_step}
    if budget is not None:
        result["training_masks"] = [budget]
    return result


class CenteredRouter(nn.Module):
    def __init__(self, models=len(ROSTER)):
        super().__init__()
        inputs = len(OLD_NAMES)
        base, first, last = nn.Linear(inputs, models), nn.Linear(inputs, 32), nn.Linear(32, models)
        self.linear = nn.Parameter(torch.zeros_like(base.weight.T))
        self.first = nn.Parameter(first.weight.T.detach())
        self.first_bias = nn.Parameter(first.bias.detach())
        self.last = nn.Parameter(torch.zeros_like(last.weight.T))

    def hidden(self, features):
        return F.gelu(features @ self.first + self.first_bias)

    def correction(self, centered, centered_hidden):
        return centered @ self.linear + centered_hidden @ self.last


def mean_hidden(model, features, blocks):
    return torch.stack([model.hidden(features[block]).double().mean(0).float() for block in blocks])


def router_loss(stage, packed, batch, logits, weights, masks):
    mass = torch.stack([stage.masked_weights(logits, width) for width in masks], dim=-1)
    errors = distribution_errors(torch, CRPS, packed, batch, mass)
    by_window = weights[batch]
    if len(masks) == 1:
        return by_window @ errors[:, 0], errors
    loss = (by_window @ (errors[:, 0] + .25 * errors[:, 1])) + (by_window @ (.25 * errors[:, 2:].sum(1)))
    return loss, errors


def fit_router(stage, features, packed, weights, groups, blocks, means, bias, seed, budget=None):
    torch.manual_seed(seed)
    model = CenteredRouter(bias.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=.0005, weight_decay=.001, foreach=True)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=.1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    recipe = masked_recipe_context()
    mlps = [row for row in recipe.RECIPES if row.backbone == "ResMLP"]
    lane = mlps.index(recipe.Recipe("Dense+ExactMask", "ResMLP", "9Q-CRPS", .001))
    check((len(mlps), lane) == (10, 7), "Inherited dropout lane changed")
    masks = TRAIN_K if budget is None else (budget,)
    history, steps = [], 0
    for _epoch in range(20):
        summary = np.zeros(len(masks) + 1)
        for batch in torch.randperm(len(features), generator=generator).split(64):
            optimizer.zero_grad(set_to_none=True)
            group, inverse = torch.unique(groups[batch], sorted=True, return_inverse=True)
            hidden_means = mean_hidden(model, features, [blocks[index] for index in group.tolist()])
            value = features[batch]
            drop = F.dropout(value.new_ones((len(mlps), len(batch), 32)), p=.1)[lane]
            centered_hidden = (model.hidden(value) - hidden_means[inverse]) * drop
            logits = bias[groups[batch]] + model.correction(value - means[groups[batch]], centered_hidden)
            loss, errors = router_loss(stage, packed, batch, logits, weights, masks)
            summary[0] += float(loss.detach())
            summary[1:] += (weights[batch] @ errors).detach().numpy()
            loss.backward()
            optimizer.step()
            steps += 1
        scheduler.step()
        check(np.isfinite(summary).all(), "Nonfinite router objective")
        history.append(summary.tolist())
    with torch.no_grad():
        hidden = mean_hidden(model, features, blocks)
        errors = [float(model.correction(features[block] - means[index],
                                         model.hidden(features[block]) - hidden[index]).double().mean(0).abs().max())
                  for index, block in enumerate(blocks)]
        check(all(value <= 1e-5 for value in errors), "Configuration centering moved Train logits")
    return {"state": {key: value.detach().tolist() for key, value in model.state_dict().items()},
            "hidden_means": hidden.tolist(), "train_mean_residual_max_abs": errors,
            "epoch_loss": history, "optimizer_updates": steps}


def router_job(job):
    budget, seed = job
    arguments, biases = _router_inputs
    return fit_router(*arguments, biases[budget], seed, budget)


def init_router_jobs(arguments, biases):
    global _router_inputs
    _router_inputs = arguments, biases


def fit_universe(scorer, tasks, parts, statics, matched=False, workers=1):
    features = np.concatenate([part["features"] for part in parts.values()])
    scaler = StandardScaler().fit(features)
    features = np.clip(scaler.transform(features), -5., 5.)
    grouped = [scorer.stage.Data(key, tasks[key]["domain"], part, {}, None) for key, part in parts.items()]
    weight, _, _, _, _ = scorer.stage.training_tables(grouped, .5)
    prior = sum(np.einsum("i,imn->mn", weight[key], part["distance"]) for key, part in parts.items())
    check(np.isfinite(prior).all() and (prior >= 0.).all(), "Invalid Train-only distance prior")
    counts = [len(part["features"]) for part in parts.values()]
    cuts = np.r_[0, np.cumsum(counts)]
    blocks = [slice(start, stop) for start, stop in zip(cuts[:-1], cuts[1:], strict=True)]
    means = np.stack([features[block].mean(0) for block in blocks])
    tensor = lambda values: torch.as_tensor(np.asarray(values), dtype=torch.float32)
    feature_tensor, means_tensor = tensor(features), tensor(means)
    groups = torch.from_numpy(np.repeat(np.arange(len(parts)), counts))
    packed = compact_residuals(torch, parts)
    weights = tensor(np.concatenate(list(weight.values())))

    fit = {"keys": list(parts), "rows": dict(zip(parts, counts, strict=True)), "prior": prior.tolist(),
           "scaler": {"center": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
           "means": means_tensor.tolist()}
    width = next(iter(parts.values()))["q"].shape[2]
    budgets = (*BUDGETS, width) if matched else (None,)
    arguments = (scorer.stage, feature_tensor, packed, weights, groups, blocks, means_tensor)
    biases = {budget: tensor([static_fit(statics[key], budget)["bias"] for key in parts]) for budget in budgets}
    jobs = [(budget, seed) for budget in budgets for seed in SEEDS]
    check(1 <= workers <= 8, "Router worker count exceeds this run's allocation")
    if workers == 1:
        results = [fit_router(*arguments, biases[budget], seed, budget) for budget, seed in jobs]
    else:
        check(sys.platform == "linux" and len(os.sched_getaffinity(0)) >= workers
              and torch.get_num_threads() == 1, "Parallel CPU routing requires isolated cores and single-thread Torch")
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork"),
                                 initializer=init_router_jobs, initargs=(arguments, biases)) as executor:
            results = list(executor.map(router_job, jobs))
    fitted = {budget: {} for budget in budgets}
    for (budget, seed), result in zip(jobs, results, strict=True):
        fitted[budget][str(seed)] = result
    if matched:
        fit["by_budget"] = {str(budget): {"seeds": fitted[budget], "training_masks": [budget]} for budget in budgets}
    else:
        fit["seeds"] = fitted[None]
    return fit


def static_fit(static, budget):
    return static if budget is None else static["by_budget"][str(budget)]


@torch.no_grad()
def logits(fit, key, features, bias, budget=None):
    index = fit["keys"].index(key)
    center, scale = (np.asarray(fit["scaler"][field]) for field in ("center", "scale"))
    inputs = torch.as_tensor(np.clip((features - center) / scale, -5., 5.), dtype=torch.float32)
    output = []
    seeds = fit["seeds"] if budget is None else fit["by_budget"][str(budget)]["seeds"]
    for seed in SEEDS:
        seed_fit = seeds[str(seed)]
        state = {field: torch.tensor(value, dtype=torch.float32) for field, value in seed_fit["state"].items()}
        centered = inputs - torch.tensor(fit["means"][index], dtype=torch.float32)
        hidden = F.gelu(inputs @ state["first"] + state["first_bias"])
        hidden -= torch.tensor(seed_fit["hidden_means"][index], dtype=torch.float32)
        output.append((centered @ state["linear"] + hidden @ state["last"]).double().numpy() + bias)
    return np.mean(output, axis=0)


def choices(values, budget):
    choice = from_logits(values, budget)
    rank_order = np.argsort(-values, axis=1, kind="stable")[:, :budget]
    return {"support": choice.support, "weights": choice.weights, "order": rank_order}


def static_controls(scorer, part, budgets, matched):
    fit = ({"by_budget": {str(budget): fit_static(scorer.stage, part, budget) for budget in budgets}}
           if matched else fit_static(scorer.stage, part))
    fit["single_slot"], fit["single_train_scores"] = fixed_single(scorer, part)
    fit["train_scaled_crps"] = np.diagonal(part["G"], axis1=1, axis2=2).mean(axis=0).tolist()
    return fit
