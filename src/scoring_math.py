import numpy as np

from stage import require


def crps_residuals(torch, prediction):
    left, right = prediction[..., :-1], prediction[..., 1:]
    gap = (right - left).clamp_min(0.)
    fraction = (-left / torch.where(gap > 0, gap, 1.)).clamp(0., 1.)
    levels = torch.arange(1, 9, device=prediction.device, dtype=prediction.dtype) / 10
    integral = levels.square() + 0.1 * levels + (0.01 / 3)
    correction = (1 - fraction) * (1 - 2 * levels - 0.1 * (1 + fraction))
    return prediction[..., 0].relu() + (-prediction[..., -1]).relu() + (gap * (integral + correction)).sum(-1)


def compact_residuals(torch, parts):
    buffers, counts = [], []
    for part in parts.values():
        truth, mask, scales, curves = (part[key] for key in ("y", "mask", "scales", "q"))
        windows, leads = np.nonzero(mask)
        centered = (curves[windows, leads] - truth[windows, leads, None, None]) / scales[windows, None, None]
        buffers.append(centered.transpose(0, 2, 1).astype(np.float32))
        counts.append(mask.sum(axis=1))
    valid = torch.from_numpy(np.concatenate(counts))
    starts = valid.cumsum(dim=0) - valid
    return torch.from_numpy(np.concatenate(buffers)), valid, starts


def distribution_errors(torch, crps, packed, batch, mixture):
    residuals, valid, starts = packed
    count = valid[batch]
    owner = torch.arange(len(batch)).repeat_interleave(count)
    offsets = torch.arange(len(owner)) - (count.cumsum(dim=0) - count)[owner]
    selected = residuals[starts[batch][owner] + offsets]
    prediction = torch.bmm(selected, mixture[owner]).transpose(1, 2)
    lead = crps(torch, prediction)
    totals = lead.new_zeros((len(batch), mixture.shape[-1])).index_add_(0, owner, lead)
    return totals / count[:, None]


def fuse(quantiles, weights, scorer, shape=(0., 0.), vertical=False):
    require(quantiles.ndim == 4 and quantiles.shape[-1] == 9 and (0 <= shape[0] <= 1)
            and (0 <= shape[1] <= 1), "Invalid shape inputs")
    if vertical or any(shape):
        horizontal, mixture = scorer.pool_selected(quantiles, weights)
        if vertical:
            output = mixture
        else:
            divergence = (mixture - mixture[..., 4, None]) - (horizontal - horizontal[..., 4, None])
            alpha = np.repeat(shape, [4, 5])
            output = horizontal + alpha * divergence
    else:
        output = np.einsum("nhmq,nm->nhq", quantiles, weights, optimize=False)
    adjusted = np.maximum.accumulate(output, axis=-1)
    require(np.isfinite(adjusted).all(), "Nonfinite fused forecast")
    return adjusted, int(np.count_nonzero(output != adjusted))
