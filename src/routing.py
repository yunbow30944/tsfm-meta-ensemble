from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from stage import require


@dataclass(frozen=True)
class Choice:
    support: np.ndarray
    weights: np.ndarray
    switched: np.ndarray


def deterministic_top(logits, budget):
    require(logits.ndim == 2 and 0 < budget <= logits.shape[1]
            and np.isfinite(logits).all(), "Invalid logits or additional calls requested")
    return np.sort(np.argsort(-logits, axis=1, kind="stable")[:, :budget], axis=1)


def from_support(logits, support, switched=None):
    require(logits.ndim == 2 and support.ndim == 2 and len(logits) == len(support)
            and np.all(np.diff(support, axis=1) > 0)
            and (support >= 0).all() and (support < logits.shape[1]).all(), "Invalid fixed support")
    selected = np.take_along_axis(logits, support, axis=1)
    require(np.isfinite(selected).all(), "Invalid selected logit")
    weights = softmax(selected, axis=1)
    if switched is None:
        switched = np.zeros(len(logits), dtype=bool)
    return Choice(support, weights, switched)


def from_logits(logits, budget):
    return from_support(logits, deterministic_top(logits, budget))
