from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace


@dataclass(frozen=True)
class Recipe:
    mode: str
    backbone: str
    loss: str
    decay: float
    epochs: int = 20

    @property
    def key(self):
        return f"{self.mode}/{self.backbone}/{self.loss}/wd={self.decay:g}/epochs={self.epochs}"


LOSSES = {
    "P50-MSE": (0., 0., 1.),
    "9Q-Pinball": (1., 0., 0.),
    "9Q-CRPS": (0., 1., 0.),
    "9Q-Pinball+CRPS": (1., 1., 0.),
    "9Q-Joint": (1., 0.5, 0.15),
}


MODES = ("DenseRank", "Dense+ExactMask")


PRIMARY = tuple(Recipe(mode, backbone, loss, decay) for mode, (backbone, decay), loss in
                product(MODES, (("Lin", 0.), ("ResMLP", .001)), LOSSES))


SENSITIVITY = tuple(Recipe(mode, "Lin", loss, .0001) for mode, loss in product(MODES, LOSSES)) + (
    Recipe("DenseRank", "Lin", "9Q-Joint", 0., 30),)


STATIC = tuple(Recipe("DenseRank", "Static", loss, 0.) for loss in LOSSES)


RECIPES = PRIMARY + SENSITIVITY + STATIC


def masked_recipe_context():
    return SimpleNamespace(Recipe=Recipe, RECIPES=RECIPES)
