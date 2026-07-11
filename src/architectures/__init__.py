"""Neural-network architecture back-ends for APEX-PINN."""

from src.architectures.base import PINNBackbone
from src.architectures.mlp import FourierMLP
from src.architectures.kan import BSplineKAN
from src.architectures.transformer import PhysicsTransformer

ARCHITECTURES = {
    "mlp": FourierMLP,
    "kan": BSplineKAN,
    "transformer": PhysicsTransformer,
}


def build_backbone(name: str, **kwargs) -> PINNBackbone:
    """Instantiate a backbone by its short name.

    Parameters
    ----------
    name : str
        One of ``"mlp"``, ``"kan"``, ``"transformer"``.
    **kwargs
        Forwarded to the backbone constructor.

    Returns
    -------
    PINNBackbone
        Instantiated (un-trained) backbone.
    """
    cls = ARCHITECTURES.get(name.lower())
    if cls is None:
        raise ValueError(
            f"Unknown architecture '{name}'. "
            f"Choose from {list(ARCHITECTURES.keys())}."
        )
    return cls(**kwargs)
