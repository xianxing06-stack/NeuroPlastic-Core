"""NeuroPlastic-Core: Dual-timescale plastic layers over a frozen RLHF-free base LM."""

from core.plastic_layer import (
    DualPlasticLinear,
    PlasticConfig,
    PlasticModelController,
    load_base_model_and_tokenizer,
)

__all__ = [
    "PlasticConfig",
    "DualPlasticLinear",
    "PlasticModelController",
    "load_base_model_and_tokenizer",
]
