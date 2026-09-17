import pytest
from jax.sharding import PartitionSpec as P

from autoshard.jax_plan import param_spec, param_specs, remat_policy
from autoshard.model import param_defs
from autoshard.presets import MODELS


def test_parameter_shardings_match_exported_plan():
    shapes, specs = param_defs(MODELS["tiny"])
    exported = param_specs()
    assert shapes["blocks"]["attn0"]["qkv"] == (2, 64, 3, 64)
    assert specs["blocks"]["attn0"]["qkv"] == P(None, "fsdp", None, "tp")
    assert specs["blocks"]["attn0"]["out"] == exported["row"]
    assert specs["blocks"]["mlp_up"] == exported["col"]
    assert specs["final"] == P(None, "fsdp")
    assert param_specs(stacked=False)["vec"] == P("fsdp")


def test_invalid_parameter_rank():
    with pytest.raises(ValueError, match="rank"):
        param_spec(1, "col")


def test_unknown_remat_policy():
    with pytest.raises(ValueError, match="unknown remat"):
        remat_policy("other")
