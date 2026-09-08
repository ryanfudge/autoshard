"""Turn a ParallelConfig into a JAX mesh, PartitionSpecs and a remat policy."""

from __future__ import annotations

from dataclasses import asdict

import jax
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from .cost import AXES, Estimate
from .spec import ParallelConfig


def make_mesh(cfg: ParallelConfig, devices=None) -> Mesh:
    """Devices are laid out (dp, fsdp, cp, tp) with tp fastest, so tp/cp groups stay intra-node
    as long as jax.devices() enumerates node-contiguously (it does for one process per GPU)."""
    devices = list(jax.devices() if devices is None else devices)
    assert len(devices) == cfg.devices, f"{len(devices)} devices for mesh {cfg.mesh_shape}"
    return Mesh(np.array(devices).reshape(cfg.mesh_shape), AXES)


# Weight matrices are [in, out]. "col" layers (qkv, mlp_up, adaln) shard `out` over tp;
# "row" layers (out_proj, mlp_down) shard `in` over tp. fsdp shards the other dim.
# `stacked=True` adds a leading layer axis (params stacked for lax.scan).
def param_specs(stacked: bool = True) -> dict[str, P]:
    lead = (None,) if stacked else ()
    return {
        "col": P(*lead, "fsdp", "tp"),
        "row": P(*lead, "tp", "fsdp"),
        "col_bias": P(*lead, "tp"),
        "vec": P(*lead, "fsdp"),
        "rep": P(*lead),
    }


def act_spec(cfg: ParallelConfig) -> P:
    """Residual stream [B, T, HW, hidden]: batch over (dp, fsdp), one grid axis over cp."""
    seq = ("cp", None) if cfg.cp_axis == "time" else (None, "cp")
    return P(("dp", "fsdp"), *seq, None)


def remat_policy(remat: str):
    """Map the cost model's remat kinds onto jax.checkpoint policies (None = no remat)."""
    if remat == "none":
        return None
    if remat == "dots":
        return jax.checkpoint_policies.dots_saveable
    return jax.checkpoint_policies.nothing_saveable


def plan_json(est: Estimate) -> dict:
    cfg = est.cfg
    return {
        "config": asdict(cfg),
        "mesh": {"axes": list(AXES), "shape": list(cfg.mesh_shape)},
        "activations": str(act_spec(cfg)),
        "params": {k: str(v) for k, v in param_specs().items()},
        "predicted": {
            "step_s": est.step_s,
            "samples_per_s": est.samples_per_s,
            "mfu": est.mfu,
            "microbatches": est.microbatches,
            "compute_s": est.compute_s,
            "exposed_comm_s": est.exposed_comm_s,
            "comm_s": est.comm_s,
            "mem_gb": est.mem_gb,
        },
    }
