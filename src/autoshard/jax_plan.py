from __future__ import annotations

from dataclasses import asdict

import jax
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from .cost import Estimate
from .spec import AXES, ParallelConfig

PARAM_AXES = {
    "col": ("fsdp", "tp"),
    "row": ("tp", "fsdp"),
    "col_bias": ("tp",),
    "vec": ("fsdp",),
    "rep": (),
}


def make_mesh(cfg: ParallelConfig, devices=None) -> Mesh:
    devices = list(jax.devices() if devices is None else devices)
    if len(devices) != cfg.devices:
        raise ValueError(f"{len(devices)} devices for mesh {cfg.mesh_shape}")
    return Mesh(np.array(devices).reshape(cfg.mesh_shape), AXES)


def param_spec(rank: int, kind: str, stacked: bool = False) -> P:
    axes = PARAM_AXES[kind]
    if rank < len(axes):
        raise ValueError(f"rank {rank} is too small for {kind} sharding")
    dimensions = [None] * rank
    if axes:
        dimensions[-1] = axes[-1]
        if len(axes) == 2:
            dimensions[0] = axes[0]
    return P(*((None,) if stacked else ()), *dimensions)


def param_specs(stacked: bool = True) -> dict[str, P]:
    return {kind: param_spec(len(axes), kind, stacked) for kind, axes in PARAM_AXES.items()}


def act_spec(cfg: ParallelConfig) -> P:
    seq = ("cp", None) if cfg.cp_axis == "time" else (None, "cp")
    return P(("dp", "fsdp"), *seq, None)


def remat_policy(remat: str):
    policies = {
        "none": None,
        "dots": jax.checkpoint_policies.dots_saveable,
        "full": jax.checkpoint_policies.nothing_saveable,
    }
    try:
        return policies[remat]
    except KeyError as error:
        raise ValueError(f"unknown remat policy: {remat}") from error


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
