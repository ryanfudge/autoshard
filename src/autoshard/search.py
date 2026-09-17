from __future__ import annotations

import itertools
import math

from .cost import Estimate, estimate
from .spec import CP_AXES, REMAT_KINDS, HardwareSpec, ModelSpec, ParallelConfig, TrainSpec


def _divisors(n: int) -> list[int]:
    small = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    return small + [n // d for d in reversed(small) if d * d != n]


def candidates(
    m: ModelSpec, hw: HardwareSpec, tr: TrainSpec, max_tp: int | None = None,
) -> list[ParallelConfig]:
    devices = tr.gpus
    max_tp = hw.gpus_per_node if max_tp is None else max_tp
    if max_tp <= 0:
        raise ValueError("max_tp must be positive")
    out = []
    for tp in _divisors(devices):
        if tp > max_tp or m.heads % tp or m.mlp_dim % tp:
            continue
        for cp in _divisors(devices // tp):
            axes = [axis for axis in CP_AXES if m.context_extent(axis) % cp == 0]
            if cp == 1 or m.attn == "full":
                axes = axes[:1]
            for fsdp in _divisors(devices // (tp * cp)):
                dp = devices // (tp * cp * fsdp)
                if tr.global_batch % (dp * fsdp):
                    continue
                local = tr.global_batch // (dp * fsdp)
                mbs = [mb for mb in _divisors(local) if mb & (mb - 1) == 0 or mb == local]
                for ax, mb, remat in itertools.product(axes, mbs, REMAT_KINDS):
                    out.append(ParallelConfig(dp, fsdp, cp, tp, ax, mb, remat))
    return out


def search(
    m: ModelSpec, hw: HardwareSpec, tr: TrainSpec, max_tp: int | None = None,
) -> tuple[list[Estimate], list[Estimate]]:
    feasible, infeasible = [], []
    for config in candidates(m, hw, tr, max_tp):
        result = estimate(m, hw, tr, config)
        (feasible if result.fits else infeasible).append(result)
    feasible.sort(key=lambda result: result.step_s)
    return feasible, infeasible
