"""Enumerate every valid mesh / microbatch / remat combination and rank by predicted step time."""

from __future__ import annotations

import itertools

from .cost import Estimate, estimate
from .spec import CP_AXES, REMAT_KINDS, HardwareSpec, ModelSpec, ParallelConfig, TrainSpec


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def candidates(m: ModelSpec, hw: HardwareSpec, tr: TrainSpec, max_tp: int | None = None) -> list[ParallelConfig]:
    N = tr.gpus
    max_tp = max_tp or hw.gpus_per_node
    out = []
    for tp in _divisors(N):
        if tp > max_tp or m.heads % tp or m.mlp_dim % tp:
            continue
        for cp in _divisors(N // tp):
            axes = [ax for ax in CP_AXES if (m.grid[0] if ax == "time" else m.grid[1] * m.grid[2]) % cp == 0]
            if cp == 1 or m.attn == "full":  # axis only matters for spatial/temporal attention
                axes = axes[:1]
            for fsdp in _divisors(N // (tp * cp)):
                dp = N // (tp * cp * fsdp)
                if tr.global_batch % (dp * fsdp):
                    continue
                local = tr.global_batch // (dp * fsdp)
                mbs = [mb for mb in _divisors(local) if mb & (mb - 1) == 0 or mb == local]
                for ax, mb, remat in itertools.product(axes, mbs, REMAT_KINDS):
                    out.append(ParallelConfig(dp, fsdp, cp, tp, ax, mb, remat))
    return out


def search(m: ModelSpec, hw: HardwareSpec, tr: TrainSpec, max_tp: int | None = None) -> tuple[list[Estimate], list[Estimate]]:
    """Return (feasible sorted by step time, infeasible)."""
    ests = [estimate(m, hw, tr, c) for c in candidates(m, hw, tr, max_tp)]
    ok = sorted((e for e in ests if e.fits), key=lambda e: e.step_s)
    bad = [e for e in ests if not e.fits]
    return ok, bad
