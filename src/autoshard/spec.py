from __future__ import annotations

import math
from dataclasses import dataclass, replace

ATTN_KINDS = ("full", "spatial", "temporal", "factorized")
REMAT_KINDS = ("none", "dots", "full")
CP_AXES = ("time", "space")
AXES = ("dp", "fsdp", "cp", "tp")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hidden: int
    layers: int
    heads: int
    mlp_dim: int
    latent: tuple[int, int, int]
    patch: tuple[int, int, int] = (1, 2, 2)
    in_channels: int = 16
    attn: str = "full"
    cross_attn_len: int = 0
    adaln: bool = True
    gated_mlp: bool = False

    def __post_init__(self):
        if self.attn not in ATTN_KINDS:
            raise ValueError(f"unknown attention kind: {self.attn}")
        for name in ("hidden", "layers", "heads", "mlp_dim", "in_channels"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.hidden % self.heads:
            raise ValueError("heads must divide hidden")
        if len(self.latent) != 3 or len(self.patch) != 3:
            raise ValueError("latent and patch must each have three dimensions")
        if any(value <= 0 for value in (*self.latent, *self.patch)):
            raise ValueError("latent and patch dimensions must be positive")
        if any(size % patch for size, patch in zip(self.latent, self.patch)):
            raise ValueError("patch must divide latent")
        if self.cross_attn_len < 0:
            raise ValueError("cross_attn_len must be nonnegative")

    @property
    def grid(self) -> tuple[int, int, int]:
        return tuple(l // p for l, p in zip(self.latent, self.patch))

    @property
    def tokens(self) -> int:
        return math.prod(self.grid)

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def n_self_attn(self) -> int:
        return len(self.attention_kinds)

    @property
    def attention_kinds(self) -> tuple[str, ...]:
        return ("spatial", "temporal") if self.attn == "factorized" else (self.attn,)

    @property
    def n_attn(self) -> int:
        return self.n_self_attn + bool(self.cross_attn_len)

    def context_extent(self, axis: str) -> int:
        time, height, width = self.grid
        return {"time": time, "space": height * width}[axis]

    @property
    def block_params(self) -> int:
        h, f = self.hidden, self.mlp_dim
        p = self.n_self_attn * 4 * h * h
        if self.cross_attn_len:
            p += 4 * h * h
        p += (3 if self.gated_mlp else 2) * h * f
        if self.adaln:
            p += 6 * h * h
        return p

    @property
    def params(self) -> int:
        h = self.hidden
        patch_in = math.prod(self.patch) * self.in_channels
        embed = patch_in * h + h * patch_in
        return self.layers * self.block_params + embed

    def with_latent(self, latent: tuple[int, int, int]) -> ModelSpec:
        return replace(self, latent=latent)


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    gpus_per_node: int
    hbm_gb: float
    peak_tflops: float
    hbm_gbps: float
    intra_node_gbps: float
    inter_node_gbps: float
    intra_latency_us: float
    inter_latency_us: float

    gemm_eff: float
    attn_eff: float
    elementwise_fusion: float
    mem_reserve_frac: float

    fsdp_overlap: float
    dp_overlap: float
    tp_overlap: float
    cp_overlap: float


H100_SXM = HardwareSpec(
    name="H100-SXM-80GB",
    gpus_per_node=8,
    hbm_gb=80.0,
    peak_tflops=989.0,
    hbm_gbps=3350.0,
    intra_node_gbps=380.0,
    inter_node_gbps=45.0,
    intra_latency_us=10.0,
    inter_latency_us=25.0,
    gemm_eff=0.70,
    attn_eff=0.50,
    elementwise_fusion=0.5,
    mem_reserve_frac=0.10,
    fsdp_overlap=0.75,
    dp_overlap=0.50,
    tp_overlap=0.10,
    cp_overlap=0.30,
)

HARDWARE = {"h100": H100_SXM}


@dataclass(frozen=True)
class TrainSpec:
    gpus: int
    global_batch: int

    bytes_per_param: int = 18
    grad_bytes: int = 4
    act_bytes: int = 2

    def __post_init__(self):
        for name in ("gpus", "global_batch", "bytes_per_param", "grad_bytes", "act_bytes"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class ParallelConfig:
    dp: int = 1
    fsdp: int = 1
    cp: int = 1
    tp: int = 1
    cp_axis: str = "time"
    micro_batch: int = 1
    remat: str = "none"

    def __post_init__(self):
        if self.remat not in REMAT_KINDS:
            raise ValueError(f"unknown remat policy: {self.remat}")
        if self.cp_axis not in CP_AXES:
            raise ValueError(f"unknown context axis: {self.cp_axis}")
        for name in (*AXES, "micro_batch"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    @property
    def mesh_shape(self) -> tuple[int, int, int, int]:
        return (self.dp, self.fsdp, self.cp, self.tp)

    @property
    def devices(self) -> int:
        return math.prod(self.mesh_shape)

    @property
    def data_parallel(self) -> int:
        return self.dp * self.fsdp

    def short(self) -> str:
        return (
            f"dp={self.dp} fsdp={self.fsdp} cp={self.cp}({self.cp_axis[0]}) tp={self.tp} "
            f"mb={self.micro_batch} remat={self.remat}"
        )
