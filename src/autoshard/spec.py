"""Input types: model, hardware, training setup, and a candidate parallel config."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

ATTN_KINDS = ("full", "spatial", "temporal", "factorized")
REMAT_KINDS = ("none", "dots", "full")
CP_AXES = ("time", "space")


@dataclass(frozen=True)
class ModelSpec:
    """A DiT-style video/world model operating on a (T, H, W) latent grid.

    attn:
      full        - one 3D spatiotemporal self-attention per block (Wan, Cosmos, CogVideoX)
      spatial     - attention within each frame only
      temporal    - attention across frames at each spatial location only
      factorized  - spatial + temporal sub-blocks in each block (Latte, Open-Sora 1.x)
    """

    name: str
    hidden: int
    layers: int
    heads: int
    mlp_dim: int
    latent: tuple[int, int, int]  # (T, H, W) VAE latent grid, before patching
    patch: tuple[int, int, int] = (1, 2, 2)
    in_channels: int = 16
    attn: str = "full"
    cross_attn_len: int = 0  # text tokens attended via cross-attention; 0 = none
    adaln: bool = True  # DiT adaLN-Zero modulation (6h^2 params per block)
    gated_mlp: bool = False  # SwiGLU (3 matmuls) instead of GELU MLP (2 matmuls)

    def __post_init__(self):
        assert self.attn in ATTN_KINDS, self.attn
        assert self.hidden % self.heads == 0
        assert all(l % p == 0 for l, p in zip(self.latent, self.patch)), "patch must divide latent"

    @property
    def grid(self) -> tuple[int, int, int]:
        """Token grid (T, H, W) after patching."""
        return tuple(l // p for l, p in zip(self.latent, self.patch))

    @property
    def tokens(self) -> int:
        return math.prod(self.grid)

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def n_self_attn(self) -> int:
        return 2 if self.attn == "factorized" else 1

    @property
    def block_params(self) -> int:
        h, f = self.hidden, self.mlp_dim
        p = self.n_self_attn * 4 * h * h  # qkv + out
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
        embed = patch_in * h + h * patch_in  # patch embed + final linear
        return self.layers * self.block_params + embed

    def with_latent(self, latent: tuple[int, int, int]) -> ModelSpec:
        return replace(self, latent=latent)


@dataclass(frozen=True)
class HardwareSpec:
    """Per-GPU numbers. Bandwidths are *achievable* (bus bandwidth), not link peak."""

    name: str
    gpus_per_node: int
    hbm_gb: float
    peak_tflops: float  # dense bf16
    hbm_gbps: float
    intra_node_gbps: float  # NCCL bus bandwidth per GPU within a node
    inter_node_gbps: float  # NCCL bus bandwidth per GPU across nodes
    intra_latency_us: float
    inter_latency_us: float
    # Calibration knobs
    gemm_eff: float  # fraction of peak achieved by large bf16 GEMMs
    attn_eff: float  # fraction of peak achieved by flash attention (fwd)
    elementwise_fusion: float  # fraction of naive elementwise HBM traffic that survives XLA fusion
    mem_reserve_frac: float  # HBM held back for XLA/cuDNN workspace + fragmentation
    # Fraction of each collective's time hidden behind compute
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
    # fp32 master + fp32 Adam m,v + fp32 grad + transient bf16 cast = 4+8+4+2
    bytes_per_param: int = 18
    grad_bytes: int = 4
    act_bytes: int = 2


@dataclass(frozen=True)
class ParallelConfig:
    """Device mesh (dp, fsdp, cp, tp), innermost axis last (tp lives within a node).

    dp    replicated data parallel (gradients all-reduced)
    fsdp  sharded data parallel (params/grads/optimizer sharded, ZeRO-3)
    cp    context parallel: sequence sharded along `cp_axis` of the (T, H, W) grid
    tp    tensor parallel: heads and MLP columns sharded (Megatron style, 4 all-reduces/block)
    micro_batch samples per data-parallel replica per microbatch step
    remat none | dots (save matmul/attention outputs) | full (save block inputs only)
    """

    dp: int = 1
    fsdp: int = 1
    cp: int = 1
    tp: int = 1
    cp_axis: str = "time"
    micro_batch: int = 1
    remat: str = "none"

    def __post_init__(self):
        assert self.remat in REMAT_KINDS, self.remat
        assert self.cp_axis in CP_AXES, self.cp_axis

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
