"""Model presets. Latent shapes are typical training resolutions; override with --latent."""

from .spec import ModelSpec

MODELS = {
    # For CPU smoke tests: XLA_FLAGS=--xla_force_host_platform_device_count=8
    "tiny": ModelSpec(
        name="tiny", hidden=64, layers=2, heads=4, mlp_dim=128,
        latent=(4, 8, 8), patch=(1, 2, 2), in_channels=4, attn="factorized", cross_attn_len=8, adaln=True,
    ),
    # Peebles & Xie DiT-XL/2 on 256px images (SD VAE, 32x32x4 latent) — 675M params.
    "dit-xl-2": ModelSpec(
        name="dit-xl-2", hidden=1152, layers=28, heads=16, mlp_dim=4608,
        latent=(1, 32, 32), patch=(1, 2, 2), in_channels=4, attn="full", adaln=True,
    ),
    # Wan 2.1 1.3B: 81 frames @ 480x832, Wan-VAE 4x8x8 -> (21, 60, 104, 16). T5 cross-attention.
    "wan-1.3b": ModelSpec(
        name="wan-1.3b", hidden=1536, layers=30, heads=12, mlp_dim=8960,
        latent=(21, 60, 104), patch=(1, 2, 2), in_channels=16, attn="full",
        cross_attn_len=512, adaln=False,
    ),
    # Wan 2.1 14B: 81 frames @ 720x1280 -> (21, 90, 160, 16).
    "wan-14b": ModelSpec(
        name="wan-14b", hidden=5120, layers=40, heads=40, mlp_dim=13824,
        latent=(21, 90, 160), patch=(1, 2, 2), in_channels=16, attn="full",
        cross_attn_len=512, adaln=False,
    ),
    # Cosmos-Predict1 7B: 121 frames @ 704x1280, Cosmos tokenizer 8x8x8 -> (16, 88, 160, 16).
    "cosmos-7b": ModelSpec(
        name="cosmos-7b", hidden=4096, layers=28, heads=32, mlp_dim=16384,
        latent=(16, 88, 160), patch=(1, 2, 2), in_channels=16, attn="full",
        cross_attn_len=512, adaln=False,
    ),
    # Latte-style factorized (spatial + temporal) DiT, ~1B, 16 frames @ 256px.
    "latte-1b": ModelSpec(
        name="latte-1b", hidden=1152, layers=28, heads=16, mlp_dim=4608,
        latent=(16, 32, 32), patch=(1, 2, 2), in_channels=4, attn="factorized", adaln=True,
    ),
}
