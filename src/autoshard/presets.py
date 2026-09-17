from .spec import ModelSpec

MODELS = {
    "tiny": ModelSpec(
        name="tiny", hidden=64, layers=2, heads=4, mlp_dim=128,
        latent=(4, 8, 8), in_channels=4, attn="factorized", cross_attn_len=8,
    ),
    "dit-xl-2": ModelSpec(
        name="dit-xl-2", hidden=1152, layers=28, heads=16, mlp_dim=4608,
        latent=(1, 32, 32), in_channels=4,
    ),
    "wan-1.3b": ModelSpec(
        name="wan-1.3b", hidden=1536, layers=30, heads=12, mlp_dim=8960,
        latent=(21, 60, 104), cross_attn_len=512, adaln=False,
    ),
    "wan-14b": ModelSpec(
        name="wan-14b", hidden=5120, layers=40, heads=40, mlp_dim=13824,
        latent=(21, 90, 160), cross_attn_len=512, adaln=False,
    ),
    "cosmos-7b": ModelSpec(
        name="cosmos-7b", hidden=4096, layers=28, heads=32, mlp_dim=16384,
        latent=(16, 88, 160), cross_attn_len=512, adaln=False,
    ),
    "latte-1b": ModelSpec(
        name="latte-1b", hidden=1152, layers=28, heads=16, mlp_dim=4608,
        latent=(16, 32, 32), in_channels=4, attn="factorized",
    ),
}
