
# Default settings of a NIRFS run and helpers 
# to store them next to the run's checkpoint

import json
from pathlib import Path

DEFAULT_CONFIG = dict(
    run_name="sim_all_res125",
    sim_ids=["sim_001", "sim_002", "sim_003", "sim_004", "sim_005", "sim_006"], # all of them are used for training

    # data preparation
    n_samples=10000,
    n_uniform=5000,
    section_res=125, # grid of the cross-sectional area plane for the geometry weights
    early_weight=5.0,
    late_weight=1.0,

    # model
    latent_dim=32,

    # training
    seg_len=8,
    seg_len_growth=10,
    seg_len_max=128,
    n_decode=3,
    n_points=2048,
    batch_size=16, # a larger batch costs about the same time per batch on the GPU
    lr_inr=1e-4,
    lr_latent=1e-3,
    lr_dhnode=1e-3,
    lr_log_params=1e-2, # mass and damping of the DHNODE

    ode_every=3, # DHNODE step every 3 batches of 16, about 48 segments per step
    t_steady=1200,
    dt_steady_state=10,
    n_steady=11,
    lamb=2.0,
    lamb_max=2000.0,
    lamb_growth=1.15,
    epochs=5,
    batches_per_epoch=125, # 125 batches of 16 is 2000 segments per epoch
    checkpoint_every=1,
    tolerance=1e-4,

    # evaluation
    eval_grid_res=125, # decoding for volume and center of mass metrics
    vis_grid_res=64, # polyscope viewer and quick checks
)


def make_config(**overrides):
    """Return the default settings with overrides, rejecting keys that do not exist"""
    unknown = set(overrides) - set(DEFAULT_CONFIG)
    if unknown:
        raise KeyError(f"Unknown config keys: {sorted(unknown)}")
    return {**DEFAULT_CONFIG, **overrides}

def paths(base, config):
    """Raw data, processed data and run directory of a project"""
    base = Path(base)
    return base / "data/raw", base / "data/processed", base / "runs" / config["run_name"]

def save_config(config, run_dir, **extra):
    """Save the settings of a run, with values computed during preparation such as the shared scale"""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump({**config, **extra}, f, indent=2)

def load_config(run_dir):
    """Load the settings a run was trained with"""
    with open(Path(run_dir) / "config.json") as f:
        return json.load(f)
