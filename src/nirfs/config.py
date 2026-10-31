
# Default settings of a NIRFS run and helpers to store them next to the run's checkpoint
import json
from pathlib import Path

DEFAULT_CONFIG = dict(
    run_name="sim_all_res125",
    sim_ids=["sim_001", "sim_002", "sim_003", "sim_004", "sim_005", "sim_006"],
    held_out_ids=["sim_002", "sim_005"],

    # data preparation
    n_samples=100000,
    n_uniform=100000,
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
    n_points=16384,
    batch_size=4,
    lr_inr=1e-4,
    lr_latent=1e-3,
    lr_dhnode=1e-3,
    ode_every=10,
    t_steady=1200,
    dt_steady_state=10,
    n_steady=11,
    lamb=2.0,
    lamb_max=2000.0,
    lamb_growth=1.15,
    epochs=500,
    checkpoint_every=10,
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

def split_ids(config):
    """Training simulations are all simulations except the held-out ones"""
    unknown = [sim_id for sim_id in config["held_out_ids"] if sim_id not in config["sim_ids"]]
    if unknown:
        raise ValueError(f"Held-out simulations {unknown} are not in sim_ids.")
    return [sim_id for sim_id in config["sim_ids"] if sim_id not in config["held_out_ids"]]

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
