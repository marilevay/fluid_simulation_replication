"""Default settings of a NIRFS run, the schedules derived from them, and helpers to save and load a run's config.

The comment above each setting starts with where its value comes from, for binary droplet collisions:
    NIRFS (Sec. x): as implemented in NIRFS (Tao et al. 2024), section in brackets
    DeepSDF: as implemented in DeepSDF (Park et al. 2019)
    Deviation: different from NIRFS and DeepSDF
    Unspecified: not specified in NIRFS or DeepSDF
"""

import json
import math
from pathlib import Path


DEFAULT_CONFIG = dict(
    # RUN
    run_name="sim_all_res125",
    # Unspecified: all six simulations are used for training
    sim_ids=["sim_001", "sim_002", "sim_003", "sim_004", "sim_005", "sim_006"],

    # DATA PREPARATION
    # NIRFS (Sec. 4.1): SDF samples per mesh, half inside and half outside; the paper uses 500 000
    n_samples=10000,
    # Deviation: candidate points drawn per sampling round
    n_uniform=5000,
    # Deviation: grid resolution of the cross-section plane that finds the end of radial expansion
    section_res=125,
    # NIRFS (Sec. 4.3): w_geometry up to the end of radial expansion, the earliest maximum of the cross-sectional
    # area orthogonal to the collision axis (searched from contact on, unspecified in NIRFS)
    early_weight=5.0,
    # NIRFS (Sec. 4.3): w_geometry after the end of radial expansion
    late_weight=1.0,
    # Deviation: without an area maximum (fluid still spreading), expansion ends this many frames after contact.
    # None follows NIRFS literally: every frame gets early_weight. Changing the three weight settings only
    # rewrites the processed metadata in train.ipynb, without resampling
    expansion_frames=30,
    # Deviation: largest fluid radius after normalization; the paper normalizes to the unit sphere (Sec. 4.1)
    norm_radius=0.95,
    # NIRFS (Sec. 4.1): outside samples drawn in the unit ball; "cube" draws them in [-1, 1]^3. Extracted meshes
    # are clipped to the unit ball either way (inr.clip_to_unit_ball)
    outside_region="ball",

    # MODEL
    # NIRFS (Sec. 5): "The latent space has 32 dimensions"
    latent_dim=32,
    # NIRFS (Sec. 5): "The decoder has 256 neurons for each layer"; smaller is a deviation. Runs without this key
    # in their config.json used 256
    inr_width=256,
    # NIRFS (Sec. 5): "eight fully connected layers", output layer included. Unspecified: [q, x] is concatenated
    # at the input, as in DeepSDF, with no skip connection
    inr_depth=8,
    # NIRFS (Sec. 5): V(q) has "two fully connected layers with 128 neurons in each layer"; smaller is a deviation
    V_width=128,
    # NIRFS (Sec. 5): hidden layers of V(q); other values are a deviation. Runs without this key used 2
    V_depth=2,
    # NIRFS (Sec. 4.4): the diagonal damping matrix γ (Eq. 2) starts at 1e-5 I; the paper compares it with I
    gamma_init=1e-5,
    # NIRFS (Sec. 3.2): γ is learned. Deviation when False: γ stays at gamma_init, and gamma_init=0 gives undamped
    # latent dynamics ("removing the damping term", Sec. 6), to pair with steady_loss=False
    learn_gamma=True,
    # Unspecified: σ of the Gaussian embedding q' = q̃ + N(0, σ²) the decoder is trained on (Sec. 3.1), to "better
    # tolerate ODE integration error"; σ² is also the rollout's convergence tolerance
    sigma=0.01,
    # NIRFS (Sec. 4.2) and DeepSDF: std of the initial buffer z̃ = (q̃, p̃), "a normal distribution with a small
    # variance and mean of zero". None gives DeepSDF's 1/sqrt(latent_dim); 0 starts every frame at zero (older runs)
    latent_init_std=None,

    # TRAINING
    # Unspecified: segment length in the first epoch
    seg_len=8,
    # Unspecified: segment length in the last epoch; the paper only says gradually longer segments may help
    # (Sec. 4.2). Every length gets the same share of the epochs (segment_length); None keeps seg_len
    seg_len_max=128,
    # NIRFS (Sec. 4.2): frames decoded for L_SDF are "uniformly down-sampled from each segment", so edge frames are
    # decoded up to 7x less often. Deviation, "whole_simulation": drawn at random from the whole simulation, every
    # frame equally often (see SegmentDataset). Runs without this key used "segment"
    sdf_frames="segment",
    # Deviation: SDF points per decoded frame
    n_points=2048,
    # Deviation: segments per batch
    batch_size=10,
    # DeepSDF: initial decoder learning rate
    lr_inr=5e-4,
    # Deviation: initial latent learning rate; DeepSDF starts latent vectors at 1e-3
    lr_latent=1e-4,
    # Deviation: the paper uses "around 0.001" (Sec. 4.2)
    lr_dhnode=1e-4,
    # Deviation: learning rate of the DHNODE's log m and log γ
    lr_log_params=1e-2,
    # DeepSDF: factor on the decoder and latent learning rates at each decay
    lr_decay=0.5,
    # Deviation: number of decays, evenly spread (see learning_rate_factor): 0 constant, 3 at 25/50/75% (DeepSDF)
    lr_decay_steps=5,
    # Deviation: batches between DHNODE updates; the paper updates it "on the order of every 10 batches" (Sec. 4.2)
    ode_every=5,
    # NIRFS (Sec. 4.3): frame by which the latent state is at rest. L_steady is Eq. 5 with φ1 = φ2 = 10
    # (DHNODE.loss_steady); the alternative Eq. 6 is not implemented
    t_steady=1200,
    # NIRFS (Sec. 4.3): L_steady is trained. Deviation when False: the inviscid setting "without the steady state
    # loss" (Sec. 6), with learn_gamma=False and gamma_init=0; t_steady then only serves the diagnostics
    steady_loss=True,
    # NIRFS (Sec. 4.3): weight λ of L_ODE in the first epoch
    lamb=2.0,
    # Deviation: λ in the last epoch, growing by the same factor every epoch (lambda_growth); the paper does not
    # say how it grows (Sec. 4.3)
    lamb_max=200.0,
    # Unspecified: training epochs. NIRFS (Sec. 4.2): an epoch decodes as many frames as the training set has
    epochs=5,
    # Unspecified: epochs between checkpoints and diagnostics
    checkpoint_every=1,

    # CONVERGENCE
    # NIRFS (Sec. 4.2) stops when "full trajectories rolled out by neural ODE match the buffer", with no threshold.
    # Here the rollout must match q̃ in every frame within σ² (worst-frame MSE of q), and (unspecified) the decoded
    # buffer must put this share of points on the correct side in every checked frame (10 per simulation)
    min_sign_accuracy=0.97,

    # EVALUATION
    # Unspecified: decoding grid for the volume and centre of mass metrics
    eval_grid_res=125,
    # Unspecified: decoding grid for the viewers and quick checks
    vis_grid_res=64,
)


def lambda_growth(lamb, lamb_max, epochs):
    """Factor per epoch that takes the L_ODE weight from lamb in the first epoch to lamb_max in the last one, so epoch k
    (from 0) trains with lamb * growth**k. Returns 1 for a single epoch or lamb_max <= lamb."""
    if epochs < 2 or lamb_max <= lamb:
        return 1.0
    return (lamb_max / lamb) ** (1.0 / (epochs - 1))


def segment_length(epoch, seg_len, seg_len_max, epochs):
    """Segment length of an epoch: doubles from seg_len to seg_len_max, with every length getting the same share of the
    epochs (5 epochs, 8 -> 128: 8, 16, 32, 64, 128; 30 epochs: 6 epochs each). The paper only says longer segments "may
    assist training" (Sec. 4.2).

    Inputs:
        epoch (int): current epoch, from 0
        seg_len (int): segment length in the first epoch
        seg_len_max (int or None): segment length in the last epoch, a cap on the last doubling; None keeps seg_len
        epochs (int): epochs of the run
    Outputs:
        int: segment length
    """
    if not seg_len_max or seg_len_max <= seg_len or epochs < 2:
        return seg_len
    doublings = math.ceil(math.log2(seg_len_max / seg_len))
    step = (epoch * (doublings + 1)) // epochs
    return min(seg_len * 2 ** step, seg_len_max)


def learning_rate_factor(epoch, epochs, decay=0.5, steps=3):
    """Factor on the decoder and latent learning rates in an epoch, after DeepSDF, which halves both at 25%, 50% and
    75% of training. Here the steps are spread evenly over the run; decay = 1, no steps or one epoch keep the rates.

    Inputs:
        epoch (int): current epoch, from 0
        epochs (int): epochs of the run
        decay (float): factor applied at each step
        steps (int): number of steps over the run
    Outputs:
        float: factor on the initial learning rates
    """
    if not steps or decay == 1.0 or epochs < 2:
        return 1.0
    return decay ** ((epoch * (steps + 1)) // epochs)


def make_config(**overrides):
    """Return the default settings with overrides, rejecting keys that do not exist."""
    unknown = set(overrides) - set(DEFAULT_CONFIG)
    if unknown:
        raise KeyError(f"Unknown config keys: {sorted(unknown)}")
    return {**DEFAULT_CONFIG, **overrides}

def paths(base, config):
    """Raw data, processed data and run directory of a project."""
    base = Path(base)
    return base / "data/raw", base / "data/processed", base / "runs" / config["run_name"]

def save_config(config, run_dir, **extra):
    """Save the settings of a run to config.json, with extra values computed during preparation (e.g. the shared
    scale)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump({**config, **extra}, f, indent=2)

def inr_size(config):
    """Width and depth of the INR decoder to train, 8 x 256 by default. Loading a trained run reads the sizes from its
    checkpoint instead (storage.model_sizes), since early runs did not record them."""
    return {"width": config.get("inr_width", 256), "depth": config.get("inr_depth", 8)}

def V_size(config):
    """Hidden layer width and number of hidden layers of the potential energy V(q) to train, 2 x 128 by default, as
    DHNODE arguments. Loading a trained run reads the sizes from its checkpoint instead (storage.model_sizes)."""
    return {"hidden_dim": config.get("V_width", 128), "depth": config.get("V_depth", 2)}

# Former names of settings, so configs of runs up to 25 load under the current names
LEGACY_KEYS = {"latent_noise": "sigma", "damping_init": "gamma_init", "learn_damping": "learn_gamma",
               "energy_width": "V_width"}

# Settings whose default changed: the value runs from before the setting existed were trained with
LEGACY_DEFAULTS = {"sdf_frames": "segment"}

def load_config(run_dir):
    """Load the settings a run was trained with, under the current names; settings in LEGACY_DEFAULTS that the run did
    not record get the value it was trained with."""
    with open(Path(run_dir) / "config.json") as f:
        config = json.load(f)
    return {**LEGACY_DEFAULTS, **{LEGACY_KEYS.get(key, key): value for key, value in config.items()}}
