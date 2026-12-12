"""Moving NIRFS data and runs between Drive and the runtime: extracting and saving the archives, and loading a
trained run."""
import shutil
import zipfile
from pathlib import Path
import torch as tc

from src.nirfs.config import load_config
from src.nirfs.architectures.dhnode import DHNODE
from src.nirfs.architectures.inr import INR

DATASET_ZIP, PROCESSED_ZIP = "nirfs_dataset.zip", "nirfs_processed.zip"

# preprocessing of the original nirfs_processed.zip; configs without these keys used it
LEGACY_PREPROCESSING = dict(norm_radius=0.95, outside_region="ball")

def preprocessing_settings(config):
    """Normalization radius and outside sampling region of a config, with the legacy values for older configs."""
    return {key: config.get(key, value) for key, value in LEGACY_PREPROCESSING.items()}

def processed_zip(config):
    """Name of the processed-data archive matching a config, so differently preprocessed data never overwrite each
    other: nirfs_processed.zip for the legacy preprocessing, e.g. nirfs_processed_r080_cube.zip otherwise."""
    settings = preprocessing_settings(config)
    if settings == LEGACY_PREPROCESSING:
        return PROCESSED_ZIP
    return f"nirfs_processed_r{round(100 * settings['norm_radius']):03d}_{settings['outside_region']}.zip"

def extract_archives(base, local, processed_zip=PROCESSED_ZIP):
    """Extract the dataset and, if present, the processed data from base (Drive) to local (the runtime's disk). A
    per-archive marker file is written after a complete extraction, so interrupted extractions and switches to another
    processed archive are redone.

    Inputs:
        base (Path): base directory on Drive
        local (Path): base directory on the runtime's disk
        processed_zip (str): name of the processed-data archive, see processed_zip(config)
    Outputs:
        raw (Path): extracted dataset
        processed (Path): extracted processed data
    """
    base, local = Path(base), Path(local)
    for name, folder in [(DATASET_ZIP, "data/raw"), (processed_zip, "data/processed")]:
        marker = local / folder / f".extracted_{name}"
        if (base / name).exists() and not marker.exists():
            print(f"Extracting {name} ...")
            # remove a partial extraction
            shutil.rmtree(local / folder, ignore_errors=True)
            with zipfile.ZipFile(base / name) as z:
                z.extractall(local)
            marker.touch()
    return local / "data/raw", local / "data/processed"

def archive_processed(base, local, name=PROCESSED_ZIP):
    """Save local/data/processed as base/name and mark the local folder as holding that archive. Markers of other
    archives are removed first, so they are neither zipped nor trusted afterwards.

    Inputs:
        base (Path): base directory on Drive
        local (Path): base directory on the runtime's disk
        name (str): name of the archive, see processed_zip(config)
    Outputs:
        path (str): the saved archive
    """
    processed = Path(local) / "data/processed"
    for marker in processed.glob(".extracted_*"):
        marker.unlink()
    path = shutil.make_archive(str(Path(base) / name.removesuffix(".zip")), "zip",
                               root_dir=local, base_dir="data/processed")
    (processed / f".extracted_{name}").touch()
    print(f"Saved {path}")
    return path

def model_sizes(checkpoint):
    """Sizes of a run's networks, read from its weight shapes; the only reliable source, since early runs did not
    record them and the code defaults changed.

    Outputs:
        dict: latent_dim, inr_width, inr_depth (fully connected layers, output included), V_width, V_depth (hidden
            layers of V, output excluded)
    """
    inr, dhnode = checkpoint["inr_state_dict"], checkpoint["dhnode_state_dict"]
    return {"latent_dim": dhnode["log_m"].shape[0],
            "inr_width": inr["fc1.weight"].shape[0],
            "inr_depth": sum(1 for k in inr if k.startswith("fc") and k.endswith(".weight")),
            "V_width": dhnode["fc1.weight"].shape[0],
            "V_depth": sum(1 for k in dhnode if k.startswith("fc") and k.endswith(".weight")) - 1}


LATEST_CHECKPOINT, BEST_CHECKPOINT = "checkpoint_latest.pt", "checkpoint_best.pt"


def checkpoint_suffix(checkpoint=LATEST_CHECKPOINT):
    """Suffix for the files generated from a checkpoint, so outputs of different checkpoints of one run do not overwrite
    each other: "" for checkpoint_latest.pt (the names used so far), e.g. "_checkpoint_best" otherwise."""
    return "" if checkpoint == LATEST_CHECKPOINT else f"_{Path(checkpoint).stem}"


def novel_z0_path(run_dir, checkpoint=LATEST_CHECKPOINT):
    """File of the new initial states sampled from a checkpoint: run_dir/novel_z0.pt for checkpoint_latest.pt, e.g.
    run_dir/novel_z0_checkpoint_best.pt for another one."""
    return Path(run_dir) / f"novel_z0{checkpoint_suffix(checkpoint)}.pt"


def save_novel_z0(run_dir, checkpoint_name, checkpoint, z0_new, n_extrapolate):
    """Save new initial states with the checkpoint they were sampled from (its file name and epoch), so they are only
    rolled out with the same networks."""
    path = novel_z0_path(run_dir, checkpoint_name)
    tc.save({"z0_new": z0_new.cpu(), "n_extrapolate": n_extrapolate,
             "checkpoint": checkpoint_name, "epoch": checkpoint["epoch"] + 1}, path)
    return path


def load_novel_z0(run_dir, checkpoint_name, checkpoint):
    """Load the new initial states sampled from a checkpoint, None if there are none. Raises an error if the file was
    sampled from another version of the checkpoint (another epoch, e.g. after training continued); files saved
    before this check existed carry no epoch and are loaded with a warning.

    Outputs:
        dict or None: z0_new, n_extrapolate, and checkpoint and epoch where recorded
    """
    path = novel_z0_path(run_dir, checkpoint_name)
    if not path.exists():
        return None
    novel = tc.load(path, map_location="cpu")
    epoch = checkpoint["epoch"] + 1
    if "epoch" not in novel:
        print(f"Warning: {path.name} does not record its checkpoint; it was sampled from an earlier checkpoint_latest.pt, "
              "possibly of another epoch than the loaded one")
    elif novel["epoch"] != epoch or novel["checkpoint"] != checkpoint_name:
        raise ValueError(f"{path.name} was sampled from {novel['checkpoint']} at epoch {novel['epoch']}, but "
                         f"{checkpoint_name} at epoch {epoch} is loaded; sample them again in profiling_and_generation.ipynb")
    return novel


def checkpoint_metrics(path):
    """Metrics a checkpoint recorded when it was saved, read from its last diagnostics entry and loss history; nothing
    is recomputed. Missing values (checkpoints from before a metric existed) are NaN.

    Outputs:
        dict: epoch, segment length, λ, worst-frame and mean rollout MSE of q, worst-frame and mean buffer sign
            accuracy, buffer SDF MSE, largest growth rate, damping, the three losses of the last epoch
    """
    checkpoint = tc.load(path, map_location="cpu", weights_only=False)
    diagnostics = (checkpoint.get("diagnostics_history") or [{}])[-1]
    losses = (checkpoint.get("training_loss_history") or [[float("nan")] * 3])[-1]
    nan = float("nan")
    return {"file": str(path), "epoch": checkpoint["epoch"] + 1, "seg_len": diagnostics.get("seg_len", nan),
            "lambda": diagnostics.get("lambda", nan),
            "rollout_mse_q_max": diagnostics.get("rollout_mse_q_max", nan),
            "rollout_mse": diagnostics.get("rollout_mse", nan),
            "buffer_sign_accuracy_min": diagnostics.get("buffer_sign_accuracy_min", nan),
            "buffer_sign_accuracy_mean": diagnostics.get("buffer_sign_accuracy_mean", nan),
            "buffer_sdf_mse": diagnostics.get("buffer_sdf_mse", nan),
            "growth_rate": diagnostics.get("growth_rate", nan), "damping": diagnostics.get("damping", nan),
            "loss_sdf": float(losses[0]), "loss_ode": float(losses[1]), "loss_steady": float(losses[2])}


def select_checkpoint(run_dir, files=None, metric="rollout_mse_q_max", min_sign_accuracy=0.0, keep=True):
    """Pick the best of a run's checkpoints, for example earlier versions recovered from Drive, and copy it to
    run_dir/checkpoint_best.pt so load_run(run_dir, checkpoint="checkpoint_best.pt") loads it. checkpoint_latest.pt is
    never changed, so resuming training is unaffected.

    The best checkpoint has the lowest metric among those whose buffer reconstructs every checked frame with at least
    min_sign_accuracy. The floor matters: a rollout can match a buffer that encodes nothing (run 45 had its lowest
    rollout error while its decoder ignored q), so the rollout error alone can pick a useless model.

    Inputs:
        run_dir (Path): directory of the run
        files (list): checkpoint files to compare; None takes every .pt file in run_dir and its subfolders, except
            checkpoint_best.pt itself. Versions with the same epoch are compared once
        metric (str): column of checkpoint_metrics to minimize, e.g. rollout_mse_q_max, rollout_mse, buffer_sdf_mse
        min_sign_accuracy (float): floor on buffer_sign_accuracy_min, 0 for none
        keep (bool): copy the best checkpoint to checkpoint_best.pt
    Outputs:
        table (pandas.DataFrame): metrics of every checkpoint by epoch, with columns eligible and selected
        best (pandas.Series or None): metrics of the selected checkpoint, None if no checkpoint is eligible
    """
    import pandas as pd

    run_dir = Path(run_dir)
    if files is None:
        files = sorted(p for p in run_dir.rglob("*.pt") if p.name != BEST_CHECKPOINT)
    table = pd.DataFrame([checkpoint_metrics(f) for f in files])
    if not len(table):
        print(f"No checkpoints found in {run_dir}")
        return table, None
    table = table.drop_duplicates("epoch").sort_values("epoch").reset_index(drop=True)
    table["eligible"] = (table["buffer_sign_accuracy_min"] >= min_sign_accuracy) & table[metric].notna()
    table["selected"] = False
    if not table["eligible"].any():
        print(f"No checkpoint has a buffer sign accuracy of at least {min_sign_accuracy:.0%} in every checked frame")
        return table, None
    best_index = table.loc[table["eligible"], metric].idxmin()
    table.loc[best_index, "selected"] = True
    best = table.loc[best_index]
    if keep:
        shutil.copy2(best["file"], run_dir / BEST_CHECKPOINT)
        print(f"Kept epoch {best['epoch']} ({metric} = {best[metric]:.3g}) as {run_dir / BEST_CHECKPOINT}")
    return table, best


def load_run(run_dir, device="cpu", checkpoint=LATEST_CHECKPOINT):
    """Load the config, the trained networks and the latent buffer of a run, checking the recorded network sizes
    against the checkpoint.

    Inputs:
        run_dir (Path): directory of the run
        device (str): device for the networks and buffer
        checkpoint (str): checkpoint file in run_dir, e.g. checkpoint_best.pt from select_checkpoint
    Outputs:
        config (dict): settings of the run, with the network sizes from the checkpoint
        dhnode (DHNODE): trained DHNODE, in eval mode
        inr (INR): trained INR decoder, in eval mode
        z_buffer (tc.Tensor): latent buffer z̃ = (q̃, p̃), (n_sims, n_frames, 2 * latent_dim)
        checkpoint (dict): the raw checkpoint
    """
    run_dir = Path(run_dir)
    config = load_config(run_dir)
    checkpoint = tc.load(run_dir / checkpoint, map_location=device)
    sizes = model_sizes(checkpoint)
    recorded = {k: config[k] for k in sizes if k in config}
    if any(recorded[k] != sizes[k] for k in recorded):
        raise ValueError(f"{run_dir.name}: config.json gives network sizes {recorded}, the checkpoint has {sizes}")
    # older runs did not record their sizes
    config = {**config, **sizes}
    dhnode = DHNODE(latent_dim=sizes["latent_dim"], hidden_dim=sizes["V_width"], depth=sizes["V_depth"],
                    gamma_init=config.get("gamma_init", 1e-5),
                    learn_gamma=config.get("learn_gamma", True)).to(device).eval()
    inr = INR(latent_dim=sizes["latent_dim"], width=sizes["inr_width"], depth=sizes["inr_depth"]).to(device).eval()
    dhnode.load_state_dict(checkpoint["dhnode_state_dict"])
    inr.load_state_dict(checkpoint["inr_state_dict"])
    return config, dhnode, inr, checkpoint["z_buffer"].to(device), checkpoint
