'''
This file contains the functions that move NIRFS data and runs between storage and memory:
extracting and saving the archives on Drive, and loading a trained run.
'''
import shutil
import zipfile
from pathlib import Path
import torch as tc

from src.nirfs.config import load_config
from src.nirfs.dhnode import DHNODE
from src.nirfs.inr import INR

DATASET_ZIP, PROCESSED_ZIP = "nirfs_dataset.zip", "nirfs_processed.zip"

def extract_archives(base, local):
    """Extract the dataset and, if it exists, the processed data from base (Drive) to local (the runtime's disk).
    A marker file is written after a complete extraction, so an interrupted one is redone
    
    Inputs:
        base (Path): the base directory on Drive
        local (Path): the base directory on the runtime's disk

    Outputs:
        raw (Path): the path to the extracted dataset
        processed (Path): the path to the extracted processed data
    """
    base, local = Path(base), Path(local)
    for name, folder in [(DATASET_ZIP, "data/raw"), (PROCESSED_ZIP, "data/processed")]:
        marker = local / folder / f".extracted_{name}"
        if (base / name).exists() and not marker.exists():
            print(f"Extracting {name} ...")
            shutil.rmtree(local / folder, ignore_errors=True)   # remove a partial extraction
            with zipfile.ZipFile(base / name) as z:
                z.extractall(local)
            marker.touch()
    return local / "data/raw", local / "data/processed"

def archive_processed(base, local):
    """Save local/data/processed as base/nirfs_processed.zip
    
    Inputs:
        base (Path): the base directory on Drive
        local (Path): the base directory on the runtime's disk
    
    Outputs:
        path (Path): the path to the saved archive
    """
    path = shutil.make_archive(str(Path(base) / PROCESSED_ZIP.removesuffix(".zip")), "zip",
                               root_dir=local, base_dir="data/processed")
    print(f"Saved {path}")

def load_run(run_dir, device="cpu"):
    """Load the config, the trained networks and the latent buffer of a run
    
    Inputs:
        run_dir (Path): the directory of the run
        device (str): the device to load the networks and buffer on

    Outputs:
        config (dict): the configuration of the run
        dhnode (DHNODE): the trained DHNODE
        inr (INR): the trained INR
        z_buffer (torch.Tensor): the latent buffer
        checkpoint (dict): the checkpoint
    """
    run_dir = Path(run_dir)
    config = load_config(run_dir)
    checkpoint = tc.load(run_dir / "checkpoint_latest.pt", map_location=device)
    dhnode = DHNODE(latent_dim=config["latent_dim"]).to(device).eval()
    inr = INR(latent_dim=config["latent_dim"]).to(device).eval()
    dhnode.load_state_dict(checkpoint["dhnode_state_dict"])
    inr.load_state_dict(checkpoint["inr_state_dict"])
    return config, dhnode, inr, checkpoint["z_buffer"].to(device), checkpoint
