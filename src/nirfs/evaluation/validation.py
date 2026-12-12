"""Validation against the Mantaflow ground truth: reconstruction quality on the training simulations and
leave-one-simulation-out cross-validation. compare_runs tabulates the settings and final metrics of every run."""
import json
import random
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch as tc
from tqdm.auto import tqdm

from src.nirfs.architectures.dhnode import DHNODE
from src.nirfs.architectures.inr import INR, decode_grid, decode_points, extract_mesh, unit_grid
from src.nirfs.config import V_size, inr_size, load_config, save_config
from src.nirfs.evaluation.plots import LABELS
from src.nirfs.preprocessing.datasets import SDFDataset, SegmentDataset
from src.nirfs.preprocessing.meshes import MeshLoader
from src.nirfs.storage import load_run, model_sizes
from src.nirfs.trainer import NIRFSTrainer


def loo_folds(sim_ids):
    """Return one (held_out, train_ids) pair per simulation."""
    return [(held_out, [s for s in sim_ids if s != held_out]) for held_out in sim_ids]


def train_run(config, run_dir, processed_dir, train_ids, device, seed=42, profiler=None, **extra):
    """Train one run with the settings in config, or resume it from its checkpoint in run_dir.
    The config is saved to run_dir with train_ids and any extra values (e.g. shared_scale, held_out).

    Inputs:
        config (dict): settings of the run, as from make_config
        run_dir (Path): directory of the run, where the config and checkpoints are written
        processed_dir (Path): directory with the processed SDF samples and metadata
        train_ids (list): simulations to train on
        device (torch.device): device to train on
        seed (int): random seed, the same for every run so runs differ only in settings and data
        profiler: optional TrainingProfiler
        extra: values stored next to the config

    Outputs:
        trainer (NIRFSTrainer): the trained trainer, with its loss and diagnostics histories
    """
    run_dir = Path(run_dir)
    tc.manual_seed(seed), np.random.seed(seed), random.seed(seed)

    # DATA
    sdf_ds = SDFDataset(n_points=config["n_points"], sim_ids=train_ids, seed_value=seed, processed_dir=processed_dir)
    # epochs decode as many frames as this run's own training set has
    # a config from before sdf_frames existed was trained with the frames down-sampled from each segment
    seg_ds = SegmentDataset(sdf_dataset=sdf_ds, seg_len=config["seg_len"], batch_size=config["batch_size"],
                            sdf_frames=config.get("sdf_frames", "segment"))
    n_sims, n_frames = len(sdf_ds.frame_index), max(len(frames) for frames in sdf_ds.frame_index)
    save_config(config, run_dir, train_ids=train_ids, **extra)

    # MODELS AND TRAINER
    trainer = NIRFSTrainer(device=device, dhnode=DHNODE(latent_dim=config["latent_dim"], **V_size(config),
                                                                gamma_init=config.get("gamma_init", 1e-5),
                                                                learn_gamma=config.get("learn_gamma", True)).to(device),
                           inr=INR(latent_dim=config["latent_dim"], **inr_size(config)).to(device), seg_dataset=seg_ds,
                           n_sims=n_sims, n_frames=n_frames, latent_dim=config["latent_dim"],
                           lr_dhnode=config["lr_dhnode"], lr_log_params=config["lr_log_params"],
                           lr_inr=config["lr_inr"], lr_latent=config["lr_latent"],
                           lr_decay=config.get("lr_decay", 1.0), lr_decay_steps=config.get("lr_decay_steps", 0),
                           lamb=config["lamb"], lamb_max=config["lamb_max"],
                           seg_len_max=config["seg_len_max"],
                           checkpoint_dir=run_dir, checkpoint_every=config["checkpoint_every"],
                           ode_every=config["ode_every"], batch_size=config["batch_size"],
                           profiler=profiler,
                           sigma=config.get("sigma", 0.01),
                           min_sign_accuracy=config.get("min_sign_accuracy", 0.97),
                           # configs older than the setting: zeros
                           latent_init_std=config.get("latent_init_std", 0.0),
                           steady_loss=config.get("steady_loss", True))

    start_epoch, global_step = trainer.load_checkpoint()
    if start_epoch >= config["epochs"]:
        print(f"{config['run_name']} is already trained for {start_epoch} epochs")
        return trainer

    print(f"Training {config['run_name']} on {train_ids} from epoch {start_epoch} to {config['epochs']}")
    trainer.train(num_epochs=config["epochs"], t_steady=config["t_steady"], start_epoch=start_epoch,
                  global_step=global_step)
    with open(run_dir / "training_loss_history.json", "w") as f:
        json.dump({"training loss": [list(map(float, loss)) for loss in trainer.training_loss_history],
                   "relative rollout error": trainer.relative_rollout_error_history}, f, indent=2)
    return trainer


def load_ground_truth(processed_dir, sim_id, n_points=4096, n=10, seed=0):
    """Fixed SDF samples for every frame of one simulation, drawn near the surface with the training weight (|s| + 1)^-n.
    The same seed gives the same points for every run.

    Inputs:
        processed_dir (Path): directory with the processed SDF samples
        sim_id (str): the simulation
        n_points (int): points per frame
        n (int): exponent of the sampling weight, as in training
        seed (int): seed of the point selection

    Outputs:
        x (torch.Tensor): sample points, (n_frames, n_points, 3)
        sdf (torch.Tensor): ground truth signed distances, (n_frames, n_points)
    """
    frame_of = lambda p: int(re.search(r"(\d+)_sampled_points", p.stem).group(1))
    points = sorted(Path(processed_dir).glob(f"{sim_id}_*_sampled_points.npy"), key=frame_of)
    if not points:
        raise FileNotFoundError(f"No processed data for {sim_id} in {processed_dir}")
    rng = np.random.default_rng(seed)
    xs, sdfs = [], []
    for p in points:
        x = np.load(p)
        s = np.load(p.with_name(p.name.replace("_sampled_points.npy", "_signed_distances.npy")))
        w = (np.abs(s) + 1) ** -n
        idx = rng.choice(len(s), min(n_points, len(s)), replace=False, p=w / w.sum())
        xs.append(x[idx]), sdfs.append(s[idx])
    return tc.as_tensor(np.stack(xs), dtype=tc.float32), tc.as_tensor(np.stack(sdfs), dtype=tc.float32)


def sdf_metrics(pred, sdf):
    """Per-frame SDF MSE and sign accuracy (share of points on the correct side of the surface)."""
    return {"mse": ((pred - sdf) ** 2).mean(-1).cpu().numpy(),
            "sign_accuracy": ((pred < 0) == (sdf < 0)).float().mean(-1).cpu().numpy()}


def chamfer(verts_a, verts_b, rng, n_points=20000):
    """Symmetric Chamfer distance between two vertex sets, with up to n_points queries per direction.
    Only the queries are subsampled, so two identical surfaces give exactly 0."""
    from scipy.spatial import cKDTree
    pick = lambda v: v[rng.choice(len(v), min(len(v), n_points), replace=False)]
    return 0.5 * (cKDTree(verts_b).query(pick(verts_a))[0].mean() + cKDTree(verts_a).query(pick(verts_b))[0].mean())


def shape_errors(dhnode, inr, z_buffer, sim_ids, processed_dir, device, n_points=4096):
    """Per-frame SDF errors of the training simulations for the decoded buffer (decoder alone) and the rollout from z0.

    Inputs:
        dhnode, inr: the trained networks
        z_buffer (torch.Tensor): latent buffer, (n_sims, n_frames, 2d), in the order of sim_ids
        sim_ids (list): simulations of the buffer
        processed_dir (Path): directory with the processed SDF samples
        device: device of the networks
        n_points (int): ground truth points per frame

    Outputs:
        errors (dict): "buffer" and "rollout", each with "mse" and "sign_accuracy" arrays, (n_sims, n_frames)
        z_rollout (torch.Tensor): the rollouts, (n_sims, n_frames, 2d)
    """
    d, n_frames = z_buffer.shape[-1] // 2, z_buffer.shape[1]
    t = tc.arange(n_frames, dtype=tc.float32, device=device).expand(len(sim_ids), -1)
    z_rollout = dhnode.rollout(z_buffer[:, 0], t)
    errors = {name: {"mse": [], "sign_accuracy": []} for name in ("buffer", "rollout")}
    with tc.no_grad():
        for s, sim_id in enumerate(sim_ids):
            x, sdf = (v[:n_frames].to(device) for v in load_ground_truth(processed_dir, sim_id, n_points))
            for name, q in (("buffer", z_buffer[s, :, :d]), ("rollout", z_rollout[s, :, :d])):
                metrics = sdf_metrics(decode_points(inr, q[:len(x)], x), sdf)
                for k in metrics:
                    errors[name][k].append(metrics[k])
    return {name: {k: np.stack(v) for k, v in e.items()} for name, e in errors.items()}, z_rollout


def early_frame_errors(dhnode, inr, z_buffer, sim_ids, processed_dir, device, early=None, middle=(100, 151), last=16,
                       n_points=4096):
    """Whether the decoded buffer (decoder alone, no dynamics) is worse on the frames where the droplets are still two
    bodies. Per-frame sign accuracy and SDF MSE on n_points fixed points near the surface, with the two-drop frames
    and the last frames each compared with the middle of the simulation.

    The last frames are decoded as rarely as the first ones under sdf_frames="segment" but are a simple resting blob,
    so they separate the effect of rare sampling from the difficulty of the two-drop shapes: an MSE ratio well above 1
    means those frames are reproduced worse than the middle ones.

    Inputs:
        dhnode, inr: the trained networks
        z_buffer (torch.Tensor): latent buffer, (n_sims, n_frames, 2d), in the order of sim_ids
        sim_ids (list): simulations of the buffer
        processed_dir (Path): directory with the processed SDF samples and metadata
        device: device of the networks
        early (int or None): frames 0..early-1 count as two-drop frames; None reads each simulation's contact frame from
            its metadata (written by train.ipynb), or uses 16 where it is missing
        middle (tuple): (first, end) frames the others are compared with
        last (int): number of last frames
        n_points (int): ground truth points per frame
    Outputs:
        result (dict): "table" (pandas.DataFrame, one row per simulation), "sign_accuracy" and "mse" per frame,
            (n_sims, n_frames), "early_frames" (two-drop frames per simulation), and the medians over simulations
            "ratio_early" (two-drop / middle MSE) and "ratio_last" (last / middle MSE)
    """
    # ERRORS PER FRAME
    errors, _ = shape_errors(dhnode, inr, z_buffer, sim_ids, processed_dir, device, n_points=n_points)
    accuracy, mse = errors["buffer"]["sign_accuracy"], errors["buffer"]["mse"]
    middle = slice(*middle)

    # TABLE PER SIMULATION
    rows, early_frames = {}, {}
    for s, sim_id in enumerate(sim_ids):
        metadata_path = Path(processed_dir) / f"{sim_id}_metadata.json"
        contact = json.loads(metadata_path.read_text())["collision"].get("contact") if metadata_path.exists() else None
        n_early = early_frames[sim_id] = early or contact or 16
        rows[sim_id] = {"two-drop frames": f"0-{n_early - 1}",
                        "frame 0 sign accuracy": accuracy[s, 0],
                        "two-drop sign accuracy": accuracy[s, :n_early].mean(),
                        "middle sign accuracy": accuracy[s, middle].mean(),
                        "two-drop MSE": mse[s, :n_early].mean(),
                        "middle MSE": mse[s, middle].mean(),
                        "MSE ratio two-drop / middle": mse[s, :n_early].mean() / mse[s, middle].mean(),
                        "MSE ratio last / middle": mse[s, -last:].mean() / mse[s, middle].mean()}
    table = pd.DataFrame.from_dict(rows, orient="index")
    return {"table": table, "sign_accuracy": accuracy, "mse": mse, "early_frames": early_frames,
            "ratio_early": table["MSE ratio two-drop / middle"].median(),
            "ratio_last": table["MSE ratio last / middle"].median()}


def shape_quality(dhnode, inr, z_buffer, train_ids, processed_dir, raw_dir, device, stride=25, grid_res=125,
                  n_points=4096, chamfer_points=20000, seed=0, progress=True):
    """Shape quality of four trajectories against the ground truth: buffer, rollout from z0, static and buffer mean.
    Sign accuracy and SDF MSE at every frame; volume error, Chamfer distance and motion at every stride-th frame.

    Outputs:
        result (dict): "summary" (median over simulations), "per_simulation", and per-frame arrays for plotting
    """
    # TRAJECTORIES
    n_sims, n_frames, two_d = z_buffer.shape
    d = two_d // 2
    t = tc.arange(n_frames, dtype=tc.float32, device=device).expand(n_sims, -1)
    trajectories = {"buffer": z_buffer, "rollout": dhnode.rollout(z_buffer[:, 0], t),
                    "static": z_buffer[:, :1].expand_as(z_buffer), "buffer_mean": z_buffer.mean(1, keepdim=True).expand_as(z_buffer)}
    constant = {"static", "buffer_mean"}
    frames = sorted(set(range(0, n_frames, stride)) | {n_frames - 1})
    grid, rng = unit_grid(grid_res, device), np.random.default_rng(seed)

    # RESULT ARRAYS
    points = {name: {"sign_accuracy": np.full((n_sims, n_frames), np.nan), "mse": np.full((n_sims, n_frames), np.nan)}
              for name in trajectories}
    meshes = {name: {k: np.full((n_sims, len(frames)), np.nan) for k in ("volume_error", "chamfer", "motion")}
              for name in trajectories}
    gt_motion = np.full((n_sims, len(frames)), np.nan)
    empty = {name: np.zeros(n_sims, dtype=int) for name in trajectories}

    # one step for the points, one per ground-truth mesh, one per decoded mesh (a constant trajectory decodes only frame 0)
    decodes = sum(1 if name in constant else len(frames) for name in trajectories)
    bar = tqdm(total=len(train_ids) * (1 + len(frames) + decodes), desc="Shape quality", unit="step", disable=not progress)

    for s, sim_id in enumerate(train_ids):
        # POINT METRICS
        bar.set_postfix_str(f"{sim_id}: points")
        x, sdf = (v[:n_frames].to(device) for v in load_ground_truth(processed_dir, sim_id, n_points))
        for name, z in trajectories.items():
            with tc.no_grad():
                metrics = sdf_metrics(decode_points(inr, z[s, :len(x), :d], x), sdf)
            for k in metrics:
                points[name][k][s, :len(x)] = metrics[k]
        bar.update(1)

        # GROUND-TRUTH MESHES
        bar.set_postfix_str(f"{sim_id}: ground-truth meshes")
        metadata = json.loads((Path(processed_dir) / f"{sim_id}_metadata.json").read_text())
        loader = MeshLoader(raw_dir=Path(raw_dir) / sim_id / "mesh")
        loader.scale = metadata["normalization"]["scale"]
        numbers = sorted(loader.frames)
        truth = {}
        for f in frames:
            if f < len(numbers):
                truth[f] = loader.get_frame_mesh(numbers[f])[:2]
            bar.update(1)
        for i, f in enumerate(frames):
            if f in truth:
                gt_motion[s, i] = chamfer(truth[f][0], truth[frames[0]][0], rng, chamfer_points)

        # DECODED MESHES
        for name, z in trajectories.items():
            bar.set_postfix_str(f"{sim_id}: {name} meshes")
            decoded = {}
            for i, f in enumerate(frames):
                key = frames[0] if name in constant else f
                if key not in decoded:
                    decoded[key] = extract_mesh(decode_grid(inr, z[s, key, :d], grid))
                    bar.update(1)
                mesh, first = decoded[key], decoded[frames[0]]
                if mesh is None:
                    empty[name][s] += 1
                    continue
                if f in truth:
                    volume = MeshLoader.mesh_volume(*truth[f])
                    meshes[name]["volume_error"][s, i] = 100 * (MeshLoader.mesh_volume(*mesh) - volume) / volume
                    meshes[name]["chamfer"][s, i] = chamfer(mesh[0], truth[f][0], rng, chamfer_points)
                if first is not None:
                    meshes[name]["motion"][s, i] = 0.0 if key == frames[0] else chamfer(mesh[0], first[0], rng, chamfer_points)
    bar.close()

    # SUMMARY
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for s, sim_id in enumerate(train_ids):
            for name in trajectories:
                p, m = points[name], meshes[name]
                rows.append({"simulation": sim_id, "trajectory": name,
                             "sign accuracy (%)": 100 * np.nanmean(p["sign_accuracy"][s, 1:]),
                             "SDF MSE": np.nanmean(p["mse"][s, 1:]),
                             "|volume error| (%)": np.nanmean(np.abs(m["volume_error"][s, 1:])),
                             "Chamfer (% of domain width)": 100 * np.nanmean(m["chamfer"][s, 1:]) / 2,
                             "motion captured (%)": _motion_captured(m["motion"][s, 1:], gt_motion[s, 1:]),
                             "empty frames": f"{empty[name][s]} of {len(frames)}"})
    per_simulation = pd.DataFrame(rows).set_index(["simulation", "trajectory"])
    numeric = per_simulation.drop(columns="empty frames")
    summary = numeric.groupby(level="trajectory").median().loc[list(trajectories)]
    summary["empty frames"] = [f"{empty[name].sum()} of {len(frames) * n_sims}" for name in trajectories]
    summary.index = [LABELS[name] for name in summary.index]
    return {"summary": summary, "per_simulation": per_simulation, "points": points, "meshes": meshes,
            "gt_motion": gt_motion, "frames": frames}


def conservation(dhnode, inr, z_buffer, train_ids, raw_dir, processed_dir, device, stride=10, grid_res=125,
                 n_novel=3, seed=0, progress=True):
    """Volume and centre of mass along the trajectories, as in the paper's Fig. 11 (Sec. 5.4). Nothing in the loss
    constrains either, so their conservation depends on the decoder.
      - volume ratio: for the ground truth and the reconstructions, each frame's volume over the ground truth's volume
        at frame 0; for novel simulations, over the novel simulation's own volume at frame 0
      - centre of mass: every ground-truth frame is centred on its own centroid during normalization (Sec. 4.1), so a
        decoded shape should keep its centroid at the origin. The distance from it is given as a % of the domain
        size (the unit sphere's diameter, 2), as the paper's "below 0.25% the domain size"
    Reconstructions are the rollouts from z0 (Sec. 5.2) and, to separate the decoder's share, the decoded buffer. Novel
    simulations start from n_novel z0 sampled in the convex hull of the training z0 (SimulationGenerator, Fig. 4).

    Inputs:
        dhnode, inr: the trained networks
        z_buffer (torch.Tensor): latent buffer, (n_sims, n_frames, 2d), in the order of train_ids
        train_ids (list): simulations of the buffer
        raw_dir, processed_dir (Path): the Mantaflow meshes and the processed metadata (for the normalization scale)
        stride (int): frames between decoded meshes
        grid_res (int): decoding grid
        n_novel (int): novel simulations; 0 skips them, and they need at least 3 training simulations
        seed (int): seed of the novel z0
    Outputs:
        result (dict): "frames", and per trajectory ("ground_truth", "buffer", "rollout", "novel") the arrays
            "volume_ratio" and "com_offset" (% of the domain size), (n_trajectories, len(frames)); NaN where a decoded
            grid has no surface. "summary" (pandas.DataFrame) gives the largest |volume ratio - 1| and centre of mass
            offset per trajectory, medians over the simulations
    """
    from src.nirfs.simulation.generator import SimulationGenerator

    # TRAJECTORIES
    n_sims, n_frames, two_d = z_buffer.shape
    d = two_d // 2
    frames = sorted(set(range(0, n_frames, stride)) | {n_frames - 1})
    t = tc.arange(n_frames, dtype=tc.float32, device=device).expand(n_sims, -1)
    latent = {"buffer": z_buffer, "rollout": dhnode.rollout(z_buffer[:, 0], t)}
    if n_novel and n_sims >= 3:
        from scipy.spatial import QhullError
        try:
            z0_novel, _ = SimulationGenerator(dhnode, inr, z_buffer, seed=seed).sample_z0(n_novel)
            latent["novel"] = dhnode.rollout(z0_novel, t[:1].expand(n_novel, -1))
        except (QhullError, RuntimeError) as error:
            # z0 on a line in the 2D PCA, e.g. a collapsed buffer
            warnings.warn(f"No novel simulations: the training z0 span no area in their 2D PCA ({type(error).__name__})")
    grid = unit_grid(grid_res, device)

    def measure(mesh):
        if mesh is None:
            return np.nan, np.nan
        centroid, volume = MeshLoader.volume_centroid(*mesh[:2], return_volume=True)
        return volume, 100 * np.linalg.norm(centroid) / 2

    # VOLUME AND CENTRE OF MASS
    shapes = {"ground_truth": (n_sims, len(frames)), **{name: (len(z), len(frames)) for name, z in latent.items()}}
    volume = {name: np.full(shape, np.nan) for name, shape in shapes.items()}
    com = {name: np.full(shape, np.nan) for name, shape in shapes.items()}
    bar = tqdm(total=sum(s[0] for s in shapes.values()) * len(frames), desc="Conservation", unit="mesh",
               disable=not progress)
    for s, sim_id in enumerate(train_ids):
        metadata = json.loads((Path(processed_dir) / f"{sim_id}_metadata.json").read_text())
        loader = MeshLoader(raw_dir=Path(raw_dir) / sim_id / "mesh")
        loader.scale = metadata["normalization"]["scale"]
        numbers = sorted(loader.frames)
        for i, f in enumerate(frames):
            if f < len(numbers):
                volume["ground_truth"][s, i], com["ground_truth"][s, i] = measure(loader.get_frame_mesh(numbers[f]))
            bar.update(1)
    for name, z in latent.items():
        for k in range(len(z)):
            for i, f in enumerate(frames):
                try:
                    volume[name][k, i], com[name][k, i] = measure(extract_mesh(decode_grid(inr, z[k, f, :d], grid)))
                except ValueError:
                    # a decoded surface with no positive volume
                    pass
                bar.update(1)
    bar.close()

    # RATIOS AND SUMMARY
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        reference = {name: volume["ground_truth"][:, :1] for name in ("ground_truth", "buffer", "rollout")}
        if "novel" in volume:
            reference["novel"] = volume["novel"][:, :1]
        result = {"frames": frames}
        rows = {}
        for name in volume:
            ratio = volume[name] / reference[name]
            result[name] = {"volume_ratio": ratio, "com_offset": com[name]}
            rows[name] = {"largest |volume ratio − 1| (%)": np.nanmedian(np.nanmax(np.abs(ratio - 1), axis=1)) * 100,
                          "largest centre of mass offset (% of domain)": np.nanmedian(np.nanmax(com[name], axis=1)),
                          "frames without a surface": f"{int(np.isnan(volume[name]).sum())} of {volume[name].size}"}
    names = {"ground_truth": "ground truth", "buffer": LABELS["buffer"], "rollout": "reconstruction (rollout from z0)",
             "novel": "novel simulations"}
    result["summary"] = pd.DataFrame(rows).T.rename(index=names)
    return result


def _motion_captured(motion, gt_motion):
    """Decoded change from frame 0 as a % of the ground truth's, over frames where both are known; NaN if there are none."""
    known = ~np.isnan(motion) & ~np.isnan(gt_motion)
    if not known.any() or gt_motion[known].sum() <= 0:
        return np.nan
    return 100 * motion[known].sum() / gt_motion[known].sum()


def fit_initial_state(dhnode, inr, x, sdf, z_init, fit_frames=10, steps=300, lr=1e-2, fit_points=2048):
    """Fit z0 = (q0, p0) of an unseen simulation to its first fit_frames frames, with the DHNODE and INR frozen.
    Several frames are needed, since one frame fixes q0 but not p0.

    Inputs:
        dhnode, inr: the trained networks, left unchanged
        x, sdf: ground truth of the simulation, from load_ground_truth
        z_init (torch.Tensor): starting value of z0, (1, 2d)
        fit_frames (int): number of frames from frame 0 used for the fit
        steps (int): Adam steps
        lr (float): Adam learning rate
        fit_points (int): points per frame used for the fit

    Outputs:
        z0 (torch.Tensor): the fitted initial state, (1, 2d)
        losses (list): fit loss per step
    """
    if fit_frames < 2:
        raise ValueError("fit_frames must be at least 2 to determine the momentum p0")
    d = z_init.shape[-1] // 2
    params = list(dhnode.parameters()) + list(inr.parameters())
    flags = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(False)

    x_fit, sdf_fit = x[:fit_frames, :fit_points], sdf[:fit_frames, :fit_points]
    t = tc.arange(fit_frames, dtype=tc.float32, device=z_init.device)[None]
    z0 = z_init.detach().clone().requires_grad_(True)
    optimizer = tc.optim.Adam([z0], lr=lr)
    losses = []
    try:
        for _ in range(steps):
            q = dhnode.integrate_latent_ode(z0, t)[0, :, :d]
            loss = ((decode_points(inr, q, x_fit) - sdf_fit) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    finally:
        for p, flag in zip(params, flags):
            p.requires_grad_(flag)
    return z0.detach(), losses


def evaluate_fold(run_dir, processed_dir, device, fit_frames=10, steps=300, n_points=4096):
    """Score one cross-validation fold: heldout (rollout from the fitted z0), nearest_baseline (replay of the best-matching
    training simulation), train_rollout and train_buffer. The summary averages the frames after fit_frames.

    Outputs:
        result (dict): per-frame metrics of the four, the summary, the fitted z0 and the fit losses
    """
    config, dhnode, inr, z_buffer, _ = load_run(run_dir, device)
    held_out, train_ids = config["held_out"], config["train_ids"]
    d = z_buffer.shape[-1] // 2

    x, sdf = (v.to(device) for v in load_ground_truth(processed_dir, held_out, n_points))
    n_frames = min(len(x), z_buffer.shape[1])
    x, sdf = x[:n_frames], sdf[:n_frames]
    t_all = tc.arange(n_frames, dtype=tc.float32, device=device)

    with tc.no_grad():
        start_errors = [((decode_points(inr, z_buffer[s, :fit_frames, :d], x[:fit_frames]) - sdf[:fit_frames]) ** 2).mean().item()
                        for s in range(len(train_ids))]
    nearest = int(np.argmin(start_errors))

    z0, fit_losses = fit_initial_state(dhnode, inr, x, sdf, z_buffer[nearest, :1], fit_frames=fit_frames, steps=steps)
    q_heldout = dhnode.rollout(z0, t_all[None])[0, :, :d]

    result = {"held_out": held_out, "nearest": train_ids[nearest], "fit_frames": fit_frames,
              "z0": z0.cpu(), "fit_losses": fit_losses}
    with tc.no_grad():
        result["heldout"] = sdf_metrics(decode_points(inr, q_heldout, x), sdf)
        result["nearest_baseline"] = sdf_metrics(decode_points(inr, z_buffer[nearest, :n_frames, :d], x), sdf)
    train_errors, _ = shape_errors(dhnode, inr, z_buffer[:, :n_frames], train_ids, processed_dir, device, n_points)
    for name, key in (("train_rollout", "rollout"), ("train_buffer", "buffer")):
        result[name] = {k: v.mean(axis=0) for k, v in train_errors[key].items()}

    unseen = slice(fit_frames, n_frames)
    result["summary"] = {"held_out": held_out, "nearest": train_ids[nearest], "fit_loss": fit_losses[-1],
                         **{f"{name}_{k}": float(result[name][k][unseen].mean())
                            for name in ("heldout", "nearest_baseline", "train_rollout", "train_buffer")
                            for k in ("mse", "sign_accuracy")}}
    return result


def loss_histories(runs_dir, runs=None, last=6):
    """Loss history and settings of several runs, for plots.plot_run_losses. Settings use the current names, and the
    network sizes are read from the weights, so older runs compare correctly.

    Inputs:
        runs_dir (Path): directory with one folder per run
        runs (list): run names to compare; None takes the last runs, by name, that have a checkpoint
        last (int): how many runs to take when runs is None
    Outputs:
        dict: run name -> {"config": settings, "losses": (epochs, 3) array of L_SDF, L_ODE, L_steady}
    """
    runs_dir = Path(runs_dir)
    if runs is None:
        runs = sorted(p.name for p in runs_dir.iterdir() if (p / "checkpoint_latest.pt").exists())[-last:]
    histories = {}
    for name in runs:
        if not (runs_dir / name / "checkpoint_latest.pt").exists():
            print(f"Skipping {name}: no checkpoint_latest.pt")
            continue
        checkpoint = tc.load(runs_dir / name / "checkpoint_latest.pt", map_location="cpu")
        losses = np.asarray(checkpoint.get("training_loss_history") or np.empty((0, 3)), dtype=float).reshape(-1, 3)
        histories[name] = {"config": {**load_config(runs_dir / name), **model_sizes(checkpoint)}, "losses": losses}
    return histories


def compare_runs(runs_dir, only_differing=True):
    """Table of the settings and final metrics of every run in runs_dir, one row per run.

    Inputs:
        runs_dir (Path): directory with one folder per run, each with a config.json
        only_differing (bool): keep only the settings that differ between runs

    Outputs:
        table (pandas.DataFrame): settings, then the final metrics from each run's checkpoint
        shared (dict): the settings every run has in common (dropped from the table if only_differing)
    """
    import pandas as pd

    def metrics(run_dir):
        path = run_dir / "checkpoint_latest.pt"
        if not path.exists():
            return {}, {"epochs_trained": 0}
        checkpoint = tc.load(path, map_location="cpu")
        # network sizes from the weights, also for runs that did not record them
        sizes = model_sizes(checkpoint)
        losses = checkpoint.get("training_loss_history") or [[np.nan] * 3]
        rollout = checkpoint.get("relative_rollout_error_history") or [(None, np.nan)]
        diagnostics = (checkpoint.get("diagnostics_history") or [{}])[-1]
        return sizes, {"epochs_trained": checkpoint["epoch"] + 1,
                "final_sdf_loss": losses[-1][0], "final_ode_loss": losses[-1][1], "final_steady_loss": losses[-1][2],
                "final_rollout_error": rollout[-1][1],
                "final_rollout_mse_q_max": diagnostics.get("rollout_mse_q_max", np.nan),
                "final_rollout_mse": diagnostics.get("rollout_mse", np.nan),
                "final_buffer_sign_accuracy_min": diagnostics.get("shape", {}).get("buffer_sign_accuracy_min", np.nan),
                "final_damping": diagnostics.get("damping", np.nan),
                "final_q_norm_t_steady": diagnostics.get("q_norm", [np.nan] * 3)[2],
                "final_jacobian_radius": diagnostics.get("jacobian_radius", np.nan),
                "final_growth_rate": diagnostics.get("growth_rate", np.nan),
                "final_steps_per_frame": diagnostics.get("steps_per_frame", np.nan)}

    settings, results = {}, {}
    for run_dir in sorted(p for p in Path(runs_dir).iterdir() if (p / "config.json").exists()):
        sizes, results[run_dir.name] = metrics(run_dir)
        config = {**load_config(run_dir), **sizes}
        settings[run_dir.name] = {k: ", ".join(map(str, v)) if isinstance(v, list) else v
                                  for k, v in config.items() if k != "run_name"}

    settings = pd.DataFrame.from_dict(settings, orient="index")
    # a setting missing from a run (NaN) is a run from before the setting existed, so it counts as a difference
    varies = settings.apply(lambda column: column.astype(str).nunique() > 1)
    shared = settings.loc[:, ~varies].iloc[0].to_dict() if len(settings) else {}
    if only_differing:
        settings = settings.loc[:, varies]
    return settings.join(pd.DataFrame.from_dict(results, orient="index")), shared
