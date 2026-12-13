"""Views of decoded latent trajectories: the decoded NIRFS surfaces (blue) over the Mantaflow ground truth (grey), as
plotly figures on Colab (one animated figure, or one figure per chosen frame) or in the Polyscope viewer locally.
Shown figures can be saved as an HTML page and their decoded meshes as a compressed .npz.

The ground-truth meshes have about 25k vertices a frame; on Colab they are simplified by vertex clustering
(simplify_mesh), since sending full meshes for every animated frame can stall the browser.
"""
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch as tc
# a text bar: saved with the notebook and shown in VS Code too, unlike the tqdm.auto widget
from tqdm import tqdm

SCENE = dict(xaxis=dict(range=[-1, 1]), yaxis=dict(range=[-1, 1]), zaxis=dict(range=[-1, 1]), aspectmode="cube")
OVERLAP_NOTE = "closer overlap with the grey ground truth is better"
# top margin of a figure, room for its two-line title
TITLE_MARGIN = 80


def figure_title(title, label, note=""):
    """A two-line title, left-aligned: plotly does not wrap titles, so a long one runs off the figure. The trajectory
    on the first line; the frame and the note in smaller type on the second."""
    detail = ", ".join(part for part in (label, note) if part)
    return dict(text=f"{title}<br><sup>{detail}</sup>" if detail else title, x=0.01, xanchor="left")


# GROUND TRUTH
def simplify_mesh(V, F, res):
    """Vertex clustering: vertices in the same cell of a res³ grid over [-1, 1]³ merge into their mean, and faces that
    collapse are dropped. Coarse but fast, enough for a translucent overlay.

    Inputs:
        V (np.ndarray): vertices, (n, 3)
        F (np.ndarray): faces, (m, 3)
        res (int): cells per axis
    Outputs:
        V, F (np.ndarray): the simplified mesh
    """
    cells = np.clip(np.floor((V + 1) / 2 * res), 0, res - 1).astype(np.int64)
    _, cluster, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    cluster = cluster.ravel()
    V_new = np.stack([np.bincount(cluster, weights=V[:, k]) for k in range(3)], axis=1) / counts[:, None]
    F_new = cluster[F]
    keep = (F_new[:, 0] != F_new[:, 1]) & (F_new[:, 1] != F_new[:, 2]) & (F_new[:, 0] != F_new[:, 2])
    return V_new, np.unique(np.sort(F_new[keep], axis=1), axis=0)


def zipped_ground_truth(dataset_zip, sim_id, centers, scale, res=48):
    """Ground truth read from the dataset zip, for Colab: a function from a frame index to its Mantaflow mesh,
    normalized as in training (centred on the frame's centre of mass and scaled) and simplified to res (None keeps the
    full mesh).

    Inputs:
        dataset_zip (Path): the dataset zip, with data/raw/<sim_id>/mesh/fluid_mesh_XXXX.obj
        sim_id (str): simulation shown
        centers (np.ndarray): centre of mass per frame, from the simulation's metadata, (n_frames, 3)
        scale (float): shared normalization scale
        res (int or None): grid of simplify_mesh
    Outputs:
        function: frame index -> (V, F)
    """
    import igl

    def mesh(frame_index):
        with zipfile.ZipFile(dataset_zip) as z, tempfile.NamedTemporaryFile(suffix=".obj") as f:
            f.write(z.read(f"data/raw/{sim_id}/mesh/fluid_mesh_{frame_index + 1:04d}.obj"))
            f.flush()
            V, F = igl.read_triangle_mesh(f.name)[:2]
        V = (V - centers[frame_index]) * scale
        return simplify_mesh(V, F, res) if res else (V, F)
    return mesh


# PLOTLY TRACES
def mesh_trace(V, F, color, opacity, name):
    """A plotly mesh; float32 and int32 arrays are sent as compact binary by plotly 6 and later."""
    import plotly.graph_objects as go
    V, F = np.asarray(V, dtype=np.float32), np.asarray(F, dtype=np.int32)
    return go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2],
                     color=color, opacity=opacity, name=name, showlegend=True)


def empty_trace(color, opacity, name):
    """A mesh with no faces, so every animation frame holds the same traces."""
    import plotly.graph_objects as go
    return go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], color=color, opacity=opacity, name=name, showlegend=True)


class TrajectoryViewer:
    """Shows the decoded surfaces of latent trajectories of one simulation against its ground truth.

    On Colab (polyscope=False) a trajectory is shown as one animated plotly figure with a play button and a slider
    (animate=True, every stride-th frame), or as one figure per frame in frames. Locally (polyscope=True) it opens the
    Polyscope viewer, with a slider over every frame. Shown plotly figures are saved to save_dir when save_html or
    save_meshes is set."""

    def __init__(self, generator, grid_res, n_frames, ground_truth=None, mesh_loader=None, polyscope=False,
                 animate=True, frames=(0, 50, 100, 249), stride=10, speed=100, save_dir=None, save_html=True,
                 save_meshes=True, name_suffix="", page_title=""):
        """
        Inputs:
            generator (SimulationGenerator): decodes latent states into meshes
            grid_res (int): decoding grid
            n_frames (int): frames of the ground truth
            ground_truth (function or None): frame index -> (V, F), for plotly (see zipped_ground_truth)
            mesh_loader (MeshLoader or None): ground truth for Polyscope
            polyscope (bool): show in Polyscope instead of plotly
            animate (bool): one animated figure instead of one figure per frame in frames
            frames (tuple): frames shown without animation
            stride (int): every stride-th frame is animated; all frames can make the output tens of MB
            speed (int): milliseconds per frame when playing
            save_dir (Path or None): folder of the saved figures and meshes; None saves nothing
            save_html (bool): save each shown figure as an HTML page (loads plotly from the web)
            save_meshes (bool): save its decoded meshes and latent trajectory as a compressed .npz
            name_suffix (str): added to the file names, e.g. the checkpoint (storage.checkpoint_suffix)
            page_title (str): prefix of the HTML page titles, e.g. the run name
        """
        # DECODING AND GROUND TRUTH
        self.generator, self.grid_res, self.n_frames = generator, grid_res, n_frames
        self.ground_truth, self.mesh_loader, self.polyscope = ground_truth, mesh_loader, polyscope

        # DISPLAY
        self.animate, self.frames, self.stride, self.speed = animate, list(frames), stride, speed

        # SAVING
        self.save_dir = Path(save_dir) if save_dir is not None else None
        self.save_html, self.save_meshes = save_html, save_meshes
        self.name_suffix, self.page_title = name_suffix, page_title

    def show(self, trajectory, title, with_ground_truth=True, n_training_frames=None):
        """Show the decoded surfaces of the first trajectory, with the ground truth overlaid where it exists.

        Inputs:
            trajectory (torch.Tensor): latent states z = (q, p), (n_trajectories, n_steps, 2d)
            title (str): figure title, also the name of the saved files
            with_ground_truth (bool): overlay the ground truth
            n_training_frames (int or None): Polyscope marks the frames past this as extrapolation
        """
        if self.polyscope:
            from src.nirfs.simulation.visualize import visualize_trajectories
            visualize_trajectories(self.generator, trajectory, grid_res=self.grid_res,
                                   ground_truth=self.mesh_loader if with_ground_truth else None,
                                   n_training_frames=n_training_frames)
        elif self.animate:
            self._animated(trajectory, title, with_ground_truth)
        else:
            self._per_frame(trajectory, title, with_ground_truth)

    def _decode(self, trajectory, t):
        """Decoded mesh of step t of the first trajectory, None where the decoder finds no surface."""
        d = trajectory.shape[-1] // 2
        return self.generator.decode(trajectory[0, t, :d], grid_res=self.grid_res)

    def _truth(self, t, with_ground_truth):
        """Ground-truth mesh of frame t, None past the simulated frames or without ground truth."""
        if not with_ground_truth or self.ground_truth is None or t >= self.n_frames:
            return None
        return self.ground_truth(t)

    def _animated(self, trajectory, title, with_ground_truth):
        """One animated figure, every stride-th frame. Every animation frame holds the same traces (an empty mesh where
        the decoder finds no surface, or past the simulated frames), so plotly replaces them one for one."""
        import plotly.graph_objects as go

        # DECODING
        steps = range(0, trajectory.shape[1], self.stride)
        # one bar over every stage: a step per decoded frame, then building the figure and sending it to the browser
        bar = tqdm(total=len(steps) + 2, desc=f"{title}: decoding", unit="step")
        frames, n_vertices, meshes = [], 0, {}
        for t in steps:
            bar.set_postfix_str(f"frame {t}")
            decoded, truth = self._decode(trajectory, t), self._truth(t, with_ground_truth)
            if decoded is not None:
                meshes[t] = decoded
            traces = [mesh_trace(*decoded, "royalblue", 1.0, "NIRFS") if decoded is not None
                      else empty_trace("royalblue", 1.0, "NIRFS")]
            if with_ground_truth:
                traces.append(mesh_trace(*truth, "grey", 0.3, "Mantaflow") if truth is not None
                              else empty_trace("grey", 0.3, "Mantaflow"))
            n_vertices += sum(len(m[0]) for m in (decoded, truth) if m is not None)
            bar.update()
            label = f"frame {t}" + ("" if decoded is not None else " (no decoded surface)")
            note = OVERLAP_NOTE if with_ground_truth else ""
            frames.append(go.Frame(data=traces, name=str(t), layout=dict(title=figure_title(title, label, note))))

        # FIGURE
        play = dict(frame=dict(duration=self.speed, redraw=True), transition=dict(duration=0), mode="immediate",
                    fromcurrent=True)
        pause = dict(frame=dict(duration=0, redraw=False), mode="immediate")
        bar.set_description(f"{title}: building the figure")
        bar.set_postfix_str(f"{len(frames)} frames, {n_vertices / 1e6:.1f}M vertices")
        fig = go.Figure(data=frames[0].data, frames=frames)
        fig.update_layout(
            title=frames[0].layout.title, scene=SCENE, height=550, margin=dict(l=0, r=0, t=TITLE_MARGIN, b=0),
            # keep the camera where the user rotated it while frames change
            uirevision="keep",
            updatemenus=[dict(type="buttons", direction="left", x=0, y=0, xanchor="left", yanchor="top",
                              pad=dict(t=40), buttons=[dict(label="Play", method="animate", args=[None, play]),
                                                       dict(label="Pause", method="animate", args=[[None], pause])])],
            sliders=[dict(x=0.15, len=0.85, y=0, yanchor="top", currentvalue=dict(prefix="frame "),
                          steps=[dict(label=f.name, method="animate",
                                      args=[[f.name], dict(play, frame=dict(duration=0, redraw=True))])
                                 for f in frames])])
        bar.update()

        # DISPLAY AND SAVING
        # encoding and sending the figure is one step; drawing it in the browser continues after the bar ends
        bar.set_description(f"{title}: encoding and sending to the browser")
        bar.refresh()
        fig.show()
        bar.set_description(f"{title}: sent, the browser may take a moment to draw it")
        bar.update()
        bar.close()
        self.save(fig, meshes, trajectory, title)

    def _per_frame(self, trajectory, title, with_ground_truth):
        """One figure per frame in frames, decoded first and shown after, so the progress bar stays on one line."""
        import plotly.graph_objects as go

        # DECODING
        shown = [t for t in self.frames if t < trajectory.shape[1]]
        # one bar over every stage: a step per decoded frame, then sending the figures to the browser
        bar = tqdm(total=len(shown) + 1, desc=f"{title}: decoding", unit="step")
        figures, meshes = [], {}
        for t in shown:
            bar.set_postfix_str(f"frame {t}")
            fig = go.Figure()
            decoded, truth = self._decode(trajectory, t), self._truth(t, with_ground_truth)
            if decoded is not None:
                meshes[t] = decoded
                fig.add_trace(mesh_trace(*decoded, "royalblue", 1.0, "NIRFS"))
            if truth is not None:
                fig.add_trace(mesh_trace(*truth, "grey", 0.3, "Mantaflow"))
            label = f"frame {t}" + ("" if decoded is not None else " (no decoded surface)")
            fig.update_layout(title=figure_title(title, label, OVERLAP_NOTE if truth is not None else ""),
                              scene=SCENE, height=450, margin=dict(l=0, r=0, t=TITLE_MARGIN, b=0))
            figures.append(fig)
            bar.update()

        # DISPLAY AND SAVING
        bar.set_description(f"{title}: encoding and sending to the browser")
        bar.set_postfix_str(f"{len(figures)} figures")
        for fig in figures:
            fig.show()
        bar.set_description(f"{title}: sent, the browser may take a moment to draw them")
        bar.update()
        bar.close()
        self.save(figures, meshes, trajectory, title)

    def save(self, figures, meshes, trajectory, title):
        """Save a shown figure (or list of figures) as one HTML page and its decoded meshes and latent trajectory as a
        compressed .npz in save_dir, named after the title and name_suffix. Load the meshes with
        data = np.load(path); data["frames"], data[f"vertices_{t:04d}"], data[f"faces_{t:04d}"]."""
        import plotly.io as pio

        if self.save_dir is None or not (self.save_html or self.save_meshes):
            return
        self.save_dir.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_") + self.name_suffix
        written = []
        if self.save_html:
            figures = figures if isinstance(figures, list) else [figures]
            body = "".join(pio.to_html(f, full_html=False, include_plotlyjs="cdn" if i == 0 else False)
                           for i, f in enumerate(figures))
            page_title = f"{self.page_title}: {title}" if self.page_title else title
            written.append(self.save_dir / f"{name}.html")
            written[-1].write_text(f"<!doctype html><meta charset='utf-8'><title>{page_title}</title>{body}")
        if self.save_meshes:
            arrays = {"latent": np.asarray(tc.as_tensor(trajectory[0]).detach().cpu()),
                      "frames": np.array(sorted(meshes), dtype=int)}
            for t, (V, F) in meshes.items():
                arrays[f"vertices_{t:04d}"] = np.asarray(V, dtype=np.float32)
                arrays[f"faces_{t:04d}"] = np.asarray(F, dtype=np.int32)
            written.append(self.save_dir / f"{name}_meshes.npz")
            np.savez_compressed(written[-1], **arrays)
        print("Saved " + ", ".join(f"{p.name} ({p.stat().st_size / 1e6:.1f} MB)" for p in written)
              + f" to {self.save_dir}")


# RUN VIEWERS
def run_viewer(storage, run_name, sim=0, checkpoint="checkpoint_latest.pt", device="cpu", ground_truth_res=48,
               **options):
    """Load a run from storage and build a plotly TrajectoryViewer of one of its training simulations over the zipped
    ground truth, as view.ipynb does on Colab, with the run's new initial states if profiling_and_generation.ipynb
    sampled them from this checkpoint; figures are saved to the run's figures/ folder.

    Inputs:
        storage (Path): folder with runs/, the dataset zip and the processed zips (IL181-NIRFS on Drive)
        run_name (str): run folder in storage/runs
        sim (int): index into the run's training simulations
        checkpoint (str): checkpoint file of the run
        device (str or torch.device): device of the networks
        ground_truth_res (int or None): grid of simplify_mesh for the grey overlay; None keeps the full meshes
        options: further TrajectoryViewer settings, e.g. animate, stride, save_html, save_meshes
    Outputs:
        viewer (TrajectoryViewer)
        z_buffer (torch.Tensor): the run's buffer, (n_sims, n_frames, 2d)
        sim_id (str): the simulation shown
        novel (dict or None): the new initial states (z0_new, on device) and their length in frames (n_extrapolate),
            None if none were sampled from this checkpoint
    """
    import json

    from src.nirfs.simulation.generator import SimulationGenerator
    from src.nirfs.storage import DATASET_ZIP, checkpoint_suffix, load_novel_z0, load_run, processed_zip

    # RUN
    storage = Path(storage)
    config, dhnode, inr, z_buffer, saved = load_run(storage / "runs" / run_name, device, checkpoint=checkpoint)
    sim_id = config["train_ids"][sim]

    # NORMALIZATION OF THE SIMULATION, AS IN TRAINING
    with zipfile.ZipFile(storage / processed_zip(config)) as z:
        metadata = json.loads(z.read(f"data/processed/{sim_id}_metadata.json"))
    scale = metadata["normalization"]["scale"]
    if not np.isclose(config["shared_scale"], scale):
        raise ValueError(f"{run_name} was trained with scale {config['shared_scale']:.4f}, {processed_zip(config)} "
                         f"has {scale:.4f}: they come from different preprocessings")
    centers = np.array(metadata["frames"]["center_of_mass"])

    # VIEWER
    ground_truth = zipped_ground_truth(storage / DATASET_ZIP, sim_id, centers, scale, res=ground_truth_res)
    viewer = TrajectoryViewer(SimulationGenerator(dhnode, inr, z_buffer), grid_res=config.get("vis_grid_res", 64),
                              n_frames=z_buffer.shape[1], ground_truth=ground_truth, polyscope=False,
                              save_dir=storage / "runs" / run_name / "figures", name_suffix=checkpoint_suffix(checkpoint),
                              page_title=run_name, **options)

    # NEW SIMULATIONS
    novel = load_novel_z0(storage / "runs" / run_name, checkpoint, saved)
    if novel is not None:
        novel = {**novel, "z0_new": novel["z0_new"].to(z_buffer.device)}
    return viewer, z_buffer, sim_id, novel
