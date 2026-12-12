"""Every figure of the evaluation: training losses, mathematical consistency, reconstruction quality, latent
training and geometry, and the PCA of the initial states.
Figures show the median over the training simulations as a line and their range as a shaded band."""
import textwrap
import warnings

import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial import ConvexHull

from src.nirfs.config import lambda_growth, segment_length


LABELS = {"buffer": "buffer (decoder alone)", "rollout": "rollout from z0", "static": "static trajectory (z0 held)",
          "buffer_mean": "buffer mean state"}


COLORS = {"buffer": "tab:blue", "rollout": "tab:orange", "static": "tab:grey", "buffer_mean": "tab:purple"}


def _band(ax, x, values, label=None, color=None, style="-"):
    """Plot the median over the first axis as a line and the range as a shaded band, ignoring NaNs."""
    values = np.asarray(values, dtype=float)
    with warnings.catch_warnings():
        # columns that are NaN for every simulation stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        median, lo, hi = np.nanmedian(values, 0), np.nanmin(values, 0), np.nanmax(values, 0)
    line, = ax.plot(x, median, style, color=color, label=label)
    ax.fill_between(x, lo, hi, color=line.get_color(), alpha=0.15, linewidth=0)
    return line


def _wrap(text, width):
    """Break a title into lines of at most width characters, keeping its own line breaks."""
    return "\n".join(textwrap.fill(line, width) for line in text.split("\n"))


def _wrap_titles(fig):
    """Break every axes title and the figure title into lines that fit their width, about 10 characters per inch
    at the default title size."""
    fig_width = fig.get_size_inches()[0]
    for ax in fig.axes:
        if ax.get_title():
            ax.set_title(_wrap(ax.get_title(), max(20, int(10 * ax.get_position().width * fig_width))))
    if fig._suptitle is not None:
        fig._suptitle.set_text(_wrap(fig._suptitle.get_text(), int(12 * fig_width)))


def _finish(fig):
    _wrap_titles(fig)
    for ax in fig.axes:
        ax.grid(True, which="both", alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_losses(loss_history, config, diagnostics_history=None):
    """Plot the three losses per epoch and the terms of the total loss L_SDF + λ·L_ODE + L_steady (Eq. 7).
    λ and the segment length come from the checkpoint diagnostics where recorded, otherwise from the config schedules.

    Inputs:
        loss_history (list): [L_SDF, L_ODE, L_steady] per epoch, mean over the epoch's batches
        config (dict): settings of the run
        diagnostics_history (list): per-checkpoint diagnostics of the trainer, optional
    Outputs:
        fig (matplotlib.figure.Figure)
    """
    losses = np.asarray(loss_history, dtype=float)
    epochs = np.arange(1, len(losses) + 1)
    recorded = {d["epoch"]: d for d in diagnostics_history or [] if "lambda" in d}
    growth = lambda_growth(config["lamb"], config["lamb_max"], config["epochs"])
    lamb = np.array([recorded[e]["lambda"] if e in recorded else min(config["lamb"] * growth ** (e - 1), config["lamb_max"])
                     for e in epochs])
    seg_len = np.array([recorded[e]["seg_len"] if e in recorded and "seg_len" in recorded[e]
                        else segment_length(e - 1, config["seg_len"], config["seg_len_max"], config["epochs"]) for e in epochs])
    changes = epochs[1:][np.diff(seg_len) != 0]

    fig, axes = plt.subplots(1, 4, figsize=(19, 3.8))
    for ax, k, title in zip(axes, range(3), ("L_SDF (lower is better)", "L_ODE before the λ weight (lower is better)", "L_steady (lower is better, ideally near 0)")):
        ax.semilogy(epochs, losses[:, k], marker="o", color="k")
        ax.set_title(title)
    for e in changes:
        axes[1].axvline(e - 0.5, color="grey", linestyle=":", linewidth=1)
    # L_ODE is a mean over the frames of a segment, so it is only comparable between epochs of equal segment length
    axes[1].set_title(f"L_ODE before the λ weight (lower is better)\ndotted: segment length changes, {' → '.join(map(str, dict.fromkeys(seg_len)))}")

    terms = {"L_SDF": losses[:, 0], "λ · L_ODE": lamb * losses[:, 1], "L_steady": losses[:, 2]}
    for name, values in terms.items():
        axes[3].semilogy(epochs, values, marker="o", label=name)
    axes[3].set_title("Terms of the total loss (the largest drives the gradient)")
    for ax in axes:
        ax.set_xlabel("Epoch")

    total = sum(terms.values())
    print(f"Last epoch: λ = {lamb[-1]:.4g}, segment length {seg_len[-1]}. Share of the total loss: "
          + ", ".join(f"{name} {100 * v[-1] / total[-1]:.1f}%" for name, v in terms.items()))
    return _finish(fig)


# the settings that shape the losses most, shown in the table of plot_run_losses when they differ between runs.
# Settings of older runs that the code no longer has are described in REPORT.md
MAIN_SETTINGS = ("epochs", "latent_dim", "inr_width", "inr_depth", "V_width", "V_depth", "sigma", "latent_init_std", "gamma_init",
                 "learn_gamma", "lamb", "lamb_max", "seg_len", "seg_len_max", "n_points", "batch_size", "lr_inr",
                 "lr_latent", "lr_dhnode", "lr_decay_steps", "ode_every", "t_steady", "steady_loss", "norm_radius")


def _setting(value):
    """A setting as a short table entry; a run that predates the setting shows a dash."""
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def plot_run_losses(histories, settings=MAIN_SETTINGS):
    """Plot L_SDF, L_ODE and L_steady per epoch for several runs, one colour per run, and build a table of the main
    settings that differ between them and each run's final losses, to display under the figure.

    Inputs:
        histories (dict): from validation.loss_histories, run name -> {"config", "losses"}
        settings (tuple): settings to consider for the table
    Outputs:
        fig (matplotlib.figure.Figure)
        table (pandas.io.formats.style.Styler): one row per run, run names in the colour of their curves; its
            DataFrame is table.data
        shared (dict): the settings of the list that all runs share
    """
    import pandas as pd
    from matplotlib.colors import to_hex

    names = list(histories)
    colors = [to_hex(plt.cm.tab10(i % 10)) for i in range(len(names))]
    values = {name: {k: histories[name]["config"].get(k, "–") for k in settings} for name in names}
    differing = [k for k in settings if len({_setting(values[n][k]) for n in names}) > 1]
    shared = {k: values[names[0]][k] for k in settings if k not in differing and values[names[0]][k] != "–"}

    losses = {name: histories[name]["losses"] for name in names}
    table = pd.DataFrame({name: {"epochs trained": len(losses[name]),
                                 **{k: _setting(values[name][k]) for k in differing},
                                 **{f"final {loss}": (losses[name][-1, i] if len(losses[name]) else np.nan)
                                    for i, loss in enumerate(("L_SDF", "L_ODE", "L_steady"))}}
                          for name in names}).T
    finals = [c for c in table.columns if c.startswith("final ")]
    table[finals] = table[finals].astype(float)
    colour_of = dict(zip(names, colors))
    styled = (table.style.format("{:.3g}", subset=finals)
              .map_index(lambda name: f"color: {colour_of[name]}; font-weight: bold", axis=0))

    fig, axes = plt.subplots(1, 3, figsize=(19, 4.5))
    titles = ("L_SDF (lower is better)", "L_ODE before the λ weight (lower is better)", "L_steady (lower is better)")
    for k, (ax, title) in enumerate(zip(axes, titles)):
        for name in names:
            y = losses[name][:, k] if len(losses[name]) else np.empty(0)
            # a log axis drops zeros, e.g. L_steady switched off
            y = np.where(y > 0, y, np.nan)
            ax.semilogy(np.arange(1, len(y) + 1), y, marker="o", markersize=3, color=colour_of[name], label=name)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(True, which="both", alpha=0.3)
    # one legend; the run colours are the same in every panel and in the table
    axes[0].legend(fontsize=8)
    fig.suptitle("Losses across runs (L_ODE jumps when the segment length changes; L_steady differs between Eq. 5 "
                 "and the summed Eq. 6 of earlier runs)", fontsize=10)
    _wrap_titles(fig)
    fig.tight_layout()
    return fig, styled, shared


def plot_consistency(results):
    """Plot integrator convergence, the energy balance residual, and the mismatch of the buffer's motion and momentum."""
    fig, (ax_int, ax_energy, ax_buffer) = plt.subplots(1, 3, figsize=(18, 4.2))
    sweep, training = results["sweep"], results["training"]
    ax_int.loglog(sweep["rtol"], sweep["mse"], marker="o", color="k", label="float64 sweep, against rtol 1e-10")
    ax_int.loglog([training["rtol"]], [training["mse"]], marker="*", markersize=14, linestyle="none", color="tab:orange",
                  label=f"training integration (float32, {training['steps_per_frame']:.2f} steps/frame)")
    ax_int.axhline(results["model_mse"], color="tab:red", linestyle="--", label="model error: rollout against buffer")
    ax_int.invert_xaxis()
    ax_int.set_xlabel("Relative tolerance (atol = 1e-3 · rtol)")
    ax_int.set_ylabel("MSE per element")
    ax_int.set_title("Integration error vs. tolerance (star far below red line: solver not a cause)")

    frames = np.arange(results["energy"]["tight"].shape[1])
    for name, color in (("tight", "k"), ("training", "tab:orange")):
        _band(ax_energy, frames, np.maximum(results["energy"][name], 1e-18), f"{name} tolerance", color)
    ax_energy.set_yscale("log")
    ax_energy.set_xlabel("Frame")
    ax_energy.set_title("Energy balance error |H(t) − H(0) + W(t)| / energy scale (should be near 0)")

    mismatch = results["mismatch"]
    _band(ax_buffer, np.arange(1, mismatch.shape[1] + 1), mismatch, "frames that move by ≥ σ", "tab:blue")
    ax_buffer.axhline(0.7, color="grey", linestyle=":", label="unrelated (≈ 0.7)")
    ax_buffer.set_ylim(0, 1)
    ax_buffer.set_xlabel("Frame")
    # Eq. 2 requires dq/dt = p/m: the stored momentum p̃ must predict how the stored geometry q̃ moves between frames
    ax_buffer.set_title(f"Buffer consistency: does p̃/m predict how q̃ moves (dq/dt = p/m, Eq. 2)? Lower is better: "
                        f"0 agree, ≈ 0.7 unrelated ({results['resolved'].mean():.0%} of frames scored)")
    return _finish(fig)


def plot_shape_quality(result):
    """Plot sign accuracy per frame, and the Chamfer distance to the ground truth next to its own change from frame 0."""
    fig, (ax_sign, ax_chamfer) = plt.subplots(1, 2, figsize=(15, 4.2))
    n_frames = next(iter(result["points"].values()))["sign_accuracy"].shape[1]
    frames = np.asarray(result["frames"])
    for name in result["points"]:
        _band(ax_sign, np.arange(n_frames), 100 * result["points"][name]["sign_accuracy"], LABELS[name], COLORS[name])
        _band(ax_chamfer, frames, 50 * result["meshes"][name]["chamfer"], LABELS[name], COLORS[name], style="-o")
    _band(ax_chamfer, frames, 50 * result["gt_motion"], "ground truth: change from frame 0", "k", style="--")
    ax_sign.set_title("Sign accuracy, % of ground-truth points (higher is better)")
    ax_chamfer.set_title("Chamfer distance to the ground truth, % of domain width (lower is better)")
    for ax in (ax_sign, ax_chamfer):
        ax.set_xlabel("Frame")
    return _finish(fig)


def plot_early_frame_errors(result, sim_ids, view=80, title=None):
    """Plot the decoded buffer's sign accuracy and SDF MSE over the first view frames of each simulation, with a dotted
    line at its last two-drop frame (validation.early_frame_errors)."""
    fig, (ax_acc, ax_mse) = plt.subplots(1, 2, figsize=(14, 4.5))
    for s, sim_id in enumerate(sim_ids):
        line, = ax_acc.plot(100 * result["sign_accuracy"][s, :view], label=sim_id)
        ax_mse.semilogy(result["mse"][s, :view], color=line.get_color(), label=sim_id)
        for ax in (ax_acc, ax_mse):
            ax.axvline(result["early_frames"][sim_id] - 0.5, color=line.get_color(), linestyle=":", linewidth=1)
    ax_acc.set_title("Buffer sign accuracy, % of points (higher is better)")
    ax_mse.set_title("Buffer SDF MSE (lower is better)")
    for ax in (ax_acc, ax_mse):
        ax.set_xlabel("Frame")
    fig.suptitle(title or f"Decoded buffer over the first {view} frames")
    fig = _finish(fig)
    # one legend, with the meaning of the dotted lines
    ax_mse.get_legend().remove()
    ax_acc.legend(fontsize=8, title="dotted: last two-drop frame", title_fontsize=8)
    return fig


def plot_conservation(result):
    """Plot volume and centre of mass along the trajectories, as the paper's Fig. 11: the volume ratio to frame 0 and
    the distance of the centre of mass from the origin, for the ground truth, the reconstructions and novel
    simulations (validation.conservation)."""
    fig, (ax_volume, ax_com) = plt.subplots(1, 2, figsize=(15, 4.5))
    frames = np.asarray(result["frames"])
    styles = {"ground_truth": ("ground truth", "k", "-"), "buffer": (LABELS["buffer"], COLORS["buffer"], ":"),
              "rollout": ("reconstruction (rollout from z0)", COLORS["rollout"], "-"),
              "novel": ("novel simulations", "tab:green", "--")}
    for name, (label, color, style) in styles.items():
        if name in result:
            _band(ax_volume, frames, result[name]["volume_ratio"], label, color, style)
            _band(ax_com, frames, result[name]["com_offset"], label, color, style)
    ax_volume.axhline(1, color="grey", linewidth=1)
    ax_volume.set_ylabel("Volume / volume at frame 0")
    ax_volume.set_title("Volume conservation (paper Fig. 11 left): ratio to the initial volume (closer to 1 is better)")
    ax_com.axhline(0.25, color="grey", linestyle=":", label="paper: below 0.25%")
    ax_com.set_ylabel("% of the domain size")
    ax_com.set_title("Centre of mass (paper Fig. 11 right): distance from the origin, where every ground-truth frame is centred (lower is better)")
    for ax in (ax_volume, ax_com):
        ax.set_xlabel("Frame")
    return _finish(fig)


def plot_latent_training(diagnostics_history, latent_dim=None):
    """Plot how the latent dynamics were learned, per checkpoint: convergence (Sec. 4.2), γ and m, the state at t_steady,
    the spread of the buffer, the local growth rate, and the Hessian spectrum of V at the first and last checkpoint.

    The buffer counts as collapsed when the total variance of q over time falls below latent_dim · σ²: each dimension
    then varies by less than σ, the noise of the Gaussian embedding, so the decoder cannot tell the frames apart.
    latent_dim defaults to the length of the recorded Hessian spectrum; without either, no collapse line is drawn."""
    rows = diagnostics_history or []
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    (ax_conv, ax_damp, ax_rest), (ax_spread, ax_growth, ax_spec) = axes

    # SERIES PER CHECKPOINT
    def series(key, index=None):
        pts = [(r["epoch"], r[key] if index is None else r[key][index]) for r in rows if r.get(key) is not None]
        return zip(*pts) if pts else ((), ())

    def plot(ax, key, label, index=None, log=True, **kw):
        x, y = series(key, index)
        # a log axis drops zeros, e.g. a damping fixed at 0
        if log:
            x, y = zip(*[(a, b) for a, b in zip(x, y) if b > 0]) if any(b > 0 for b in y) else ((), ())
        if x:
            (ax.semilogy if log else ax.plot)(x, y, marker="o", label=label, **kw)
        return bool(x)

    # PANELS
    # the convergence measure: the worst frame's MSE of q, or for runs before 26 the MSE of z over all frames
    if plot(ax_conv, "rollout_mse_q_max", "rollout MSE of q, worst frame") or plot(ax_conv, "rollout_mse", "rollout MSE of z, all frames"):
        ax_conv.axhline(rows[-1]["tolerance"], color="k", linestyle="--", linewidth=1, label="tolerance")
    else:
        plot(ax_conv, "relative_rollout_error", "rollout error / buffer variance")
    plot(ax_damp, "damping", "damping γ (mean)")
    plot(ax_damp, "mass", "mass m (mean)")
    plot(ax_rest, "q_norm", "|q| at t_steady", index=2)
    plot(ax_rest, "p_norm", "|p| at t_steady", index=2)
    plot(ax_spread, "buffer_path_length", "path length of q over the frames")
    plot(ax_spread, "buffer_variance", "total variance of q over time")
    # COLLAPSE LINE: latent_dim · σ², with σ² the recorded tolerance
    spectra_dims = [len(r["hessian_spectrum"]) for r in rows if r.get("hessian_spectrum")]
    dims = latent_dim or (spectra_dims[-1] if spectra_dims else None)
    if dims and rows and rows[-1].get("tolerance"):
        ax_spread.axhline(dims * rows[-1]["tolerance"], color="tab:red", linestyle="--", linewidth=1,
                          label=f"collapse: variance below {dims} · σ²")
    if plot(ax_growth, "growth_rate", "largest Re(λ) of J over the buffer states", log=False):
        ax_growth.axhline(0, color="k", linestyle="--", linewidth=1)
        x, share = series("negative_curvature")
        if x:
            ax_growth.set_title(f"Local growth rate: largest real part of the Jacobian's eigenvalues, unit: 1/frame (above 0: "
                                f"errors grow). V's Hessian has a negative eigenvalue at {100 * share[-1]:.0f}% of buffer states")
    spectra = [r for r in rows if r.get("hessian_spectrum")]
    for r, style in ((spectra[0], ":"), (spectra[-1], "-")) if spectra else ():
        ax_spec.plot(np.arange(1, len(r["hessian_spectrum"]) + 1), r["hessian_spectrum"], style, marker=".",
                     label=f"epoch {r['epoch']}")
    if spectra:
        ax_spec.axhline(0, color="k", linewidth=1)
        ax_spec.set_yscale("symlog", linthresh=max(1e-3 * np.abs(spectra[-1]["hessian_spectrum"]).max(), 1e-12))

    # TITLES
    titles = {ax_conv: "Rollout from z0 against the buffer (lower is better, converged below the tolerance)", ax_damp: "Learned damping γ and mass m. Rising γ brings the latent state to rest; rising m slows how q moves "
                       "(dq/dt = p/m)",
              ax_rest: "Rollout |q| and |p| at t_steady (should fall towards 0)",
              ax_spread: "Spread of the buffer (higher is better). Below the red dashed line, the frames lie within σ "
                         "of each other: collapse",
              ax_growth: ax_growth.get_title() or ("Local growth rate: largest real part of the Jacobian's eigenvalues, "
                                                   "1/frame (above 0: errors grow)"),
              ax_spec: "Hessian spectrum of V, median over buffer states (no negative values: a basin)"}
    for ax, title in titles.items():
        ax.set_title(title)
        ax.set_xlabel("Eigenvalue rank" if ax is ax_spec else "Epoch")
        if not ax.lines:
            ax.text(0.5, 0.5, "not recorded for this run", ha="center", va="center", transform=ax.transAxes, color="grey")
    return _finish(fig)


def save_figure(fig, directory, name, dpi=150):
    """Save a figure of a run to directory/name: a matplotlib figure as PNG, a plotly figure as interactive HTML (it
    loads plotly from the web when opened) and, where kaleido is installed, also as PNG.

    Inputs:
        fig (matplotlib.figure.Figure or plotly.graph_objects.Figure): the figure
        directory (str or Path): folder of the figures, created if missing, e.g. runs/<run>/figures
        name (str): file name without extension
        dpi (int): resolution of matplotlib PNGs
    Outputs:
        list of Path: the files written
    """
    from pathlib import Path
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # a matplotlib figure; otherwise plotly
    if hasattr(fig, "savefig"):
        path = directory / f"{name}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        return [path]
    written = [directory / f"{name}.html"]
    fig.write_html(written[0], include_plotlyjs="cdn")
    try:
        fig.write_image(directory / f"{name}.png", scale=2)
        written.append(directory / f"{name}.png")
    except Exception as error:
        # kaleido missing or unable to start: the HTML is still saved
        print(f"{name}: saved as HTML only, no PNG ({type(error).__name__}; pip install kaleido for PNGs)")
    return written


def show_plotly(fig):
    """Show a plotly figure so it stays visible wherever the notebook is opened. On Colab the output holds both
    Colab's HTML and plotly's own JSON format, so the figure also appears when the saved notebook is opened in VS Code
    (which does not run the scripts of saved HTML outputs); elsewhere it uses the JSON format, which VS Code and
    JupyterLab draw natively, with HTML for classic notebooks."""
    import sys
    fig.show(renderer="colab+vscode" if "google.colab" in sys.modules else "vscode+notebook_connected")


def plot_phase_portrait(result, sim_names=None, n_sampled=None, height=650):
    """Reduced phase portrait of the paper's Fig. 6 as an interactive plotly figure: zoom by dragging a box, pan,
    double-click to reset the view, hover for the simulation and frame, and click a legend entry to hide or show a
    group of traces (e.g. the grey sampled trajectories). Above the plot, a menu shows one simulation's buffer and
    rollout or all of them, and the Sampled, Buffer and Rollouts buttons hide or show each group.

    PC1 of q against PC1 of p, both fitted on the buffer. As in Fig. 6, the training simulations are rolled out from z0
    until t_steady (one colour per simulation, a circle at z0 and a square at the end) over grey trajectories from
    uniformly sampled initial states; the buffer is added as dots coloured by frame, so a rollout that follows its dots
    reproduces the buffer. The first view covers
    the buffer and the training rollouts; zoom out (or reset the axes) to see the sampled trajectories that leave it.

    Inputs:
        result (dict): from latent_space.latent_geometry
        sim_names (list): names of the training simulations, for the hover text; None numbers them
        n_sampled (int): sampled trajectories to draw; None draws all of them
        height (int): figure height in pixels
    Outputs:
        fig (plotly.graph_objects.Figure): show it with fig.show()
    """
    import plotly.graph_objects as go
    from plotly.colors import qualitative

    # PROJECTION ON PC1 OF q AND p
    pca_q, pca_p = result["pca_q"], result["pca_p"]
    Z_buffer, Z_long, Z_sampled = result["Z_buffer"], result["Z_long"], result["Z_sampled"][:n_sampled]
    d = Z_buffer.shape[-1] // 2
    n_sims, n_frames = Z_buffer.shape[:2]
    names = sim_names or [f"simulation {s}" for s in range(n_sims)]
    project = lambda Z: (pca_q.transform(Z[..., :d].reshape(-1, d))[:, 0].reshape(Z.shape[:-1]),
                         pca_p.transform(Z[..., d:].reshape(-1, d))[:, 0].reshape(Z.shape[:-1]))
    (b_q, b_p), (l_q, l_p), (s_q, s_p) = project(Z_buffer), project(Z_long), project(Z_sampled)

    # TRACES
    # indices of the traces of each group, for the show and hide controls
    fig, sampled, buffer, rollouts = go.Figure(), [], [], []
    for k in range(len(s_q)):
        sampled.append(len(fig.data))
        fig.add_trace(go.Scatter(x=s_q[k], y=s_p[k], mode="lines", line=dict(color="rgba(128,128,128,0.35)", width=1),
                                 name="sampled initial states", legendgroup="sampled", showlegend=k == 0,
                                 hovertemplate=f"sampled {k}, frame %{{customdata}}<extra></extra>",
                                 customdata=np.arange(s_q.shape[1])))
    for s in range(n_sims):
        buffer.append(len(fig.data))
        fig.add_trace(go.Scatter(x=b_q[s], y=b_p[s], mode="markers", name="buffer", legendgroup="buffer",
                                 showlegend=s == 0, customdata=np.arange(n_frames),
                                 marker=dict(size=5, color=np.arange(n_frames), colorscale="Viridis", opacity=0.7,
                                             cmin=0, cmax=n_frames - 1,
                                             colorbar=dict(title="Frame of the buffer") if s == 0 else None,
                                             showscale=s == 0),
                                 hovertemplate=f"{names[s]} buffer, frame %{{customdata}}<extra></extra>"))
    # one colour per simulation for its rollout, its start z0 (circle) and its end at t_steady (square); clicking a
    # simulation in the legend hides or shows all three
    colours = qualitative.Dark2 + qualitative.Set1
    last = l_q.shape[1] - 1
    for s in range(n_sims):
        colour = colours[s % len(colours)]
        rollouts.append([len(fig.data), len(fig.data) + 1])
        fig.add_trace(go.Scatter(x=l_q[s], y=l_p[s], mode="lines", line=dict(color=colour, width=2),
                                 name=f"{names[s]} rollout", legendgroup=f"rollout {s}",
                                 customdata=np.arange(l_q.shape[1]),
                                 hovertemplate=f"{names[s]} rollout, frame %{{customdata}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[l_q[s, 0], l_q[s, -1]], y=[l_p[s, 0], l_p[s, -1]], mode="markers",
                                 legendgroup=f"rollout {s}", showlegend=False,
                                 marker=dict(size=[10, 10], symbol=["circle", "square"], color=colour,
                                             line=dict(color="black", width=1)),
                                 customdata=[0, last],
                                 hovertemplate=[f"{names[s]} z0, frame 0<extra></extra>",
                                                f"{names[s]} rollout end, frame {last} (t_steady)<extra></extra>"]))
    rest_q, rest_p = pca_q.transform(np.zeros((1, d)))[0, 0], pca_p.transform(np.zeros((1, d)))[0, 0]
    fig.add_trace(go.Scatter(x=[rest_q], y=[rest_p], mode="markers", name="rest state z = 0",
                             marker=dict(symbol="x", size=12, color="green"),
                             hovertemplate="rest state z = 0<extra></extra>"))

    # VIEW: the buffer and the training rollouts
    ranges = []
    for values in (np.concatenate([b_q.ravel(), l_q.ravel(), [rest_q]]),
                   np.concatenate([b_p.ravel(), l_p.ravel(), [rest_p]])):
        lo, hi = float(values.min()), float(values.max())
        margin = 0.08 * (hi - lo) or 1.0
        ranges.append([lo - margin, hi + margin])
    # plotly does not wrap titles: short lines, aligned left, with room above the plot, so narrow outputs do not cut them
    title = ("Reduced phase portrait (paper Fig. 6)<br>"
             "<sup>Rollouts following their buffer dots are better (circle: z0, square: end at t_steady)</sup>")
    fig.update_layout(title=dict(text=title, x=0.01, xanchor="left", y=0.98, yanchor="top"), margin=dict(t=110),
                      xaxis=dict(title="PC1 of q", range=ranges[0]), yaxis=dict(title="PC1 of p", range=ranges[1]),
                      height=height, template="plotly_white", legend=dict(orientation="h", y=-0.15))

    # SHOW AND HIDE CONTROLS
    # a hidden trace stays in the legend ("legendonly"), so a legend click shows it again
    rollout_traces = [i for pair in rollouts for i in pair]
    def visible(indices, shown):
        return [{"visible": [True if i in shown else "legendonly" for i in indices]}, indices]
    # one simulation's buffer dots and rollout, or all of them
    per_simulation = buffer + rollout_traces
    choices = [dict(label="All simulations", method="restyle", args=visible(per_simulation, per_simulation))]
    choices += [dict(label=names[s], method="restyle", args=visible(per_simulation, [buffer[s], *rollouts[s]]))
                for s in range(n_sims)]
    # each button hides its group on the first click and shows it on the second
    toggles = [dict(label=label, method="restyle", args=[{"visible": "legendonly"}, indices],
                    args2=[{"visible": True}, indices])
               for label, indices in (("Sampled", sampled), ("Buffer", buffer), ("Rollouts", rollout_traces)) if indices]
    fig.update_layout(updatemenus=[
        dict(type="dropdown", buttons=choices, x=1, xanchor="right", y=1.17, yanchor="top", showactive=True),
        dict(type="buttons", direction="left", buttons=toggles, x=1, xanchor="right", y=1.08, yanchor="top",
             showactive=False)])
    return fig


def plot_explained_variance(result):
    """Cumulative explained variance ratio of the buffer's q and p, the figure next to "90% with less than 5
    components" in the paper (Sec. 5.1). A buffer whose curves rise in a straight line (about 1/d per component) has
    no low-dimensional structure, as when it is still at its random start; a collapsed buffer reaches 100% at once
    because it barely varies, so read this with the total variance in the summary table.

    Inputs:
        result (dict): from latent_space.latent_geometry
    Outputs:
        fig (matplotlib.figure.Figure)
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    components = np.arange(1, len(result["cumulative_q"]) + 1)
    ax.plot(components, result["cumulative_q"], "-", color="tab:blue", marker=".", label="q")
    ax.plot(components, result["cumulative_p"], "--", color="tab:orange", marker=".", label="p")
    ax.plot(components, components / len(components), ":", color="grey", label="no structure (equal share)")
    ax.axhline(0.9, color="grey", linestyle="-.", linewidth=0.8, label="90%")
    ax.set_ylim(min(0.5, result["cumulative_q"][0], result["cumulative_p"][0], 1 / len(components)) - 0.02, 1.02)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Cumulative explained variance ratio")
    ax.set_title("Cumulative explained variance of the buffer (a steeper rise is better; paper Sec. 5.1: 90% with less than 5 components)")
    return _finish(fig)


def plot_pca_embedding(pca, Y_new=None):
    """Plot the convex hull of the 2D embedding of the latent vectors, with optional new points.
    Inputs:
        Y_new (np.ndarray, optional): new points to plot on the embedding
    """
    Y = pca.reduced_data 
    hull = ConvexHull(Y)
    loop = np.append(hull.vertices, hull.vertices[0])
    plt.figure(figsize=(6, 6))
    plt.plot(Y[loop, 0], Y[loop, 1], 'r-')
    if Y_new is not None:
        plt.scatter(*np.asarray(Y_new).T, marker='x', label="sampled z0", s=50)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.title(f'2D embedding of z0 ({pca.total_explained_variance:.2f} of the variance; sampled z0 should stay inside the hull)')
    plt.legend()
    plt.show()
