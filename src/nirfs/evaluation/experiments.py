"""One-page summaries of experiments for experiments.ipynb: a small group of runs compared on the settings that differ
between them, their final metrics, their losses and their compute. A page is a self-contained HTML fragment in the
style of the profiler reports (inline CSS, figures embedded as PNG), shown in the notebook and saved with
profiler.save_html.

Every value comes from what the runs recorded: config.json, the metrics stored in checkpoint_latest.pt (the
checkpoint diagnostics of the trainer) and the profile records; nothing is recomputed.

Links to a run's folders (its settings, reports and figures, for a deep dive) open them in Google Drive. A Drive link
needs the folder's id, which a mounted Drive stores with it (drive_url); where it cannot be read, the link is relative
to the saved page instead, which works when the page is opened from the Drive folder on a computer.
"""
import base64
import html
import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import to_hex

from src.nirfs.evaluation import plots
from src.nirfs.evaluation.validation import loss_histories
from src.nirfs.profiler import CSS, _num, _table, compute_summary, plot_compute
from src.nirfs.storage import checkpoint_metrics

# final metrics of a run, from its checkpoint: key -> (label, which is better)
METRICS = {"epoch": ("Epochs trained", None),
           "rollout_mse_q_max": ("Rollout from z0: worst-frame MSE of q", "lower"),
           "rollout_mse": ("Rollout from z0: mean MSE", "lower"),
           "buffer_sign_accuracy_min": ("Buffer: worst-frame sign accuracy", "higher"),
           "buffer_sdf_mse": ("Buffer: SDF MSE", "lower"),
           "growth_rate": ("Largest local growth rate, 1/frame", "lower"),
           "damping": ("Mean damping γ", None),
           "loss_sdf": ("Final L_SDF", "lower"),
           "loss_ode": ("Final L_ODE", "lower"),
           "loss_steady": ("Final L_steady", "lower")}

# compute of a run, from its profile records: column of profiler.compute_summary -> which is better
COMPUTE = {"device": None, "training hours": "lower", "minutes per epoch": "lower", "ms per batch": "lower",
           "solver steps per batch": "lower", "peak GPU memory, MB": "lower"}

# DRIVE LINKS
# attribute holding a file's Drive id: on Colab's mounted Drive, and with Google Drive for desktop on macOS
DRIVE_ID_ATTRIBUTES = ("user.drive.id", "com.google.drivefs.item-id#S")


def drive_url(path):
    """Google Drive link of a file or folder on a mounted Drive, or None when its Drive id cannot be read (not on
    Drive, or a mount that does not expose ids).

    Inputs:
        path (str or Path): file or folder under the mounted Drive
    Outputs:
        str or None: https://drive.google.com/file/d/<id>/view for a file, .../drive/folders/<id> for a folder
    """
    path = Path(path)
    if not path.exists():
        return None
    item_id = None
    for name in DRIVE_ID_ATTRIBUTES:
        try:
            if hasattr(os, "getxattr"):
                item_id = os.getxattr(path, name).decode()
            elif sys.platform == "darwin":
                item_id = subprocess.run(["xattr", "-p", name, str(path)], capture_output=True, text=True,
                                         check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            continue
        if item_id:
            break
    if not item_id:
        return None
    return (f"https://drive.google.com/drive/folders/{item_id}" if path.is_dir()
            else f"https://drive.google.com/file/d/{item_id}/view")


def _link(path, text, relative):
    """A link to a run's file in Google Drive, or to its path relative to the saved page when it has no Drive id."""
    url = drive_url(path) or relative
    return f'<a href="{html.escape(url)}" target="_blank">{html.escape(text)}</a>'


def _deep_dive(runs_dir, names, header):
    """Table of links to each run's folders for a deep dive: the run folder (checkpoint and config.json), its profile
    folder (training and generation reports) and its figures folder (everything evaluate.ipynb, view.ipynb and this
    notebook saved)."""
    runs_dir = Path(runs_dir)
    # the page is saved in figures/experiments/, two folders below the Drive folder that holds runs/
    folders = [("Run folder: checkpoint and settings", ""), ("Profile folder: training and generation reports", "profile"),
               ("Figures folder: evaluation figures and 3D views", "figures")]
    rows = [[label] + [_link(runs_dir / n / part, "open", f"../../runs/{n}/{part}") if (runs_dir / n / part).is_dir()
                       else "–" for n in names] for label, part in folders]
    return _table(header, rows, numeric_from=len(header))


def _png(fig, alt):
    """A matplotlib figure as an embedded PNG; the figure is closed, so the notebook shows it only once."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return (f'<img alt="{html.escape(alt)}" style="width:100%" '
            f'src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}">')


def _compare_rows(values, better):
    """Table rows of one value per run, the best one in bold where lower or higher is better.

    Inputs:
        values (dict): row label -> list of values, one per run
        better (dict): row label -> "lower", "higher" or None
    Outputs:
        list of rows for profiler._table
    """
    rows = []
    for label, row in values.items():
        numbers = [float(v) if isinstance(v, (int, float, np.number)) and not isinstance(v, bool) else np.nan for v in row]
        finite = [v for v in numbers if np.isfinite(v)]
        best = None
        if better.get(label) and len(finite) > 1 and len(set(finite)) > 1:
            best = min(finite) if better[label] == "lower" else max(finite)
        cells = [(f"<b>{_num(n)}</b>" if n == best else _num(n)) if np.isfinite(n) else html.escape(str(v) if v is not None else "–")
                 for v, n in zip(row, numbers)]
        rows.append([html.escape(label)] + cells)
    return rows


def render_experiment(title, runs_dir, runs, note=""):
    """One page comparing the runs of an experiment: settings that differ, final metrics, losses and compute.

    Inputs:
        title (str): heading, e.g. "Experiment 1"
        runs_dir (str or Path): directory with one folder per run
        runs (list): run names
        note (str): subtitle, e.g. what the experiment tests
    Outputs:
        str: the HTML fragment
    """
    # RUNS
    runs_dir = Path(runs_dir)
    histories = loss_histories(runs_dir, runs)
    names = list(histories)
    if not names:
        return (f'<style>{CSS}</style><div class="nirfs-prof"><h2>{html.escape(title)}</h2>'
                f'<p class="sub">None of {", ".join(runs)} has a checkpoint in {html.escape(str(runs_dir))}.</p></div>')
    # run names in the colours of their loss curves (plots.plot_run_losses)
    header = ["", *(f'<span style="color:{to_hex(plt.cm.tab10(i % 10))}">{html.escape(n)}</span>'
                    for i, n in enumerate(names))]

    # SETTINGS
    loss_fig, loss_table, _ = plots.plot_run_losses(histories)
    settings = loss_table.data.drop(columns=[c for c in loss_table.data.columns
                                             if c.startswith("final ") or c == "epochs trained"])
    setting_rows = [[html.escape(k)] + [html.escape(str(settings.loc[n, k])) for n in names] for k in settings.columns]
    # every setting of a run is in its config.json, linked in Google Drive
    configs = ", ".join(_link(runs_dir / n / "config.json", n, f"../../runs/{n}/config.json") for n in names)
    settings_html = (_table(header, setting_rows) if setting_rows
                     else '<p class="sub">None of the main settings differ.</p>')

    # RESULTS
    metrics = {n: checkpoint_metrics(runs_dir / n / "checkpoint_latest.pt") for n in names}
    # L_steady switched off records 0, which is no result to compare
    for n in names:
        if not histories[n]["config"].get("steady_loss", True):
            metrics[n]["loss_steady"] = None
    results_html = _table(header, _compare_rows({label: [metrics[n].get(key) for n in names]
                                                 for key, (label, _) in METRICS.items()},
                                                {label: better for label, better in METRICS.values()}))

    # COMPUTE
    compute, _ = compute_summary(runs_dir, names)
    if len(compute):
        present = [c for c in COMPUTE if c in compute.columns]
        compute_rows = _compare_rows({c: [compute.loc[n, c] if n in compute.index else None for n in names]
                                      for c in present}, COMPUTE)
        compute_html = (_table(header, compute_rows) + '<p class="sub" style="margin-top:8px">Only runs on the same '
                        'device compare.</p>' + _png(plot_compute(compute), "Time per batch and training hours"))
    else:
        compute_html = '<p class="sub">No run of this experiment was trained with the profiler.</p>'

    # PAGE
    sub = f"{' vs '.join(names)}{' · ' + note if note else ''}"
    return (f'<style>{CSS}</style><div class="nirfs-prof"><h2>{html.escape(title)}</h2><p class="sub">{html.escape(sub)}</p>'
            f'<div class="card"><h3>What differs</h3><p class="sub">The main settings that differ. Every setting is in '
            f'each run\'s config.json: {configs}.</p>{settings_html}</div>'
            f'<div class="card"><h3>Results</h3><p class="sub">Recorded at the last checkpoint; the better value in bold '
            f'where lower or higher is better.</p>{results_html}</div>'
            f'<div class="card"><h3>Losses</h3>{_png(loss_fig, "Losses per epoch")}</div>'
            f'<div class="card"><h3>Compute</h3>{compute_html}</div>'
            f'<div class="card"><h3>Deep dive</h3><p class="sub">Each run\'s folders in Google Drive. Drive previews HTML '
            f'files as text; download them, or open them from the Drive folder on a computer, to see them as pages.</p>'
            f'{_deep_dive(runs_dir, names, header)}</div></div>')


def render_generation(title, runs_dir, runs, checkpoint="checkpoint_latest.pt"):
    """The generation reports of the runs of an experiment, side by side: each run's report as
    profiling_and_generation.ipynb saved it (profile/generation.html), unchanged. Runs without a report get a note.

    Inputs:
        title (str): heading, e.g. "Experiment 1"
        runs_dir (str or Path): directory with one folder per run
        runs (list): run names
        checkpoint (str): checkpoint the reports were made with (generation_<checkpoint>.html for another than the latest)
    Outputs:
        str: the HTML fragment
    """
    from src.nirfs.storage import checkpoint_suffix

    # REPORTS
    reports = []
    for run in runs:
        path = Path(runs_dir) / run / "profile" / f"generation{checkpoint_suffix(checkpoint)}.html"
        if path.exists():
            # the saved page is a doctype, charset and title line, then the report
            reports.append(path.read_text().split("\n", 1)[-1])
        else:
            reports.append(f'<style>{CSS}</style><div class="nirfs-prof"><h2>Generation profile · {html.escape(run)}</h2>'
                           f'<p class="sub">No generation report for {html.escape(checkpoint)} yet: run the Generation '
                           f'section of profiling_and_generation.ipynb with RUN_NAME = "{html.escape(run)}".</p></div>')

    # PAGE
    # side by side where the page is wide enough, one below the other otherwise
    return (f'<style>{CSS}</style><div class="nirfs-prof" style="max-width:none"><h2>{html.escape(title)}: generation</h2>'
            f'<p class="sub">{" vs ".join(html.escape(r) for r in runs)}. Speedups compare different machines, since the '
            f'bakes\' hardware is not recorded; only runs profiled on the same device and grid compare.</p></div>'
            '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:12px;align-items:start">'
            + "".join(f"<div>{r}</div>" for r in reports) + "</div>")
