"""One-page summaries of experiments for experiments.ipynb: a small group of runs compared on the settings that differ
between them, their final metrics, their losses and their compute. A page is a self-contained HTML fragment in the
style of the profiler reports (inline CSS, figures embedded as PNG), shown in the notebook and saved with
profiler.save_html.

Every value comes from what the runs recorded: config.json, the metrics stored in checkpoint_latest.pt (the
checkpoint diagnostics of the trainer) and the profile records; nothing is recomputed.
"""
import base64
import html
import io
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
    # every setting of a run is in its config.json; the page sits in figures/experiments/, two folders below runs/
    configs = ", ".join(f'<a href="../../runs/{html.escape(n)}/config.json">{html.escape(n)}</a>' for n in names)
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
            f'<div class="card"><h3>Compute</h3>{compute_html}</div></div>')
