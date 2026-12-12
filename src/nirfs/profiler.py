"""Training and generation profilers: time and GPU memory per part of a batch, written to an HTML report in the run
directory and optionally shown live in the notebook.

Sections: the training profiler, the HTML report (inline SVG and CSS only, so it renders in VS Code and Colab outputs
where scripts may not run; hover text uses SVG title elements), the cross-validation overview (one row per fold, from
each fold's profile records), compute across runs (for profiling_and_generation.ipynb), and the generation profiler
(cost of a NIRFS simulation against its Blender bake, in the three levels of the paper's Table 1).
"""

import html
import json
import re
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch as tc

# parts of a training batch, in the order they run; each keeps its colour in every chart
PHASES = ["data", "transfer", "ode_forward", "inr_forward", "backward", "optim_inr", "optim_dhnode", "logging"]
LABELS = {"data": "Data loading", "transfer": "Host to GPU", "ode_forward": "DHNODE rollout",
          "inr_forward": "INR and losses", "backward": "Backward", "optim_inr": "Adam INR and buffer",
          "optim_dhnode": "Adam DHNODE", "logging": "Logging"}
TASK_LABELS = {"rollout_error": "Rollout error", "diagnostics": "Latent diagnostics", "checkpoint": "Checkpoint"}


class NullProfiler:
    """No-op profiler, used when training runs without one."""
    def start_epoch(self, epoch, num_epochs=None, n_batches=None): pass
    def begin(self, name): pass
    def end_batch(self, **record): pass
    def resume(self, start_epoch): pass
    def interrupt(self): pass
    def log_checkpoint(self, record): pass
    def end_epoch(self, epoch): pass
    def finish(self): pass

    @contextmanager
    def task(self, name, epoch):
        yield


# TRAINING PROFILER
class TrainingProfiler:
    def __init__(self, run_dir, device, run_name="", live=True, live_every=25,
                 kernel_trace_step=10, kernel_trace_batches=2, export_trace=False):
        """Time every part of a training batch and write an HTML report to run_dir/profile/.

        Input:
            run_dir (str or Path): Run directory; the report goes into its profile/ folder
            device (str or tc.device): Training device; on a GPU each part is timed after a synchronize
            run_name (str): Name shown in the report
            live (bool): Show and update the report in the notebook output
            live_every (int): Batches between live updates
            kernel_trace_step (int or None): Global step at which torch.profiler records GPU kernels, None to skip
            kernel_trace_batches (int): Batches recorded by torch.profiler
            export_trace (bool): Also save the kernel trace as trace.json (viewable at ui.perfetto.dev)
        """
        self.out_dir = Path(run_dir) / "profile"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cuda = tc.device(device).type == "cuda"
        self.run_name = run_name
        self.live, self.live_every = live, live_every
        self.kernel_trace_step, self.kernel_trace_batches, self.export_trace = kernel_trace_step, kernel_trace_batches, export_trace

        self.device_name = tc.cuda.get_device_name(0) if self.cuda else "CPU"
        self.total_memory_mb = tc.cuda.get_device_properties(0).total_memory / 2**20 if self.cuda else None

        # records of earlier sessions, so a resumed run keeps its history
        self.batches = self._read_jsonl("batches.jsonl")
        self.tasks = self._read_jsonl("tasks.jsonl")
        self.checkpoints = self._read_jsonl("checkpoints.jsonl")
        kernels_path = self.out_dir / "kernels.json"
        self.kernels = json.loads(kernels_path.read_text()) if kernels_path.exists() else None
        self._unsaved_batches, self._unsaved_tasks, self._unsaved_checkpoints = [], [], []

        # position in the run, for the progress bar and time estimate
        self.progress = {"status": "running", "epoch": None, "num_epochs": None, "batch": 0, "n_batches": None}
        self._phase, self._t, self._phases = None, None, {}
        self._region = None
        self._torch_profiler, self._traced = None, 0
        self._handle = None

    def _read_jsonl(self, name):
        path = self.out_dir / name
        return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []

    def _now(self):
        """Current time in seconds, after the GPU has finished the work queued so far"""
        if self.cuda:
            tc.cuda.synchronize()
        return time.perf_counter()

    def start_epoch(self, epoch, num_epochs=None, n_batches=None):
        """Start timing an epoch; each batch starts in the data phase (waiting for the loader)."""
        self.progress.update(epoch=epoch, num_epochs=num_epochs, n_batches=n_batches, batch=0)
        self._phase, self._t, self._phases = "data", self._now(), {}

    def begin(self, name):
        """End the current part of the batch and start the part called name"""
        t = self._now()
        if self._phase is not None:
            self._phases[self._phase] = self._phases.get(self._phase, 0.0) + 1e3 * (t - self._t)
        # label the part for torch.profiler, so kernels are attributed to it
        if self._region is not None:
            self._region.__exit__(None, None, None)
            self._region = None
        if name is not None:
            self._region = tc.profiler.record_function(f"nirfs/{name}")
            self._region.__enter__()
        self._phase, self._t = name, t

    def end_batch(self, step, epoch, seg_len, losses, solver_stats=None):
        """Close and store the batch record, then start timing the next batch's data loading.

        Input:
            step (int): Global step
            epoch (int): Epoch
            seg_len (int): Segment length
            losses (list): [SDF, ODE, steady] losses
            solver_stats (dict): torchode statistics of the rollout (n_steps, n_f_evals)
        """
        self.begin(None)
        record = {"step": step, "epoch": epoch, "seg_len": seg_len, "losses": [float(l) for l in losses],
                  "phases": {k: round(v, 3) for k, v in self._phases.items()},
                  "wall_ms": round(sum(self._phases.values()), 3)}
        if solver_stats:
            for key in ("n_steps", "n_f_evals"):
                if key in solver_stats:
                    record[key] = float(tc.as_tensor(solver_stats[key]).float().mean())
        if self.cuda:
            record["mem_peak_mb"] = round(tc.cuda.max_memory_allocated() / 2**20, 1)
            tc.cuda.reset_peak_memory_stats()
        self.batches.append(record)
        self._unsaved_batches.append(record)
        self.progress["batch"] += 1

        self._kernel_trace(step)
        if self.live and len(self.batches) % self.live_every == 0:
            self.show()
        self._phase, self._t, self._phases = "data", self._now(), {}

    def _kernel_trace(self, step):
        """Record GPU kernels of a few batches with torch.profiler, starting after kernel_trace_step."""
        if not self.cuda or self.kernel_trace_step is None or self.kernels is not None:
            return
        if self._torch_profiler is None and step == self.kernel_trace_step:
            activities = [tc.profiler.ProfilerActivity.CPU, tc.profiler.ProfilerActivity.CUDA]
            self._torch_profiler = tc.profiler.profile(activities=activities)
            self._torch_profiler.start()
            self._trace_start, self._traced = len(self.batches), 0
        elif self._torch_profiler is not None:
            self._traced += 1
            if self._traced >= self.kernel_trace_batches:
                self._torch_profiler.stop()
                self.kernels = self._summarize_kernels(self._torch_profiler, self.batches[self._trace_start:])
                (self.out_dir / "kernels.json").write_text(json.dumps(self.kernels))
                if self.export_trace:
                    self._torch_profiler.export_chrome_trace(str(self.out_dir / "trace.json"))
                self._torch_profiler = None

    @staticmethod
    def _summarize_kernels(prof, batches):
        """GPU kernel time per part of the batch and the most expensive operations, from a torch.profiler record"""
        def device_ms(event, self_time=False):
            names = ["self_device_time_total", "self_cuda_time_total"] if self_time else ["device_time_total", "cuda_time_total"]
            for name in names:
                if hasattr(event, name):
                    return getattr(event, name) / 1e3
            return 0.0

        events = prof.key_averages()
        kernel_total = sum(device_ms(e, self_time=True) for e in events)
        regions = {e.key[len("nirfs/"):]: device_ms(e) for e in events if e.key.startswith("nirfs/")}
        ops = sorted((e for e in events if not e.key.startswith("nirfs/")), key=lambda e: -device_ms(e, self_time=True))
        n = max(len(batches), 1)
        return {
            "batches": len(batches),
            "wall_ms": sum(b["wall_ms"] for b in batches) / n,
            "phase_wall_ms": {p: sum(b["phases"].get(p, 0.0) for b in batches) / n for p in PHASES},
            "kernel_ms": kernel_total / n,
            "region_kernel_ms": {p: v / n for p, v in regions.items()},
            "top_ops": [{"name": e.key, "calls": e.count // n, "kernel_ms": device_ms(e, self_time=True) / n,
                         "cpu_ms": e.cpu_time_total / 1e3 / n} for e in ops[:12]],
        }

    @contextmanager
    def task(self, name, epoch):
        """Time a task that runs once per epoch, such as the rollout error or saving the checkpoint"""
        start = self._now()
        with tc.profiler.record_function(f"nirfs/{name}"):
            yield
        record = {"epoch": epoch, "name": name, "ms": round(1e3 * (self._now() - start), 1)}
        self.tasks.append(record)
        self._unsaved_tasks.append(record)

    def log_checkpoint(self, record):
        """Store the metrics of a checkpoint (rollout error, m, γ, |q|, |p|, λ, segment length)."""
        # numpy floats to plain floats, so the record is JSON-serializable
        record = {k: (float(v) if isinstance(v, np.floating) else v) for k, v in record.items()}
        if record.get("converged"):
            self.progress["status"] = f"converged at epoch {record['epoch']}"
        self.checkpoints.append(record)
        self._unsaved_checkpoints.append(record)

    def end_epoch(self, epoch):
        """Append the epoch's records to the run directory and rewrite the report."""
        for name, records in (("batches.jsonl", self._unsaved_batches), ("tasks.jsonl", self._unsaved_tasks),
                              ("checkpoints.jsonl", self._unsaved_checkpoints)):
            if records:
                with open(self.out_dir / name, "a") as f:
                    f.writelines(json.dumps(r) + "\n" for r in records)
                records.clear()
        self.write()
        if self.live:
            self.show()

    def resume(self, start_epoch):
        """Prepare to train from start_epoch (0-based): drop records of epoch start_epoch onwards, which the checkpoint
        does not cover and will be retrained, from memory and from disk."""
        keep = lambda records, first_dropped: [r for r in records if r.get("epoch") is None or r["epoch"] < first_dropped]
        self.batches, self.tasks = keep(self.batches, start_epoch), keep(self.tasks, start_epoch)
        # checkpoint records count epochs from 1
        self.checkpoints = keep(self.checkpoints, start_epoch + 1)
        self._unsaved_batches, self._unsaved_tasks, self._unsaved_checkpoints = [], [], []
        for name, records in (("batches.jsonl", self.batches), ("tasks.jsonl", self.tasks), ("checkpoints.jsonl", self.checkpoints)):
            (self.out_dir / name).write_text("".join(json.dumps(r) + "\n" for r in records))
        self.progress.update(status="running", epoch=None, batch=0)
        # show the report again in the cell that resumes
        self._handle = None

    def interrupt(self):
        """Mark the run as interrupted and write the report; the interrupted epoch's records are not saved."""
        if self._torch_profiler is not None:
            self._torch_profiler.stop()
            self._torch_profiler = None
        self.progress["status"] = "interrupted"
        self.write()
        if self.live:
            self.show()

    def finish(self):
        """Close an unfinished kernel trace (e.g. after an early stop) and write the final report."""
        if self._torch_profiler is not None:
            self._torch_profiler.stop()
            self._torch_profiler = None
        if self.progress["status"] == "running":
            self.progress["status"] = "finished"
        self.end_epoch(None)

    def write(self):
        """Write the report to run_dir/profile/profile.html and return its path"""
        return save_html(self.render(), self.out_dir / "profile.html", "Training profile")

    def show(self):
        """Show the report in the notebook output, replacing the previous version"""
        try:
            from IPython.display import HTML, display
        except ImportError:
            return
        if self._handle is None:
            self._handle = display(HTML(self.render()), display_id=True)
        else:
            self._handle.update(HTML(self.render()))

    def render(self):
        """The report as a self-contained HTML fragment"""
        return render_report(self.batches, self.tasks, self.kernels, checkpoints=self.checkpoints, progress=self.progress,
                             run_name=self.run_name, device_name=self.device_name, total_memory_mb=self.total_memory_mb)


def load_report(run_dir, include_training=True):
    """Rebuild a finished run's report from its records and return the HTML. include_training=False shows only the
    cost of training; losses and latent diagnostics are in evaluate.ipynb."""
    out_dir = Path(run_dir) / "profile"
    read = lambda name: [json.loads(l) for l in (out_dir / name).read_text().splitlines() if l] if (out_dir / name).exists() else []
    kernels = json.loads((out_dir / "kernels.json").read_text()) if (out_dir / "kernels.json").exists() else None
    return render_report(read("batches.jsonl"), read("tasks.jsonl"), kernels, checkpoints=read("checkpoints.jsonl"),
                         run_name=Path(run_dir).name, include_training=include_training)


# HTML REPORT

CSS = """
.nirfs-prof { color-scheme: light;
  --surface: #fcfcfb; --plane: #f9f9f7; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --ring: rgba(11,11,11,0.10);
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; --s5: #e87ba4; --s6: #008300; --s7: #6250d6; --s8: #e34948;
  --on-s4: #0b0b0b; --track: #cde2fb; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .nirfs-prof { color-scheme: dark;
  --surface: #1a1a19; --plane: #0d0d0d; --ink: #f0efec; --ink-2: #c3c2b7; --grid: #2c2c2a; --axis: #383835;
  --ring: rgba(255,255,255,0.10);
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s7: #9085e9; --s8: #e66767;
  --on-s4: #ffffff; --track: #184f95; } }
:root[data-theme="dark"] .nirfs-prof, .vscode-dark .nirfs-prof { color-scheme: dark;
  --surface: #1a1a19; --plane: #0d0d0d; --ink: #f0efec; --ink-2: #c3c2b7; --grid: #2c2c2a; --axis: #383835;
  --ring: rgba(255,255,255,0.10);
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s7: #9085e9; --s8: #e66767;
  --on-s4: #ffffff; --track: #184f95; }
.nirfs-prof { background: var(--plane); color: var(--ink); font: 13px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif;
  padding: 16px; border-radius: 8px; max-width: 980px; box-sizing: border-box; }
.nirfs-prof * { box-sizing: border-box; }
.nirfs-prof h2 { font-size: 17px; margin: 0 0 2px; font-weight: 600; }
.nirfs-prof h3 { font-size: 14px; margin: 0 0 2px; font-weight: 600; }
.nirfs-prof .sub { color: var(--ink-2); margin: 0 0 12px; }
.nirfs-prof .card { background: var(--surface); border: 1px solid var(--ring); border-radius: 8px; padding: 14px 16px; margin-top: 12px; }
.nirfs-prof .tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 8px; }
.nirfs-prof .tile { background: var(--surface); border: 1px solid var(--ring); border-radius: 8px; padding: 10px 12px; }
.nirfs-prof .tile .label { color: var(--ink-2); font-size: 12px; }
.nirfs-prof .tile .value { font-size: 20px; font-weight: 600; margin-top: 2px; }
.nirfs-prof .tile .note { color: var(--muted); font-size: 11px; }
.nirfs-prof .seg { display: flex; gap: 2px; height: 28px; margin: 10px 0 8px; }
.nirfs-prof .seg div { border-radius: 4px; color: #fff; font-size: 11px; font-weight: 600; padding: 6px 6px 0;
  white-space: nowrap; overflow: visible; min-width: 0; }
.nirfs-prof .legend { display: flex; flex-wrap: wrap; gap: 4px 14px; color: var(--ink-2); font-size: 12px; margin: 6px 0; }
.nirfs-prof .key { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
.nirfs-prof .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }
.nirfs-prof .grid2 .card { margin-top: 0; }
.nirfs-prof svg { width: 100%; height: auto; display: block; overflow: visible; }
.nirfs-prof svg text { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
.nirfs-prof svg .end { fill: var(--ink-2); }
.nirfs-prof details { margin-top: 8px; color: var(--ink-2); }
.nirfs-prof summary { cursor: pointer; font-size: 12px; }
.nirfs-prof .scroll { overflow-x: auto; }
.nirfs-prof table { border-collapse: collapse; width: 100%; font-size: 12px; margin-top: 6px; }
.nirfs-prof th { text-align: left; color: var(--ink-2); font-weight: 600; border-bottom: 1px solid var(--axis); padding: 4px 8px 4px 0; }
.nirfs-prof td { border-bottom: 1px solid var(--grid); padding: 4px 8px 4px 0; font-variant-numeric: tabular-nums; color: var(--ink); }
.nirfs-prof td.num, .nirfs-prof th.num { text-align: right; }
.nirfs-prof .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }
.nirfs-prof .section { font-size: 12px; font-weight: 600; color: var(--ink-2); text-transform: uppercase; letter-spacing: 0.04em; margin: 20px 0 0; }
.nirfs-prof .meter { height: 8px; border-radius: 4px; background: var(--track); margin: 8px 0 4px; overflow: hidden; }
.nirfs-prof .meter div { height: 100%; border-radius: 4px; background: var(--s1); }
.nirfs-prof .progress { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 4px 16px; color: var(--ink-2); font-size: 12px; }
.nirfs-prof .status { color: var(--ink); font-weight: 600; }
"""

COLOR = {p: f"var(--s{i + 1})" for i, p in enumerate(PHASES)}
TEXT_ON = {p: ("var(--on-s4)" if p == "inr_forward" else "#fff") for p in PHASES}


def _ms(v):
    """Milliseconds in a compact, readable form"""
    if v is None or not np.isfinite(v):
        return "–"
    if v >= 1e4:
        return f"{v / 1e3:,.1f} s"
    if v >= 100:
        return f"{v:,.0f} ms"
    return f"{v:.1f} ms" if v >= 1 else f"{v:.2f} ms"


def _nice_ticks(vmax, n=4):
    """Round tick values from 0 to at least vmax"""
    if vmax <= 0:
        return [0, 1]
    raw = vmax / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10 * mag)
    return [step * i for i in range(int(np.ceil(vmax / step)) + 1)]


def _nice_span(lo, hi, n=4):
    """Round tick values covering lo to hi, including 0; from 0 to at least hi when all values are positive"""
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    if hi - lo <= 0:
        return [0, 1]
    if lo == 0:
        return _nice_ticks(hi, n)
    raw = (hi - lo) / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10 * mag)
    first, last = int(np.floor(lo / step)), int(np.ceil(hi / step))
    return [round(step * i, 12) for i in range(first, last + 1)]


def _tick_label(v):
    return f"{v / 1e3:g}K" if v >= 1e4 else f"{v:g}"


def _bins(batches, n_bins=120):
    """Group consecutive batches into at most n_bins bins, averaging their records"""
    groups = np.array_split(np.arange(len(batches)), min(n_bins, len(batches)))
    out = []
    for g in groups:
        rows = [batches[i] for i in g]
        mean = lambda key: float(np.mean([r[key] for r in rows if key in r])) if any(key in r for r in rows) else None
        out.append({"first": rows[0]["step"], "last": rows[-1]["step"], "epoch": rows[-1]["epoch"],
                    "phases": {p: float(np.mean([r["phases"].get(p, 0.0) for r in rows])) for p in PHASES},
                    "wall_ms": mean("wall_ms"), "n_steps": mean("n_steps"), "mem_peak_mb": mean("mem_peak_mb"),
                    "losses": [float(np.mean([r["losses"][k] for r in rows])) for k in range(3)]})
    return out


def _top_rounded(x, y, w, h, r):
    """Path of a column with rounded top corners and a square base"""
    r = min(r, w / 2, h)
    return (f"M{x:.2f},{y + h:.2f} V{y + r:.2f} Q{x:.2f},{y:.2f} {x + r:.2f},{y:.2f} H{x + w - r:.2f} "
            f"Q{x + w:.2f},{y:.2f} {x + w:.2f},{y + r:.2f} V{y + h:.2f} Z")


def _stacked_columns(bins):
    """Time per batch over training, split into the parts of the batch"""
    W, H, left, right, top, bottom = 900, 260, 52, 8, 10, 28
    pw, ph = W - left - right, H - top - bottom
    vmax = max(sum(b["phases"].values()) for b in bins)
    ticks = _nice_ticks(vmax)
    scale = ph / ticks[-1]
    slot = pw / len(bins)
    bw = min(24.0, max(slot - 2, 1.0))
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Time per batch over training, split by part">']
    for t in ticks:
        y = top + ph - t * scale
        parts.append(f'<line x1="{left}" x2="{W - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--grid)" stroke-width="1"/>'
                     f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">{_tick_label(t)}</text>')
    parts.append(f'<text x="{left - 6}" y="{top - 2}" text-anchor="end">ms</text>')
    for i, b in enumerate(bins):
        x = left + i * slot + (slot - bw) / 2
        base = top + ph
        steps = f"step {b['first']}" if b["first"] == b["last"] else f"steps {b['first']}–{b['last']}"
        stack = [(p, b["phases"][p] * scale) for p in PHASES if b["phases"][p] * scale > 0.01]
        for j, (p, h) in enumerate(stack):
            gap = 2 if j > 0 and h > 2 else 0
            title = f"{LABELS[p]}: {_ms(b['phases'][p])} ({steps}, epoch {b['epoch'] + 1})"
            y = base - h
            if j == len(stack) - 1:
                shape = f'<path d="{_top_rounded(x, y, bw, h - gap, 4)}"'
            else:
                shape = f'<rect x="{x:.2f}" y="{y:.2f}" width="{bw:.2f}" height="{h - gap:.2f}"'
            parts.append(f'{shape} fill="{COLOR[p]}"><title>{html.escape(title)}</title>{"</path>" if j == len(stack) - 1 else "</rect>"}')
            base = y
    parts.append(f'<line x1="{left}" x2="{W - right}" y1="{top + ph}" y2="{top + ph}" stroke="var(--axis)" stroke-width="1"/>')
    for i in sorted({0, len(bins) // 2, len(bins) - 1}):
        x = left + (i + 0.5) * slot
        parts.append(f'<text x="{x:.1f}" y="{H - 8}" text-anchor="middle">step {bins[i]["last"]}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _num(v):
    """A metric value in a short form, in scientific notation when very large or small"""
    if v is None or not np.isfinite(v):
        return "–"
    return f"{v:.2e}" if v != 0 and (abs(v) >= 1e4 or abs(v) < 1e-2) else f"{v:.3g}"


def _chart(x, series, x_name="step", log=False, unit="", reference=None, empty="Nothing recorded yet."):
    """SVG line chart of one or more series against x, on a linear (negatives allowed) or log y scale.

    Input:
        x (list): x values (steps or epochs)
        series (list): (label, values, colour) per series; values may contain None
        x_name (str): Name of x in axis labels and hover text
        log (bool): Log scale for y
        unit (str): Unit shown in the end label and hover text
        reference (tuple): (value, label) of a horizontal reference line, e.g. a tolerance
        empty (str): Text shown when there is nothing to draw
    """
    pts = [[(xi, v) for xi, v in zip(x, values) if v is not None and np.isfinite(v) and (v > 0 or not log)]
           for _, values, _ in series]
    if not any(pts):
        return f'<p class="sub">{html.escape(empty)}</p>'
    W, H, left, right, top, bottom = 440, 180, 52, 72, 10, 26
    pw, ph = W - left - right, H - top - bottom
    values = [v for p in pts for _, v in p] + ([reference[0]] if reference else [])
    if log:
        lo, hi = int(np.floor(np.log10(min(values)))), int(np.ceil(np.log10(max(values))))
        hi = max(hi, lo + 1)
        ticks = [10.0 ** k for k in range(lo, hi + 1)]
        frac = lambda v: (np.log10(v) - lo) / (hi - lo)
        tick_label = lambda t: f"1e{int(round(np.log10(t)))}" if not 1e-2 <= t < 1e4 else f"{t:g}"
    else:
        ticks = _nice_span(min(values), max(values))
        frac = lambda v: (v - ticks[0]) / (ticks[-1] - ticks[0])
        tick_label = _tick_label
    x0, x1 = min(x), max(x)
    sx = lambda xi: left + ((xi - x0) / (x1 - x0) if x1 > x0 else 0.5) * pw
    sy = lambda v: top + ph - frac(v) * ph

    parts = [f'<svg viewBox="0 0 {W} {H}" role="img">']
    for t in ticks:
        parts.append(f'<line x1="{left}" x2="{W - right}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="var(--grid)" stroke-width="1"/>'
                     f'<text x="{left - 6}" y="{sy(t) + 4:.1f}" text-anchor="end">{tick_label(t)}</text>')
    if reference:
        parts.append(f'<line x1="{left}" x2="{W - right}" y1="{sy(reference[0]):.1f}" y2="{sy(reference[0]):.1f}" '
                     f'stroke="var(--ink-2)" stroke-width="1"/><text x="{W - right + 6}" y="{sy(reference[0]) + 4:.1f}">{reference[1]}</text>')
    parts.append(f'<line x1="{left}" x2="{W - right}" y1="{top + ph}" y2="{top + ph}" stroke="var(--axis)" stroke-width="1"/>')
    for (label, _, color), p in zip(series, pts):
        if not p:
            continue
        poly = " ".join(f"{sx(xi):.1f},{sy(v):.1f}" for xi, v in p)
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        # markers only when points are few, e.g. one per checkpoint
        if len(p) <= 60:
            parts.extend(f'<circle cx="{sx(xi):.1f}" cy="{sy(v):.1f}" r="3" fill="{color}"/>' for xi, v in p[:-1])
        # invisible hover targets, larger than the marks
        name = f"{label}, " if len(series) > 1 else ""
        parts.extend(f'<circle cx="{sx(xi):.1f}" cy="{sy(v):.1f}" r="7" fill="transparent">'
                     f'<title>{html.escape(name)}{x_name} {xi:g}: {_num(v)} {unit}</title></circle>' for xi, v in p)
        xi, v = p[-1]
        parts.append(f'<circle cx="{sx(xi):.1f}" cy="{sy(v):.1f}" r="4" fill="{color}" stroke="var(--surface)" stroke-width="2"/>')
        if len(series) == 1:
            parts.append(f'<text class="end" x="{sx(xi) + 8:.1f}" y="{sy(v) + 4:.1f}">{_num(v)} {unit}</text>')
    for xi in sorted({x0, x1}):
        parts.append(f'<text x="{sx(xi):.1f}" y="{H - 8}" text-anchor="middle">{x_name} {xi:g}</text>')
    parts.append("</svg>")
    legend = ""
    if len(series) > 1:
        legend = '<div class="legend">' + "".join(
            f'<span><span class="key" style="background:{c}"></span>{html.escape(l)}</span>' for l, _, c in series) + "</div>"
    return legend + "".join(parts)


def _legend():
    return '<div class="legend">' + "".join(
        f'<span><span class="key" style="background:{COLOR[p]}"></span>{LABELS[p]}</span>' for p in PHASES) + "</div>"


def _table(header, rows, numeric_from=1):
    head = "".join(f'<th class="{"num" if i >= numeric_from else ""}">{h}</th>' for i, h in enumerate(header))
    body = "".join("<tr>" + "".join(f'<td class="{"num" if i >= numeric_from else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
                   for r in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _training_section(batches, bins, checkpoints, tasks, progress, batch_ms, recent):
    """Progress of the run, the latest metrics, the losses over training and the metrics of every checkpoint"""
    last = batches[-recent:]
    losses = [float(np.mean([b["losses"][k] for b in last])) for k in range(3)]

    # time left from the mean batch time plus the per-epoch task time so far
    bar = ""
    if progress and progress.get("num_epochs") and progress.get("n_batches") and progress.get("epoch") is not None:
        done = progress["epoch"] * progress["n_batches"] + progress["batch"]
        total = progress["num_epochs"] * progress["n_batches"]
        epochs_done = len({b["epoch"] for b in batches})
        task_s = sum(t["ms"] for t in tasks) / 1e3 / max(epochs_done, 1)
        left_s = (total - done) * batch_ms / 1e3 + (progress["num_epochs"] - progress["epoch"] - 1) * task_s
        eta = f"about {left_s / 3600:.1f} h left" if left_s >= 5400 else f"about {left_s / 60:.0f} min left"
        status = progress["status"]
        bar = (f'<div class="card"><div class="progress"><span class="status">{html.escape(status.capitalize())}</span>'
               f'<span>Epoch {progress["epoch"] + 1} of {progress["num_epochs"]} · batch {progress["batch"]} of {progress["n_batches"]}'
               f'{" · " + eta if status == "running" else ""}</span></div>'
               f'<div class="meter"><div style="width:{100 * min(done / total, 1):.1f}%"></div></div></div>')
    elif progress and progress.get("status") != "running":
        bar = f'<div class="card"><div class="progress"><span class="status">{html.escape(progress["status"].capitalize())}</span></div></div>'

    latest = checkpoints[-1] if checkpoints else {}
    tiles = [("Loss SDF", _num(losses[0]), f"mean of the last {len(last)} batches"),
             ("Loss ODE", _num(losses[1]), "before the λ weight"),
             ("Loss steady", _num(losses[2]), ""),
             (("Rollout MSE of q, worst frame" if "rollout_mse_q_max" in latest else "Rollout MSE",
               _num(latest.get("rollout_mse_q_max", latest["rollout_mse"])),
               f"tolerance {latest['tolerance']:.3g}; buffer worst frame {100 * latest['buffer_sign_accuracy_min']:.1f}% "
               f"(required {100 * latest['min_sign_accuracy']:.0f}%)")
              if "rollout_mse" in latest else
              ("Rollout error", _num(latest.get("rollout_error")), "relative to the buffer variance")),
             ("Damping", _num(latest.get("damping")), f"mass {_num(latest['mass'])}" if "mass" in latest else ""),
             ("λ · segment length", f"{_num(latest['lambda'])} · {latest['seg_len']:g}" if "lambda" in latest else "–",
              "at the last checkpoint")]
    tiles_html = '<div class="tiles">' + "".join(
        f'<div class="tile"><div class="label">{l}</div><div class="value">{v}</div><div class="note">{n}</div></div>'
        for l, v, n in tiles) + "</div>"

    x = [b["last"] for b in bins]
    loss_charts = '<div class="grid2" style="margin-top:12px">' + "".join(
        f'<div class="card"><h3>{title}</h3><p class="sub">{note}</p>'
        f'{_chart(x, [(title, [b["losses"][k] for b in bins], "var(--s1)")], log=True)}</div>'
        for k, (title, note) in enumerate([("Loss SDF", "Decoded vs ground-truth signed distances; should fall."),
                                           ("Loss ODE", "Segment rollouts vs the buffer; can rise while the buffer spreads, then should fall."),
                                           ("Loss steady", "q and p at t_steady; should fall as the dynamics learn to settle.")])) + "</div>"

    checkpoint_html = ""
    if checkpoints:
        ep = [c["epoch"] for c in checkpoints]
        get = lambda key, i=None: [(c[key][i] if i is not None else c[key]) if key in c else None for c in checkpoints]
        tolerance = checkpoints[-1].get("tolerance")
        if "rollout_mse" in checkpoints[-1]:
            # convergence needs the rollout MSE below tolerance and every checked buffer frame reconstructed
            pct = lambda key: [100 * v if v is not None else None for v in get(key)]
            # runs before 26 compared the MSE of z over all frames with the tolerance; newer runs the worst frame of q
            key = "rollout_mse_q_max" if "rollout_mse_q_max" in checkpoints[-1] else "rollout_mse"
            what = "MSE of q in the worst frame" if key == "rollout_mse_q_max" else "MSE of z over all frames"
            convergence_html = (
                f'<div class="card"><h3>Rollout MSE</h3><p class="sub">Full rollout from z0 vs the buffer, {what}; '
                f'converged below the tolerance (the Gaussian embedding\'s σ²) once the buffer reconstructs every frame.</p>'
                f'{_chart(ep, [("Rollout MSE", get(key), "var(--s1)")], x_name="epoch", log=True, reference=(tolerance, "tolerance") if tolerance else None)}</div>'
                f'<div class="card"><h3>Buffer reconstruction</h3><p class="sub">Ground-truth points on the correct side of the decoded '
                f'buffer surface (%), at the worst checked frame and on average; converged above the required share.</p>'
                f'{_chart(ep, [("worst frame", pct("buffer_sign_accuracy_min"), "var(--s1)"), ("mean", pct("buffer_sign_accuracy_mean"), "var(--s2)")], x_name="epoch", reference=(100 * checkpoints[-1]["min_sign_accuracy"], "required"))}</div>')
        # older runs (up to training_run_22) logged only the relative rollout error
        else:
            convergence_html = (
                f'<div class="card"><h3>Relative rollout error</h3><p class="sub">Full rollout from z0 vs the buffer, divided by the buffer variance; lower is better.</p>'
                f'{_chart(ep, [("Rollout error", get("rollout_error"), "var(--s1)")], x_name="epoch", log=True)}</div>')
        checkpoint_html = (
            '<div class="grid2" style="margin-top:12px">'
            f'{convergence_html}'
            f'<div class="card"><h3>Mean damping</h3><p class="sub">Should grow from a small start (default 1e-5) if the fluid learns to come to rest.</p>'
            f'{_chart(ep, [("Damping", get("damping"), "var(--s1)")], x_name="epoch", log=True)}</div>'
            f'<div class="card"><h3>|q| of the rollout from frame 0</h3><p class="sub">Should stay bounded and shrink by t_steady.</p>'
            f'{_chart(ep, [("last frame", get("q_norm", 1), "var(--s1)"), ("t_steady", get("q_norm", 2), "var(--s2)")], x_name="epoch", log=True)}</div>'
            f'<div class="card"><h3>|p| of the rollout from frame 0</h3><p class="sub">Momentum; should go to zero by t_steady.</p>'
            f'{_chart(ep, [("last frame", get("p_norm", 1), "var(--s1)"), ("t_steady", get("p_norm", 2), "var(--s2)")], x_name="epoch", log=True)}</div>'
            "</div>")
    return f'<p class="section">Training</p>{bar}{tiles_html}{loss_charts}{checkpoint_html}{_stiffness_section(checkpoints)}'


def _stiffness_section(checkpoints):
    """Stiffness and stability of the dynamics at the buffer per checkpoint, and the Hessian spectrum of V at the first
    and latest checkpoint; empty for older runs without these diagnostics."""
    rows = [c for c in checkpoints if "jacobian_radius" in c]
    if not rows:
        return ""
    ep = [c["epoch"] for c in rows]
    get = lambda key, factor=1.0: [c[key] * factor if c.get(key) is not None else None for c in rows]
    cards = [
        ("Stiffness at the buffer",
         "Largest |eigenvalue| of the Hessian of V (the paper's measure) and the spectral radius of the dynamics, in 1/frame. "
         "Above about 1 the solver needs several steps per frame.",
         _chart(ep, [("Hessian of V", get("hessian_max"), "var(--s1)"),
                     ("Jacobian radius", get("jacobian_radius"), "var(--s2)")], x_name="epoch", log=True)),
        ("Largest local growth rate",
         "Largest real part of the Jacobian's eigenvalues at the buffer, in 1/frame. Above 0, small errors grow along the rollout.",
         _chart(ep, [("Growth rate", get("growth_rate"), "var(--s8)")], x_name="epoch", unit="/frame", reference=(0.0, "stable below"))),
        ("Negative curvature",
         "Share of buffer states where V curves downwards in at least one direction; these states are unstable.",
         _chart(ep, [("Negative curvature", get("negative_curvature", 100.0), "var(--s8)")], x_name="epoch", unit="%")),
        ("Solver steps per frame",
         "Rollout from frame 0 to t_steady; rising steps mean stiffer dynamics and a more expensive integration.",
         _chart(ep, [("Steps per frame", get("steps_per_frame"), "var(--s1)")], x_name="epoch")),
    ]
    spectra = [c for c in rows if c.get("hessian_spectrum")]
    if spectra:
        first, latest = spectra[0], spectra[-1]
        rank = list(range(1, len(latest["hessian_spectrum"]) + 1))
        series = [(f"epoch {latest['epoch']}", latest["hessian_spectrum"], "var(--s1)")]
        if first is not latest:
            series.insert(0, (f"epoch {first['epoch']}", first["hessian_spectrum"], "var(--axis)"))
        n_negative = sum(v < 0 for v in latest["hessian_spectrum"])
        cards.append(("Hessian spectrum of the potential",
                      f"Eigenvalues of the Hessian of V sorted from most negative to most positive, median over buffer states. "
                      f"Below 0 the potential curves downwards: {n_negative} of {len(rank)} directions at epoch {latest['epoch']}. "
                      f"A basin the state can settle into has none.",
                      _chart(rank, series, x_name="rank", reference=(0.0, "0"))))
    body = "".join(f'<div class="card"><h3>{t}</h3><p class="sub">{n}</p>{c}</div>' for t, n, c in cards)
    return f'<p class="section">Stiffness of the dynamics</p><div class="grid2" style="margin-top:12px">{body}</div>'


def render_report(batches, tasks, kernels=None, checkpoints=None, progress=None, run_name="", device_name=None,
                  total_memory_mb=None, recent=50, include_training=True):
    """Build the HTML report from batch records, per-epoch tasks, checkpoint metrics and an optional kernel summary.
    include_training=False keeps only the cost sections."""
    title = f"Training profile{' · ' + html.escape(run_name) if run_name else ''}"
    if not batches:
        return f'<style>{CSS}</style><div class="nirfs-prof"><h2>{title}</h2><p class="sub">No batches recorded yet.</p></div>'

    last = batches[-recent:]
    mean_phase = {p: float(np.mean([b["phases"].get(p, 0.0) for b in last])) for p in PHASES}
    batch_ms = sum(mean_phase.values())
    share = {p: 100 * v / batch_ms if batch_ms > 0 else 0.0 for p, v in mean_phase.items()}
    steps = [b["n_steps"] for b in last if "n_steps" in b]
    mem = [b["mem_peak_mb"] for b in batches if "mem_peak_mb" in b]
    sub = (f"{html.escape(device_name or '')}{' · ' if device_name else ''}{len(batches):,} batches, "
           f"epoch {batches[-1]['epoch'] + 1}, segment length {batches[-1]['seg_len']} · "
           f"updated {datetime.now():%H:%M:%S}")

    tiles = [("Time per batch", _ms(batch_ms), f"mean of the last {len(last)} batches"),
             ("Batches per second", f"{1e3 / batch_ms:.2f}" if batch_ms else "–", ""),
             ("DHNODE share", f"{share['ode_forward'] + share['optim_dhnode']:.0f}%", "rollout and its optimizer step"),
             ("Solver steps", f"{np.mean(steps):.0f}" if steps else "–", "per training rollout"),
             ("Peak GPU memory", f"{max(mem):,.0f} MB" if mem else "–",
              f"of {total_memory_mb:,.0f} MB" if mem and total_memory_mb else "")]
    if kernels and kernels.get("wall_ms"):
        tiles.append(("GPU busy", f"{100 * kernels['kernel_ms'] / kernels['wall_ms']:.0f}%", "kernel time / batch time"))
    tiles_html = '<div class="tiles">' + "".join(
        f'<div class="tile"><div class="label">{l}</div><div class="value">{v}</div><div class="note">{n}</div></div>'
        for l, v, n in tiles) + "</div>"

    seg = "".join(
        f'<div style="flex:{max(share[p], 0.0001)};background:{COLOR[p]};color:{TEXT_ON[p]}" '
        f'title="{LABELS[p]}: {_ms(mean_phase[p])} ({share[p]:.0f}%)">{f"{share[p]:.0f}%" if share[p] >= 6 else ""}</div>'
        for p in PHASES if share[p] > 0)
    split = (f'<div class="card"><h3>Where a batch spends its time</h3>'
             f'<p class="sub">Mean of the last {len(last)} batches, {_ms(batch_ms)} in total. '
             f'On a GPU every part ends with a synchronize, so each time includes the GPU work it queued.</p>'
             f'<div class="seg">{seg}</div>{_legend()}'
             f'<details><summary>Table</summary>'
             + _table(["Part", "Mean time", "Share"], [[LABELS[p], _ms(mean_phase[p]), f"{share[p]:.1f}%"] for p in PHASES])
             + "</details></div>")

    bins = _bins(batches)
    over_time = (f'<div class="card"><h3>Time per batch over training</h3>'
                 f'<p class="sub">Each column averages {max(len(batches) // len(bins), 1)} consecutive batch(es); hover for values.</p>'
                 f'{_legend()}{_stacked_columns(bins)}</div>')

    x = [b["last"] for b in bins]
    near_limit = mem and total_memory_mb and max(mem) > 0.5 * total_memory_mb
    small = ('<div class="grid2" style="margin-top:12px">'
             f'<div class="card"><h3>ODE solver steps per rollout</h3><p class="sub">Adaptive Tsit5 steps; more steps, slower rollout and backward.</p>'
             f'{_chart(x, [("Solver steps", [b["n_steps"] for b in bins], "var(--s1)")], unit="steps")}</div>'
             f'<div class="card"><h3>Peak GPU memory per batch</h3><p class="sub">Largest allocation during the batch.</p>'
             f'{_chart(x, [("Peak memory", [b["mem_peak_mb"] for b in bins], "var(--s7)")], unit="MB", reference=(total_memory_mb, "GPU total") if near_limit else None)}</div>'
             "</div>")

    tasks_html = ""
    if tasks:
        epochs = sorted({t["epoch"] for t in tasks if t["epoch"] is not None})[-10:]
        names = [n for n in TASK_LABELS if any(t["name"] == n for t in tasks)]
        rows = [[f"{e + 1}"] + [_ms(next((t["ms"] for t in tasks if t["epoch"] == e and t["name"] == n), float("nan"))) for n in names]
                for e in epochs]
        tasks_html = (f'<div class="card"><h3>Once per checkpoint</h3><p class="sub">Run every checkpoint_every epochs, outside the batches; last 10 shown.</p>'
                      + _table(["Epoch"] + [TASK_LABELS[n] for n in names], rows) + "</div>")

    kernels_html = ""
    if kernels:
        regions = kernels["region_kernel_ms"]
        unattributed = max(kernels["kernel_ms"] - sum(regions.get(p, 0.0) for p in PHASES), 0.0)
        rows = [[LABELS[p], _ms(kernels["phase_wall_ms"][p]), _ms(regions.get(p, 0.0)),
                 f"{100 * regions.get(p, 0.0) / kernels['phase_wall_ms'][p]:.0f}%" if kernels["phase_wall_ms"][p] > 0 else "–"]
                for p in PHASES]
        rows.append(["Autograd threads (mostly backward)", "–", _ms(unattributed), "–"])
        ops = [[f'<span class="mono">{html.escape(o["name"][:70])}</span>', f'{o["calls"]:,}', _ms(o["kernel_ms"]), _ms(o["cpu_ms"])]
               for o in kernels["top_ops"]]
        kernels_html = (f'<div class="card"><h3>GPU kernels</h3>'
                        f'<p class="sub">torch.profiler over {kernels["batches"]} batch(es): {_ms(kernels["kernel_ms"])} of kernel time per '
                        f'{_ms(kernels["wall_ms"])} batch. Low busy shares mean the GPU waits on Python and kernel launches. '
                        f'Backward runs on autograd threads, so its kernels are listed separately.</p>'
                        + _table(["Part", "Wall time", "Kernel time", "GPU busy"], rows)
                        + '<details><summary>Most expensive operations</summary>'
                        + _table(["Operation", "Calls per batch", "Kernel time", "CPU time"], ops) + "</details></div>")

    training = _training_section(batches, bins, checkpoints or [], tasks, progress, batch_ms, recent) if include_training else ""
    return (f'<style>{CSS}</style><div class="nirfs-prof"><h2>{title}</h2><p class="sub">{sub}</p>{training}'
            f'<p class="section">Performance</p>{tiles_html}{split}{over_time}{small}{tasks_html}{kernels_html}</div>')


# CROSS-VALIDATION OVERVIEW

def _read_records(run_dir, name):
    path = Path(run_dir) / "profile" / name
    return [json.loads(l) for l in path.read_text().splitlines() if l] if path.exists() else []


# COMPUTE ACROSS RUNS

def _run_device(run_dir):
    """Training device of a profiled run, read from the subtitle of its profile.html ("unknown" without one)."""
    path = Path(run_dir) / "profile" / "profile.html"
    if path.exists():
        found = re.search(r'<p class="sub">([^<·]+?) · [\d,]+ batches', path.read_text())
        if found:
            return html.unescape(found.group(1).strip())
    return "unknown"


# settings that set the cost of a batch or of a run, added to the compute tables so runs can be filtered by them
COST_SETTINGS = ["epochs", "batch_size", "n_points", "seg_len", "seg_len_max", "ode_every", "steady_loss", "t_steady",
                 "latent_dim", "inr_width", "inr_depth", "V_width", "V_depth", "learn_gamma"]


def _cost_settings(run_dir):
    """The COST_SETTINGS of a run from its config.json, under the current names; missing keys are left out."""
    from src.nirfs.config import load_config
    if not (Path(run_dir) / "config.json").exists():
        return {}
    config = load_config(run_dir)
    return {k: config[k] for k in COST_SETTINGS if k in config}


def compute_summary(runs_dir, runs=None):
    """Compute used by each profiled run, and its average per device, from the records in each run's profile/ folder.

    Inputs:
        runs_dir (Path): directory with one folder per run
        runs (list): run names; None takes every run with profile records, cross-validation folds included
    Outputs:
        table (pandas.DataFrame): one row per run: device, the settings that set the cost (COST_SETTINGS, from
            config.json; empty where an older run did not record them), batches, epochs trained, training hours
            (batches and checkpoint tasks), minutes per epoch, mean and median ms per batch, mean ms per batch of each
            part of the batch, share of time in checkpoint tasks, solver steps per batch, peak GPU memory
        by_device (pandas.DataFrame): number of runs and the mean of the numeric columns, per device
    """
    import pandas as pd

    runs_dir = Path(runs_dir)
    if runs is None:
        runs = sorted(p.name for p in runs_dir.iterdir() if (p / "profile" / "batches.jsonl").exists())
    rows = {}
    for name in runs:
        batches, tasks = _read_records(runs_dir / name, "batches.jsonl"), _read_records(runs_dir / name, "tasks.jsonl")
        if not batches:
            print(f"Skipping {name}: no profile records")
            continue
        wall_ms = np.array([b["wall_ms"] for b in batches])
        task_ms = sum(t["ms"] for t in tasks)
        epochs = len({b["epoch"] for b in batches})
        hours = (wall_ms.sum() + task_ms) / 3.6e6
        row = {"device": _run_device(runs_dir / name), **_cost_settings(runs_dir / name),
               "batches": len(batches), "epochs trained": epochs, "training hours": hours,
               "minutes per epoch": 60 * hours / max(epochs, 1),
               "ms per batch": wall_ms.mean(), "median ms per batch": np.median(wall_ms)}
        for phase in PHASES:
            row[f"ms: {LABELS[phase]}"] = np.mean([b["phases"].get(phase, 0.0) for b in batches])
        row["checkpoint tasks, % of time"] = 100 * task_ms / max(wall_ms.sum() + task_ms, 1e-9)
        steps = [b["n_steps"] for b in batches if "n_steps" in b]
        row["solver steps per batch"] = np.mean(steps) if steps else np.nan
        memory = [b["mem_peak_mb"] for b in batches if "mem_peak_mb" in b]
        row["peak GPU memory, MB"] = max(memory) if memory else np.nan
        rows[name] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    if not len(table):
        return table, table
    return table, per_device(table)


def per_device(table):
    """Number of runs and the mean cost per device of a compute_summary table (also of a filtered one); the settings
    columns are left out, since their mean says nothing."""
    by_device = table.drop(columns=[c for c in COST_SETTINGS if c in table.columns]).groupby("device")
    means = by_device.mean(numeric_only=True)
    means.insert(0, "runs", by_device.size())
    return means


def show_filterable(table, rows_per_page=25, precision=3):
    """Display a table that can be sorted and filtered: on Colab as an interactive data table (filter box and sortable
    columns), elsewhere as a styled pandas table. Filter in code with table.query(...) either way.

    Inputs:
        table (pandas.DataFrame): e.g. from compute_summary, one row per run
        rows_per_page (int): rows per page of the Colab table
        precision (int): decimals of the floats shown
    """
    import sys
    from IPython.display import display

    shown = table.reset_index(names="run").round(precision)
    if "google.colab" in sys.modules:
        from google.colab import data_table
        display(data_table.DataTable(shown, include_index=False, num_rows_per_page=rows_per_page))
    else:
        display(shown.style.format(precision=precision).hide(axis="index"))


def plot_compute(table):
    """Plot each run's mean time per batch split into the parts of the batch, and its total training hours.

    Inputs:
        table (pandas.DataFrame): from compute_summary
    Outputs:
        fig (matplotlib.figure.Figure)
    """
    from matplotlib import pyplot as plt

    names = [f"{run} ({device})" for run, device in zip(table.index, table["device"])]
    y = np.arange(len(table))
    fig, (ax_batch, ax_hours) = plt.subplots(1, 2, figsize=(18, 0.45 * len(table) + 2.2),
                                            gridspec_kw={"width_ratios": [3, 1]}, sharey=True)
    left = np.zeros(len(table))
    for i, phase in enumerate(PHASES):
        ms = table[f"ms: {LABELS[phase]}"].to_numpy(dtype=float)
        ax_batch.barh(y, ms, left=left, color=plt.cm.tab10(i), label=LABELS[phase])
        left += ms
    ax_batch.set_yticks(y, names)
    ax_batch.invert_yaxis()
    ax_batch.set_xlabel("ms per batch")
    ax_batch.set_title("Mean time per batch by part (lower is cheaper; compare runs on the same device)")
    ax_batch.legend(fontsize=8, ncol=4, loc="lower right")
    ax_hours.barh(y, table["training hours"].to_numpy(dtype=float), color="grey")
    ax_hours.set_xlabel("hours")
    ax_hours.set_title("Training time, checkpoint tasks included (lower is cheaper)")
    for ax in (ax_batch, ax_hours):
        ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def render_cv_overview(fold_dirs, title="Cross-validation folds"):
    """HTML fragment with the progress and latest metrics of every fold of a leave-one-simulation-out run.

    Input:
        fold_dirs (list): Fold run directories, each with config.json and, if profiled, a profile/ folder
        title (str): Title of the overview
    """
    fold_dirs = [Path(d) for d in fold_dirs]
    folds = []
    for d in fold_dirs:
        config = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        batches, tasks, checkpoints = (_read_records(d, n) for n in ("batches.jsonl", "tasks.jsonl", "checkpoints.jsonl"))
        folds.append({"name": d.name, "held_out": config.get("held_out", d.name), "epochs": config.get("epochs"),
                      "checkpoints": checkpoints, "profiled": bool(batches),
                      "seconds": (sum(b["wall_ms"] for b in batches) + sum(t["ms"] for t in tasks)) / 1e3})
    if not folds:
        return f'<style>{CSS}</style><div class="nirfs-prof"><h2>{html.escape(title)}</h2><p class="sub">No folds found.</p></div>'

    def status(f):
        if not f["profiled"]:
            return "not trained with the profiler"
        done = f["checkpoints"][-1]["epoch"] if f["checkpoints"] else 0
        return f"{done} of {f['epochs']} epochs" if f["epochs"] else f"{done} epochs"

    last = lambda f, key, i=None: (f["checkpoints"][-1].get(key) if i is None else (f["checkpoints"][-1].get(key) or [None] * 3)[i]) if f["checkpoints"] else None
    rows = [[html.escape(f["held_out"]), status(f), f"{f['seconds'] / 60:.0f} min" if f["profiled"] else "–",
             _num(last(f, "rollout_error")), _num(last(f, "growth_rate")),
             f"{100 * last(f, 'negative_curvature'):.0f}%" if last(f, "negative_curvature") is not None else "–",
             _num(last(f, "q_norm", 2))] for f in folds]
    trained = [f for f in folds if f["checkpoints"]]
    total_min = sum(f["seconds"] for f in folds) / 60

    colours = [f"var(--s{i % 8 + 1})" for i in range(len(trained))]
    epochs = sorted({c["epoch"] for f in trained for c in f["checkpoints"]})
    by_epoch = lambda f, key: [next((c.get(key) for c in f["checkpoints"] if c["epoch"] == e), None) for e in epochs]
    charts = ""
    if trained:
        charts = ('<div class="grid2" style="margin-top:12px">'
                  f'<div class="card"><h3>Relative rollout error per fold</h3><p class="sub">Full rollout from z0 against the buffer of the five training simulations.</p>'
                  f'{_chart(epochs, [(f["held_out"], by_epoch(f, "rollout_error"), c) for f, c in zip(trained, colours)], x_name="epoch", log=True)}</div>'
                  f'<div class="card"><h3>Largest local growth rate per fold</h3><p class="sub">Largest real part of the eigenvalues of the Jacobian, 1/frame. Above 0 the learned dynamics are unstable.</p>'
                  f'{_chart(epochs, [(f["held_out"], by_epoch(f, "growth_rate"), c) for f, c in zip(trained, colours)], x_name="epoch", reference=(0.0, "stable below"))}</div>'
                  "</div>")
    return (f'<style>{CSS}</style><div class="nirfs-prof"><h2>{html.escape(title)}</h2>'
            f'<p class="sub">{len(folds)} folds, {len(trained)} with checkpoints, {total_min:.0f} min of training recorded. '
            f'Each fold trains on all simulations but the one it holds out; its full profile is in its own profile/profile.html. '
            f'Generalization is scored in evaluate.ipynb.</p>'
            f'<div class="card"><h3>Folds</h3>'
            + _table(["Held out", "Progress", "Training time", "Rollout error", "Growth rate", "Negative curvature", "|q| at t_steady"], rows)
            + f"</div>{charts}</div>")


def show_html(fragment, handle=None):
    """Show an HTML fragment in the notebook, or update an earlier output; returns the display handle."""
    try:
        from IPython.display import HTML, display
    except ImportError:
        return None
    if handle is None:
        return display(HTML(fragment), display_id=True)
    handle.update(HTML(fragment))
    return handle


def save_html(fragment, path, title="NIRFS report"):
    """Write an HTML fragment of this module as a standalone page, creating its folder if missing. The page has no
    scripts, so it opens offline from Drive or in any browser.

    Inputs:
        fragment (str): from render_report, render_cv_overview, render_compute or a profiler's render()
        path (str or Path): the .html file
        title (str): browser-tab title
    Outputs:
        Path: the file written
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>\n" + fragment)
    return path


def render_compute(table, fig=None, title="Compute across runs", note=""):
    """HTML fragment with the compute of profiled runs: the plot_compute figure, embedded as PNG, the table of runs
    and the average per device.

    Inputs:
        table (pandas.DataFrame): from compute_summary, filtered or not
        fig (matplotlib.figure.Figure): from plot_compute; None leaves the figure out
        title (str): heading of the report
        note (str): subtitle, e.g. the filter applied
    Outputs:
        str: the HTML fragment
    """
    import base64
    import io

    # FIGURE
    figure = ""
    if fig is not None:
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
        figure = (f'<div class="card"><img alt="Time per batch and training hours per run" style="width:100%" '
                  f'src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"></div>')

    # TABLES
    # numbers in the short form of the other reports; text and booleans as they are
    cell = lambda v: html.escape(str(v)) if isinstance(v, (str, bool, np.bool_)) or v is None else _num(float(v))
    runs = _table(["Run"] + [html.escape(str(c)) for c in table.columns],
                  [[html.escape(str(name))] + [cell(v) for v in row] for name, row in zip(table.index, table.to_numpy())],
                  numeric_from=2)
    by_device = per_device(table) if len(table) else table
    devices = _table(["Device"] + [html.escape(str(c)) for c in by_device.columns],
                     [[html.escape(str(name))] + [cell(v) for v in row] for name, row in zip(by_device.index, by_device.to_numpy())])

    sub = f"{len(table)} runs · {note + ' · ' if note else ''}updated {datetime.now():%Y-%m-%d %H:%M}"
    return (f'<style>{CSS}</style><div class="nirfs-prof"><h2>{html.escape(title)}</h2><p class="sub">{html.escape(sub)}</p>'
            f'{figure}<div class="card"><h3>Runs</h3><p class="sub">Only runs on the same device compare.</p>{runs}</div>'
            f'<div class="card"><h3>Average per device</h3>{devices}</div></div>')


# GENERATION PROFILER
# the paper's droplet-collision row of Table 1

PAPER_DROPLETS = {"frames": 500, "grid": 256, "integrate_s": 0.12, "sdf_s": 500.12, "mesh_s": 625.12, "bake_s": 28.8e3}


class GenerationProfiler:
    def __init__(self, dhnode, inr, z_buffer, config, train_ids, raw_dir, out_dir, device,
                 run_name="", grid_res=None, stride=10, run_dir=None, checkpoint="checkpoint_latest.pt"):
        """Time the generation of simulations and write an HTML report to out_dir/generation.html (for another
        checkpoint than checkpoint_latest.pt e.g. generation_checkpoint_best.html, see checkpoint_suffix). Reconstructions
        (from a training buffer z0) are compared with their own bake; new simulations with the mean bake, plus volume
        and centre-of-mass drift since they have no ground truth.

        Input:
            dhnode, inr: The trained networks
            z_buffer (tc.Tensor): Latent buffer z̃, (n_sims, n_frames, 2d)
            config (dict): Run settings, for eval_grid_res
            train_ids (list): Simulation ids in buffer order
            raw_dir (Path): Directory with one folder per simulation holding setup.json
            out_dir (Path): Directory for the report
            device: Device of the networks
            run_name (str): Name shown in the report
            grid_res (int): SDF grid resolution, config["eval_grid_res"] by default
            stride (int): Decode every stride-th frame; per-frame times are extrapolated to all frames
            run_dir (Path): Run directory, for the training time used in the break-even count
            checkpoint (str): Checkpoint file the networks were loaded from, shown in the report and in its file name
        """
        from src.nirfs.architectures.inr import unit_grid
        from src.nirfs.storage import checkpoint_suffix
        self.checkpoint = checkpoint
        self.report_name = f"generation{checkpoint_suffix(checkpoint)}.html"
        if checkpoint_suffix(checkpoint):
            run_name = f"{run_name} ({checkpoint})"
        self.dhnode, self.inr, self.z_buffer = dhnode, inr, z_buffer
        self.train_ids, self.raw_dir = list(train_ids), Path(raw_dir)
        self.out_dir = Path(out_dir)
        self.device = tc.device(device)
        self.cuda = self.device.type == "cuda"
        self.device_name = tc.cuda.get_device_name(0) if self.cuda else "CPU"
        self.run_name, self.run_dir = run_name, run_dir
        self.grid_res = grid_res or config.get("eval_grid_res", 125)
        self.stride = stride
        self.n_frames, self.d = z_buffer.shape[1], z_buffer.shape[-1] // 2
        self.grid = unit_grid(self.grid_res, self.device)
        self.reconstructions, self.novel = [], []
        self._handle = None

    def _now(self):
        if self.cuda:
            tc.cuda.synchronize()
        return time.perf_counter()

    def _decode_timed(self, q):
        """Decode one frame to a mesh; returns (mesh, SDF grid ms, marching cubes ms)."""
        from src.nirfs.architectures.inr import decode_grid, extract_mesh
        t0 = self._now()
        sdf = decode_grid(self.inr, q, self.grid)
        t1 = self._now()
        mesh = extract_mesh(sdf)
        t2 = time.perf_counter()
        return mesh, 1e3 * (t1 - t0), 1e3 * (t2 - t1)

    def _rollout_timed(self, z0, n_frames):
        """Roll out from z0 (1, 2d); returns the trajectory (n_frames, 2d) and the integration time in seconds."""
        t = tc.arange(n_frames, dtype=tc.float32, device=self.device)[None]
        t0 = self._now()
        z = self.dhnode.rollout(z0, t)
        return z[0], self._now() - t0

    def _bake_seconds(self, sim_id):
        path = self.raw_dir / sim_id / "setup.json"
        if not path.exists():
            return None
        return json.loads(path.read_text()).get("manual", {}).get("bake_seconds")

    def reconstruct(self, sim_ids=None):
        """Reconstruct training simulations from their buffer z0, timing the integration and the decoding of every
        stride-th frame."""
        for sim_id in sim_ids or self.train_ids:
            s = self.train_ids.index(sim_id)
            z, integrate_s = self._rollout_timed(self.z_buffer[s, :1], self.n_frames)
            frames = list(range(0, self.n_frames, self.stride))
            rec = {"sim_id": sim_id, "bake_s": self._bake_seconds(sim_id), "integrate_s": integrate_s, "frames": frames,
                   "sdf_ms": [], "mesh_ms": [], "empty": 0}
            for f in frames:
                mesh, sdf_ms, mesh_ms = self._decode_timed(z[f, :self.d])
                rec["sdf_ms"].append(sdf_ms), rec["mesh_ms"].append(mesh_ms)
                rec["empty"] += mesh is None
            self.reconstructions.append(rec)
            self.show()
        return self

    def generate(self, z0, n_frames, names=None):
        """Generate simulations from new initial states z0 (n, 2d), timing each stage and tracking the decoded volume
        and centre of mass, which should stay constant for an incompressible fluid with zero net momentum."""
        from src.nirfs.preprocessing.meshes import MeshLoader
        for i in range(len(z0)):
            z, integrate_s = self._rollout_timed(z0[i:i + 1], n_frames)
            frames = list(range(0, n_frames, self.stride))
            rec = {"name": names[i] if names else f"new {i}", "integrate_s": integrate_s, "n_frames": n_frames, "frames": frames,
                   "sdf_ms": [], "mesh_ms": [], "volume": [], "center": [], "empty": 0}
            for f in frames:
                mesh, sdf_ms, mesh_ms = self._decode_timed(z[f, :self.d])
                rec["sdf_ms"].append(sdf_ms), rec["mesh_ms"].append(mesh_ms)
                if mesh is None:
                    rec["empty"] += 1
                    rec["volume"].append(None), rec["center"].append(None)
                else:
                    center, volume = MeshLoader.volume_centroid(*mesh, return_volume=True)
                    rec["volume"].append(float(volume)), rec["center"].append([float(c) for c in center])
            self.novel.append(rec)
            self.show()
        return self

    def _training_seconds(self):
        """Training time in seconds from the profile records, None if trained without the profiler."""
        if self.run_dir is None:
            return None
        batches, tasks = _read_records(self.run_dir, "batches.jsonl"), _read_records(self.run_dir, "tasks.jsonl")
        return (sum(b["wall_ms"] for b in batches) + sum(t["ms"] for t in tasks)) / 1e3 if batches else None

    @staticmethod
    def _stage_seconds(rec, n_frames):
        """Seconds for a whole simulation at the three levels of Table 1 (+, ++, +++), from the mean time per frame."""
        sdf_s, mesh_s = n_frames * np.mean(rec["sdf_ms"]) / 1e3, n_frames * np.mean(rec["mesh_ms"]) / 1e3
        return rec["integrate_s"], rec["integrate_s"] + sdf_s, rec["integrate_s"] + sdf_s + mesh_s

    def write(self):
        """Write the report to out_dir/generation.html (generation_<checkpoint>.html for another checkpoint than the
        latest) and return its path"""
        return save_html(self.render(), self.out_dir / self.report_name, "Generation profile")

    def show(self):
        self._handle = show_html(self.render(), self._handle)

    def render(self):
        title = f"Generation profile{' · ' + html.escape(self.run_name) if self.run_name else ''}"
        sub = (f"{html.escape(self.device_name)} · SDF grid {self.grid_res}³ · every {self.stride}th frame decoded, "
               f"times per frame averaged over those frames and extrapolated to the whole simulation · updated {datetime.now():%H:%M:%S}")
        if not self.reconstructions and not self.novel:
            return f'<style>{CSS}</style><div class="nirfs-prof"><h2>{title}</h2><p class="sub">Nothing profiled yet.</p></div>'
        return (f'<style>{CSS}</style><div class="nirfs-prof"><h2>{title}</h2><p class="sub">{sub}</p>'
                f'{self._speed_section()}{self._novel_section()}</div>')

    def _speed_section(self):
        recs = [r for r in self.reconstructions if r["sdf_ms"]]
        news = [r for r in self.novel if r["sdf_ms"]]
        if not recs and not news:
            return ""
        bakes = [r["bake_s"] for r in recs if r["bake_s"]] or [b for b in (self._bake_seconds(s) for s in self.train_ids) if b]
        bake_mean = float(np.mean(bakes)) if bakes else None
        rows, speedups = [], []
        for r in recs:
            stages = self._stage_seconds(r, self.n_frames)
            bake = r["bake_s"]
            sp = [bake / s if bake and s > 0 else None for s in stages]
            speedups.append(sp)
            rows.append([html.escape(r["sim_id"]), f"{bake:,.0f} s" if bake else "–"] + [f"{s:,.2f} s" for s in stages]
                        + [f"{v:,.0f}×" if v else "–" for v in sp])
        for r in news:
            stages = self._stage_seconds(r, r["n_frames"])
            sp = [bake_mean * r["n_frames"] / self.n_frames / s if bake_mean and s > 0 else None for s in stages]
            rows.append([html.escape(r["name"]) + f" ({r['n_frames']} frames)", "no bake"] + [f"{s:,.2f} s" for s in stages]
                        + [f"{v:,.0f}×" if v else "–" for v in sp])
        p = PAPER_DROPLETS
        rows.append([f"Paper, droplets ({p['frames']} frames, {p['grid']}³)", f"{p['bake_s']:,.0f} s",
                     f"{p['integrate_s']:.2f} s", f"{p['sdf_s']:,.2f} s", f"{p['mesh_s']:,.2f} s",
                     f"{p['bake_s'] / p['integrate_s']:,.0f}×", f"{p['bake_s'] / p['sdf_s']:,.0f}×", f"{p['bake_s'] / p['mesh_s']:,.0f}×"])

        med = lambda k: float(np.median([s[k] for s in speedups if s[k]])) if any(s[k] for s in speedups) else None
        ref = recs or news
        sdf_ms, mesh_ms = float(np.mean([v for r in ref for v in r["sdf_ms"]])), float(np.mean([v for r in ref for v in r["mesh_ms"]]))
        integrate_ms = float(np.mean([r["integrate_s"] / (r.get("n_frames") or self.n_frames) for r in ref])) * 1e3
        full_s = float(np.median([self._stage_seconds(r, self.n_frames)[2] for r in ref]))
        tiles = [("Speedup, latent only", f"{med(0):,.0f}×" if med(0) else "–", "integration (+)"),
                 ("Speedup, with SDF grid", f"{med(1):,.0f}×" if med(1) else "–", "integration and SDF (++)"),
                 ("Speedup, with meshes", f"{med(2):,.0f}×" if med(2) else "–", "full pipeline (+++)"),
                 ("NIRFS per simulation", f"{full_s:,.1f} s", f"{self.n_frames} frames, meshes included"),
                 ("Blender bake", f"{bake_mean:,.0f} s" if bake_mean else "–", f"mean of {len(bakes)} bakes" if bakes else "")]
        tiles_html = '<div class="tiles">' + "".join(
            f'<div class="tile"><div class="label">{l}</div><div class="value">{v}</div><div class="note">{n}</div></div>'
            for l, v, n in tiles) + "</div>"

        total = integrate_ms + sdf_ms + mesh_ms
        parts = [("Latent integration", integrate_ms, "var(--s3)"), ("SDF on the grid", sdf_ms, "var(--s1)"), ("Marching cubes", mesh_ms, "var(--s2)")]
        seg = "".join(f'<div style="flex:{max(v, 1e-6)};background:{c}" title="{l}: {_ms(v)} ({100 * v / total:.0f}%)">'
                      f'{f"{100 * v / total:.0f}%" if v / total >= 0.06 else ""}</div>' for l, v, c in parts)
        legend = '<div class="legend">' + "".join(f'<span><span class="key" style="background:{c}"></span>{l}: {_ms(v)}</span>'
                                                  for l, v, c in parts) + "</div>"

        breakeven = ""
        train_s = self._training_seconds()
        if bake_mean and train_s is not None:
            upfront = train_s + sum(bakes)
            saving = bake_mean - full_s
            n = upfront / saving if saving > 0 else None
            breakeven = (f'<div class="card"><h3>When NIRFS pays off</h3><p class="sub">Up-front cost: {len(bakes)} training bakes '
                         f'({sum(bakes) / 60:,.0f} min) and training ({train_s / 60:,.0f} min, from the run\'s profile). '
                         f'Each new simulation then saves {saving:,.0f} s against a bake. '
                         + (f'NIRFS breaks even after about <b>{np.ceil(n):,.0f}</b> new simulations.' if n else
                            'NIRFS is not faster than a bake at this grid resolution, so it never breaks even.')
                         + ' This ignores the training simulations\' own reconstructions and assumes new simulations of the same length.</p></div>')

        return (f'<p class="section">Speed against the Blender bakes</p>{tiles_html}'
                f'<div class="card"><h3>Where the time per frame goes</h3><p class="sub">Mean per generated frame. '
                f'The paper reports the same three levels: integration (+), plus the SDF grid (++), plus marching cubes (+++).</p>'
                f'<div class="seg">{seg}</div>{legend}</div>'
                f'<div class="card"><h3>Time per simulation</h3><p class="sub">Blender bake times are from each setup.json; their hardware is not recorded, '
                f'so speedups compare different machines. New simulations have no bake and are compared with the mean bake, scaled to their length. '
                f'The paper row is Table 1 for binary droplet collisions, on a finer grid and with FLIP Fluids.</p>'
                + _table(["Simulation", "Blender bake", "NIRFS +", "NIRFS ++", "NIRFS +++", "Speedup +", "Speedup ++", "Speedup +++"], rows)
                + f"</div>{breakeven}")

    def _novel_section(self):
        if not self.novel:
            return ""
        colours = [f"var(--s{i % 8 + 1})" for i in range(len(self.novel))]
        n_frames = max(r["n_frames"] for r in self.novel)
        frames = list(range(0, n_frames, self.stride))
        def drift(r, kind):
            ref = next((v for v in (r["volume"] if kind == "volume" else r["center"]) if v is not None), None)
            out = []
            for v, c in zip(r["volume"], r["center"]):
                if ref is None or v is None:
                    out.append(None)
                elif kind == "volume":
                    out.append(100 * (v - ref) / ref)
                else:
                    out.append(100 * float(np.linalg.norm(np.asarray(c) - np.asarray(ref))) / 2)
            return out + [None] * (len(frames) - len(out))
        empty = "No surface was decoded at any frame, so there is nothing to measure."
        rows = [[html.escape(r["name"]), f"{r['empty']} of {len(r['frames'])}",
                 f"{max((abs(v) for v in drift(r, 'volume') if v is not None), default=float('nan')):.1f}%",
                 f"{max((v for v in drift(r, 'center') if v is not None), default=float('nan')):.2f}%"] for r in self.novel]
        return (f'<p class="section">New simulations</p>'
                f'<p class="sub">Rolled out from new initial states for {n_frames} frames, past the {self.n_frames} training frames. '
                f'They have no ground truth, so only physical consistency is checked: an incompressible fluid keeps its volume, and with '
                f'per-frame centering in training the centre of mass should stay at the origin.</p>'
                '<div class="grid2">'
                f'<div class="card"><h3>Volume drift</h3><p class="sub">Change of the decoded volume from the first decoded frame, in %.</p>'
                f'{_chart(frames, [(r["name"], drift(r, "volume"), c) for r, c in zip(self.novel, colours)], x_name="frame", unit="%", reference=(0.0, "constant"), empty=empty)}</div>'
                f'<div class="card"><h3>Centre-of-mass drift</h3><p class="sub">Displacement from the first decoded frame, % of the domain width.</p>'
                f'{_chart(frames, [(r["name"], drift(r, "center"), c) for r, c in zip(self.novel, colours)], x_name="frame", unit="%", empty=empty)}</div>'
                "</div>"
                '<div class="card"><h3>Per simulation</h3>'
                + _table(["Simulation", "Empty frames", "Largest volume drift", "Largest centre drift"], rows) + "</div>")
