"""Mathematical consistency checks of a trained run (notebook section 2): derivatives of V, integrator convergence,
energy balance of the damped Hamiltonian system, and whether the buffer moves as its momentum says."""
import copy
import warnings

import numpy as np
import pandas as pd
import torch as tc
import torchode as to


def _double(dhnode):
    """Return a float64 copy of the DHNODE with frozen parameters, so the checks are not limited by single precision."""
    model = copy.deepcopy(dhnode).double()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def derivative_checks(dhnode, q, h=1e-5):
    """Compare the autograd gradient ∂V/∂q and Hessian of V with central finite differences, in float64.
    Also returns the asymmetry of the autograd Hessian before it is symmetrized.

    Inputs:
        dhnode: the trained DHNODE
        q (torch.Tensor): latent geometries to check at, (n, d)
        h (float): finite-difference step
    Outputs:
        dict of numpy arrays with one relative error per geometry: gradient, hessian, asymmetry
    """
    model = _double(dhnode)
    q = q.detach().double()
    n, d = q.shape
    shift = h * tc.eye(d, dtype=tc.float64, device=q.device)

    def grad(x):
        with tc.enable_grad():
            x = x.detach().requires_grad_()
            return tc.autograd.grad(model(x).sum(), x)[0]

    with tc.no_grad():
        # central finite differences of V, (n, d)
        g_fd = (model(q[:, None] + shift) - model(q[:, None] - shift)).squeeze(-1) / (2 * h)
    g = grad(q)
    H = model.potential_hessian(q)
    H_fd = (grad((q[:, None] + shift).reshape(-1, d)) - grad((q[:, None] - shift).reshape(-1, d))).reshape(n, d, d) / (2 * h)
    size = lambda A: A.flatten(1).norm(dim=-1).clamp_min(1e-30)
    return {"gradient": ((g - g_fd).norm(dim=-1) / g.norm(dim=-1).clamp_min(1e-30)).cpu().numpy(),
            "hessian": (size(H - H_fd) / size(H)).cpu().numpy(),
            "asymmetry": (size(H - H.transpose(1, 2)) / size(H)).cpu().numpy()}


def integrator_checks(dhnode, z0, n_frames, rtols=(1e-3, 1e-4, 1e-5, 1e-6, 1e-7), reference_rtol=1e-10, atol_ratio=1e-3):
    """Check that the Tsit5 rollouts from z0 converge as the tolerance is tightened, in float64 against a reference.
    The training integration (float32, rtol 1e-3, atol 1e-6) is scored against the same reference.

    Inputs:
        dhnode: the trained DHNODE
        z0 (torch.Tensor): initial states, (n, 2d)
        n_frames (int): frames to roll out
        rtols (tuple): relative tolerances of the sweep, with atol = atol_ratio * rtol as in training
        reference_rtol (float): relative tolerance of the reference
    Outputs:
        sweep (pandas.DataFrame): MSE against the reference and solver steps per frame, per tolerance
        training (dict): the same for the training integration
        z_training (torch.Tensor): the training integration, (n, n_frames, 2d)
    """
    model = _double(dhnode)
    t = tc.arange(n_frames, dtype=tc.float64, device=z0.device).expand(len(z0), -1)
    reference = model.rollout(z0.double(), t, atol=reference_rtol * atol_ratio, rtol=reference_rtol)
    rows = []
    for rtol in rtols:
        z = model.rollout(z0.double(), t, atol=rtol * atol_ratio, rtol=rtol)
        rows.append({"rtol": rtol, "atol": rtol * atol_ratio, "mse": ((z - reference) ** 2).mean().item(),
                     **model.solver_steps(n_frames)})
    z_training = dhnode.rollout(z0.float(), t.float())
    training = {"rtol": 1e-3, "atol": 1e-6, "mse": ((z_training.double() - reference) ** 2).mean().item(),
                **dhnode.solver_steps(n_frames)}
    return pd.DataFrame(rows), training, z_training


def energy_balance(dhnode, z0, n_frames, rtol=1e-3, atol=1e-6, double=False):
    """Residual of the energy balance H(t) - H(0) + W(t) = 0 along the rollouts from z0, with H = Σ p²/2m + V(q).
    The dissipated energy W(t) = ∫ Σ γ p²/m² dt is integrated together with the state by the same solver.

    Inputs:
        dhnode: the trained DHNODE
        z0 (torch.Tensor): initial states, (n, 2d)
        n_frames (int): frames to integrate
        rtol, atol: tolerances, by default those of training
        double (bool): integrate in float64
    Outputs:
        residual (numpy.ndarray): |H(t) - H(0) + W(t)| / (largest kinetic energy + range of V), (n, n_frames)
    """
    model = _double(dhnode) if double else dhnode
    dtype = tc.float64 if double else tc.float32
    d = z0.shape[-1] // 2
    m, gamma = model.log_m.exp().detach(), model.log_gamma.exp().detach()

    def field(t, y):
        z = y[..., :-1]
        p = z[..., d:]
        return tc.cat([model.latent_damped_hamiltonian_ode(t, z), (gamma * p ** 2 / m ** 2).sum(-1, keepdim=True)], dim=-1)

    term = to.ODETerm(field)
    controller = to.PIDController(atol=atol, rtol=rtol, pcoeff=0.2, icoeff=0.5, dcoeff=0.0, term=term)
    solver = to.AutoDiffAdjoint(to.Tsit5(term), controller)
    y0 = tc.cat([z0.detach().to(dtype), tc.zeros(len(z0), 1, dtype=dtype, device=z0.device)], dim=-1)
    t = tc.arange(n_frames, dtype=dtype, device=z0.device).expand(len(z0), -1)
    y = solver.solve(to.InitialValueProblem(y0=y0, t_eval=t)).ys.detach()
    z, work = y[..., :-1], y[..., -1]
    kinetic, potential, total = model.energy(z)
    scale = kinetic.amax(-1) + potential.amax(-1) - potential.amin(-1)
    residual = (total - total[:, :1] + work).abs() / scale.clamp_min(1e-30)[:, None]
    return residual.double().cpu().numpy()


def buffer_consistency(dhnode, z_buffer, resolution):
    """Check whether the buffer moves as its momentum says, dq/dt = p/m (Eq. 2), using central differences.
    Only frames where q̃ moves by at least resolution (sigma) over two frames are scored: the decoder input is
    q' = q̃ + N(0, σ²), so it does not separate geometries closer than σ.

    Outputs:
        mismatch (numpy.ndarray): |dq/dt - p/m| / (|dq/dt| + |p/m|) per frame, NaN where unscored (0 agree, ~0.7 unrelated)
        speed_ratio (numpy.ndarray): |p/m| / |dq/dt|, NaN where unscored (1 consistent)
        resolved (numpy.ndarray): bool, the frames that are scored
    """
    d = z_buffer.shape[-1] // 2
    m = dhnode.log_m.exp().detach()
    with tc.no_grad():
        q, p = z_buffer[..., :d], z_buffer[..., d:]
        displacement = q[:, 2:] - q[:, :-2]
        dq_dt, velocity = displacement / 2, p[:, 1:-1] / m
        resolved = (displacement.norm(dim=-1) >= resolution).cpu().numpy()
        mismatch = ((dq_dt - velocity).norm(dim=-1) / (dq_dt.norm(dim=-1) + velocity.norm(dim=-1) + 1e-12)).cpu().numpy()
        speed_ratio = (velocity.norm(dim=-1) / dq_dt.norm(dim=-1).clamp_min(1e-12)).cpu().numpy()
    return np.where(resolved, mismatch, np.nan), np.where(resolved, speed_ratio, np.nan), resolved


def consistency_checks(dhnode, z_buffer, config, n_states=64):
    """Run all checks of section 2, each reduced to one number and, where there is one, a threshold.

    Inputs:
        dhnode: the trained DHNODE
        z_buffer (torch.Tensor): latent buffer, (n_sims, n_frames, 2d)
        config (dict): settings of the run, for sigma
        n_states (int): buffer geometries at which the derivatives are checked
    Outputs:
        results (dict): "table" (check, value, threshold, passed) and the arrays for plot_consistency
    """
    n_sims, n_frames, two_d = z_buffer.shape
    d = two_d // 2
    states = z_buffer.reshape(-1, two_d)[tc.linspace(0, n_sims * n_frames - 1, n_states, device=z_buffer.device).round().long(), :d]
    derivatives = derivative_checks(dhnode, states)
    sweep, training, z_training = integrator_checks(dhnode, z_buffer[:, 0], n_frames)
    model_mse = ((z_training - z_buffer) ** 2).mean().item()
    energy = {"tight": energy_balance(dhnode, z_buffer[:, 0], n_frames, rtol=1e-9, atol=1e-12, double=True),
              "training": energy_balance(dhnode, z_buffer[:, 0], n_frames)}
    mismatch, speed_ratio, resolved = buffer_consistency(dhnode, z_buffer, config.get("sigma", 0.01))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mismatch_median, speed_median = np.nanmedian(mismatch), np.nanmedian(speed_ratio)
    rows = [
        ("∂V/∂q: autograd against finite differences, largest relative error", derivatives["gradient"].max(), 1e-5),
        ("Hessian of V: autograd against finite differences, largest relative error", derivatives["hessian"].max(), 1e-4),
        ("Hessian of V: largest relative asymmetry", derivatives["asymmetry"].max(), 1e-10),
        ("Integrator: error falls at every tighter tolerance", bool(np.all(np.diff(sweep["mse"]) < 0)), True),
        ("Integrator at the training tolerance: integration MSE / model MSE", training["mse"] / max(model_mse, 1e-30), 1e-2),
        ("Energy balance at a tight tolerance: largest |ΔH + W| / energy scale", energy["tight"].max(), 1e-6),
        ("Energy balance at the training tolerance: largest |ΔH + W| / energy scale", energy["training"].max(), 1e-2),
        ("Buffer: share of frames whose geometry moves by at least σ", resolved.mean(), None),
        ("Buffer: median mismatch of dq/dt and p/m on those frames (0 agree, ~0.7 unrelated)", mismatch_median, None),
        ("Buffer: median |p/m| / |dq/dt| on those frames (1 consistent)", speed_median, None),
    ]
    show = lambda c, v: (bool(v) if isinstance(v, (bool, np.bool_)) else "– (no frame scored)" if np.isnan(v)
                         else f"{v:.0%}" if "share" in c else f"{v:.3g}")
    table = pd.DataFrame([{"check": c, "value": show(c, v), "threshold": "" if t is None else (t if isinstance(t, bool) else f"< {t:g}"),
                           "passed": (bool(v) == t if isinstance(t, bool) else ("" if t is None else bool(v < t)))}
                          for c, v, t in rows]).set_index("check")
    return {"table": table, "sweep": sweep, "training": training, "model_mse": model_mse, "energy": energy,
            "mismatch": mismatch, "resolved": resolved, "derivatives": derivatives}
