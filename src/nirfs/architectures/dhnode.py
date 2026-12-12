"""Latent damped Hamiltonian neural ODE (DHNODE) of NIRFS, with its losses, rollouts and stiffness diagnostics.

Stiffness and stability of the learned dynamics (Sec. 4.4): linearised at q, the dynamics have the Jacobian J(q) with
blocks top row (0, diag(1/m)) and bottom row (-H(q), -diag(γ/m)), where H(q) is the Hessian of V; J depends on q only,
since the dynamics are linear in p.
    - H(q) is the paper's stiffness measure: large eigenvalues mean a steep potential and fast oscillations.
    - The spectral radius of J (1/frames) sets the step size of an explicit solver like Tsit5, about 1/radius frames,
      so a radius well above 1 means many steps per frame.
    - The largest real part of J's eigenvalues is the local growth rate: above 0, small errors grow along the rollout.
      It comes from negative curvature of V (negative eigenvalues of H).
"""

import torch as tc
import torch.nn as nn
import torchode as to
import math
import numpy as np
from torch.func import hessian, vmap

class DHNODE(nn.Module):
    """Latent damped Hamiltonian dynamics, notation as in Eq. 2: z = (q, p), potential energy V(q), diagonal mass m and
    diagonal damping γ. NIRFS (Sec. 5): "Our latent Hamiltonian energy functions have two fully connected layers with
    128 neurons in each layer and tanh activation"; config V_width changes the width and V_depth the hidden layers."""

    def __init__(self, latent_dim=32, hidden_dim=128, gamma_init=1e-5, learn_gamma=True, depth=2):
        """m and γ are log-parametrized to stay positive; m starts at I and γ at gamma_init I. The paper (Sec. 4.4)
        prefers 1e-5 I to I (threefold faster training, less stiff). With learn_gamma=False, γ is a buffer under the
        same name so checkpoint keys match; gamma_init=0 stores log γ = -inf, so γ = 0 exactly and H = p²/2m + V(q) is
        conserved ("removing the damping term", Sec. 6).

        Inputs:
            latent_dim (int): dimensions of q, and of p
            hidden_dim (int): neurons in each hidden layer of V
            gamma_init (float): initial γ (times I); with learn_gamma=False its fixed value, 0 giving undamped dynamics
            learn_gamma (bool): learn γ as in the paper, or keep it fixed at gamma_init
            depth (int): hidden layers of V, 2 in the paper; the layers are named fc1 to fc{depth + 1}, output layer
                included, so checkpoints of the original two-layer V load unchanged
        """
        # POTENTIAL ENERGY V(q)
        super(DHNODE, self).__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1 hidden layer")
        self.latent_dim = latent_dim
        self.depth = depth
        sizes = [latent_dim] + [hidden_dim] * depth + [1]
        for i in range(depth + 1):
            setattr(self, f"fc{i + 1}", nn.Linear(sizes[i], sizes[i + 1]))

        self.tanh = nn.Tanh()

        # MASS AND DAMPING
        self.log_m = nn.Parameter(tc.zeros(latent_dim))
        self.learn_gamma = learn_gamma
        if gamma_init < 0 or (learn_gamma and gamma_init == 0):
            raise ValueError("gamma_init must be positive to be learned (γ is log-parametrized); "
                             "use learn_gamma=False for a fixed damping, 0 included")
        log_gamma = tc.full((latent_dim,), math.log(gamma_init) if gamma_init > 0 else -math.inf)
        if learn_gamma:
            self.log_gamma = nn.Parameter(log_gamma)
        else:
            self.register_buffer("log_gamma", log_gamma)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Load checkpoints of runs up to 25, which stored log γ under its former name log_epsilon."""
        if prefix + "log_epsilon" in state_dict:
            state_dict[prefix + "log_gamma"] = state_dict.pop(prefix + "log_epsilon")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, q):
        """Potential energy V(q), (..., 1) for latent geometries q (..., d)."""
        x = q
        for i in range(1, self.depth + 1):
            x = self.tanh(getattr(self, f"fc{i}")(x))
        return getattr(self, f"fc{self.depth + 1}")(x)

    def latent_damped_hamiltonian_ode(self, t, z):
        """Right-hand side of the latent damped Hamiltonian ODE (Eq. 2): dq/dt = p/m, dp/dt = -γ p/m - dV/dq.

        Inputs:
            t: time, unused but required by the solver
            z: latent states (q, p), (..., 2d)
        Outputs:
            dz_dt: (dq/dt, dp/dt), (..., 2d)
        """
        q, p = z.chunk(2, dim=-1)
        m, gamma = self.log_m.exp(), self.log_gamma.exp()
        with tc.enable_grad():
            q = q if q.requires_grad else q.detach().requires_grad_()
            dV_dq = tc.autograd.grad(self.forward(q).sum(), q, create_graph=True)[0]

        dq_dt = p/m
        dp_dt = -gamma * p / m - dV_dq

        return tc.cat([dq_dt, dp_dt], dim=-1)

    def loss_ODE(self, z, z_buffer):
        """L_ODE: mean squared error between rolled-out latent states and their buffer counterparts.

        Inputs:
            z: rolled-out latent states (q, p)
            z_buffer: buffer states (q̃, p̃), same shape
        Outputs:
            l_ODE: scalar loss
        """
        return tc.mean((z_buffer - z) ** 2)

    def loss_steady(self, z_steady, q_steady=None, phi_1=10, phi_2=10):
        """L_steady of Eq. 5 (Sec. 4.3), averaged over the batch: the rolled-out geometry and momentum at t_steady,
        phi_1 ||q(t_steady) - q_steady||^2 + phi_2 ||p(t_steady)||^2. The defaults are the paper's droplet weights.

        Inputs:
            z_steady: rolled-out latent states at t_steady, (batch, 2d)
            q_steady: steady state geometry; None is zero, as in the paper
            phi_1: weight of the geometry term
            phi_2: weight of the momentum term
        Outputs:
            l_steady: scalar loss
        """
        q, p = z_steady.chunk(2, dim=-1)
        if q_steady is None:
            q_steady = tc.zeros_like(q)
        return (phi_1 * ((q - q_steady) ** 2).sum(-1) + phi_2 * (p ** 2).sum(-1)).mean()

    def integrate_latent_ode(self, z0, t_eval, atol=1e-6, rtol=1e-3):
        """Integrate the latent ODE from z0 with Tsit5 (adaptive fifth-order Runge-Kutta) and an adjoint for gradients;
        states between solver steps are interpolated.

        Inputs:
            z0: initial latent states (q, p), (batch, 2d)
            t_eval: time points in frames, (batch, T)
            atol, rtol: step size tolerances; training uses the defaults
        Outputs:
            z_rolled_out: latent states at t_eval, (batch, T, 2d)
        """
        latend_DHNODE_term = to.ODETerm(self.latent_damped_hamiltonian_ode)
        step_size_controller = to.PIDController(atol=atol, rtol=rtol, pcoeff=0.2, icoeff=0.5, dcoeff=0.0, term=latend_DHNODE_term)

        adaptive_step_method = to.Tsit5(latend_DHNODE_term)

        # PID step size control, recommended for stiff dynamics
        solver = to.AutoDiffAdjoint(adaptive_step_method, step_size_controller)
        problem = to.InitialValueProblem(y0=z0, t_eval=t_eval)
        sol = solver.solve(problem)
        # solver steps and function evaluations, read by the training profiler
        self.last_stats = sol.stats

        return sol.ys

    def rollout(self, z0, t_eval, atol=1e-6, rtol=1e-3):
        """Integrate the latent ODE for evaluation. Gradients stay enabled because dV/dq needs autograd; the result is
        detached so no graph is kept.

        Inputs:
            z0: initial latent states (q, p), (batch, 2d)
            t_eval: time points in frames, (batch, T)
            atol, rtol: step size tolerances; training uses the defaults
        Outputs:
            z_rolled_out: latent states at t_eval, (batch, T, 2d)
        """
        with tc.enable_grad():
            z0 = z0.detach().requires_grad_()
            return self.integrate_latent_ode(z0, t_eval, atol=atol, rtol=rtol).detach()

    def energy(self, z):
        """Kinetic energy p²/2m, potential energy V(q) and their sum H; with damping, H can only fall along a trajectory.

        Inputs:
            z: latent states (..., 2d)
        Outputs:
            kinetic, potential, total: tensors of shape (...)
        """
        q, p = z.chunk(2, dim=-1)
        with tc.no_grad():
            kinetic = (p ** 2 / (2 * self.log_m.exp())).sum(-1)
            potential = self.forward(q).squeeze(-1)
        return kinetic, potential, kinetic + potential

    # STIFFNESS AND STABILITY (Sec. 4.4, see the module docstring)

    def potential_hessian(self, q):
        """Hessian of V at each latent geometry.

        Inputs:
            q: latent geometries, (N, d)
        Outputs:
            H: Hessians, (N, d, d)
        """
        with tc.enable_grad():
            return vmap(hessian(lambda qi: self.forward(qi).squeeze(-1)))(q.detach())

    def stiffness_metrics(self, q):
        """Stiffness and stability of the linearised dynamics at each latent geometry.

        Inputs:
            q: latent geometries, (N, d)
        Outputs:
            dict of numpy arrays with one value per geometry:
                hessian_max: largest |eigenvalue| of H, the paper's stiffness measure
                hessian_min: smallest eigenvalue of H, negative where V curves downwards
                jacobian_radius: largest |eigenvalue| of J, in 1/frames
                growth_rate: largest real part of the eigenvalues of J, in 1/frames; above 0 is locally unstable
                hessian_eigenvalues: eigenvalues of H, (N, d)
        """
        H = self.potential_hessian(q).detach().double().cpu()
        # symmetric up to round-off
        H = (H + H.transpose(-1, -2)) / 2
        m = self.log_m.exp().detach().double().cpu()
        gamma = self.log_gamma.exp().detach().double().cpu()
        n, d = H.shape[:2]

        J = tc.zeros(n, 2 * d, 2 * d, dtype=tc.float64)
        J[:, :d, d:] = tc.diag(1 / m)
        J[:, d:, :d] = -H
        J[:, d:, d:] = tc.diag(-gamma / m)

        h_eigs, j_eigs = tc.linalg.eigvalsh(H), tc.linalg.eigvals(J)
        return {"hessian_max": h_eigs.abs().amax(-1).numpy(),
                "hessian_min": h_eigs.amin(-1).numpy(),
                "jacobian_radius": j_eigs.abs().amax(-1).numpy(),
                "growth_rate": j_eigs.real.amax(-1).numpy(),
                "hessian_eigenvalues": h_eigs.numpy()}

    def stiffness_summary(self, q):
        """Summary for the training history: median stiffness and Jacobian radius, largest growth rate, share of
        geometries with negative curvature of V, and the median sorted Hessian spectrum."""
        metrics = self.stiffness_metrics(q)
        return {"hessian_max": float(np.median(metrics["hessian_max"])),
                "jacobian_radius": float(np.median(metrics["jacobian_radius"])),
                "growth_rate": float(metrics["growth_rate"].max()),
                "negative_curvature": float((metrics["hessian_min"] < 0).mean()),
                "hessian_spectrum": np.median(metrics["hessian_eigenvalues"], axis=0).tolist()}

    def solver_steps(self, n_frames):
        """Solver steps per frame and share of rejected steps of the last integration, averaged over its trajectories."""
        stats = getattr(self, "last_stats", None)
        if not stats or "n_steps" not in stats:
            return {"steps_per_frame": float("nan"), "rejected_share": float("nan")}
        steps = stats["n_steps"].float()
        accepted = stats.get("n_accepted", stats["n_steps"]).float()
        return {"steps_per_frame": (steps.mean() / max(n_frames, 1)).item(),
                "rejected_share": (1 - accepted.sum() / steps.sum().clamp(min=1)).item()}
