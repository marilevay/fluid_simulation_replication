# DHNODE decoder per the NIRFS specifications

import torch as tc
import torch.nn as nn
import torchode as to
import math

# Two fully connected layers with 128 neurons in each layer and the tanh activations
class DHNODE(nn.Module):
    def __init__(self, latent_dim=32, hidden_dim=128):
        super(DHNODE, self).__init__()
        # In joint training, we maintain a buffer of latent vectors with one vector for each each frame in ground truth simulations
        # during training, the buffer and the DHNODE are updated based on every frame of each segment

        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)  # learnable bias term for the potential energy function

        self.tanh = nn.Tanh()

        # m is a diagonal latent mass matrix initialized as an identity
        self.log_m = nn.Parameter(tc.zeros(latent_dim))
        # epsilon is a diagonal latent damping coefficient initialized as an identity * 0.00001
        self.log_epsilon = nn.Parameter(tc.full((latent_dim,), math.log(1e-5)))

    def forward(self, q):
        """Forward pass of the DHNODE decoder"""
        x = self.tanh(self.fc1(q))
        x = self.tanh(self.fc2(x))
        x = self.fc3(x) # Add the learnable bias term
        return x

    # Latent Damped Hamiltonian Neural ODEs
    # z(t) = (q(t), p(t)) denotes the latent space trajectory
    # q is a latent geometry vector and p is a latent geometry momentum vector 
    
    # We will learn these three matrices (m, epsilon and V) for the binary droplet collision scenario
    # V(q) is latent potential energy function that is parametrized by an MLP
    
    # epsilon is a diagonal latent damping coefficient
    def latent_damped_hamiltonian_ode(self, t, z):
        """Compute the latent damped Hamiltonian ODE dynamics
        
        Inputs:
            t: time (not used in this function, but required by the ODE solver)
            z: latent state (q, p)
        Outputs:
            dz_dt: time derivative of the latent state (dq/dt, dp/dt)"""
        q, p = z.chunk(2, dim=-1)
        m, eps = self.log_m.exp(), self.log_epsilon.exp()
        with tc.enable_grad():
            q = q if q.requires_grad else q.detach().requires_grad_()
            dV_dq = tc.autograd.grad(self.forward(q).sum(), q, create_graph=True)[0]

        dq_dt = p/m
        dp_dt = -eps * p / m - dV_dq

        return tc.cat([dq_dt, dp_dt], dim=-1)

    def loss_ODE(self, z, z_buffer):
        """Compute the ODE loss between the current latent state and the buffer
        
        Inputs:
            z: current latent state (q, p)
            z_buffer: latent state from the buffer (q_buffer, p_buffer)
        Outputs:
            l_ODE: ODE loss
        
        """
        # we compare this segment of latent spaces at discrete time points 
        # and subtract its counterpart in the buffer
        return tc.mean((z_buffer - z) ** 2)

    def loss_steady(self, z_rolled_out, q_steady=None, phi_1=10, phi_2=10):
        """Compute the steady state loss for the latent ODE trajectories
        
        Inputs:
            z_rolled_out: latent states at the time points t_eval
            q_steady: latent geometry vector at steady state (default is zero)
            phi_1: weight for the geometry loss
            phi_2: weight for the momentum loss
        Outputs:
            l_steady: steady state loss
        """

        # we fulfill a steady state constraint at a time t_steady far enough in time for the fluid to be at rest
        # we obtain an MSE loss for the steady state of every trajectory segment that is defined
        # with a geometry and a geometry momentum vector at t_steady 
        q_rolled_out, p_rolled_out = z_rolled_out.chunk(2, dim=-1)
        if q_steady is None:
            q_steady = tc.zeros_like(q_rolled_out)
        l_steady = ((phi_1 * (q_rolled_out - q_steady)**2).sum(-1) + phi_2 * (p_rolled_out **2).sum(-1)).mean()
        return l_steady

    def integrate_latent_ode(self, z0, t_eval):
        """Integrate the latent ODE using a numerical solver from uniformly sampled states until t_steady
        
        Inputs:
            z0: initial latent state (q0, p0)
            t_eval: time points to evaluate the latent ODE solution
        Outputs:
            z_rolled_out: latent states at the time points t_eval
        """
        # using the fifth order Runge-Kutta method (RK45) of Tsitouras with adaptative time step for latent trajectory integration
        # solutions for at a particular time t are obtained through interpolation
        latend_DHNODE_term = to.ODETerm(self.latent_damped_hamiltonian_ode)
        step_size_controller = to.PIDController(atol=1e-6, rtol=1e-3, pcoeff=0.2, icoeff=0.5, dcoeff=0.0, term=latend_DHNODE_term)

        adaptive_step_method = to.Tsit5(latend_DHNODE_term)

        # when working with stiff dynamics, PIDController was the recommendation
        solver = to.AutoDiffAdjoint(adaptive_step_method, step_size_controller)
        problem = to.InitialValueProblem(y0=z0, t_eval=t_eval)
        sol = solver.solve(problem)

        return sol.ys

    def rollout(self, z0, t_eval):
        """Integrate the latent ODE for evaluation, without keeping the graph. The states require gradients as in
        training, since dV/dq needs autograd, and the result is detached so no graph is kept afterwards
        
        Inputs:
            z0: initial latent state (q0, p0)
            t_eval: time points to evaluate the latent ODE solution
        Outputs:
            z_rolled_out: latent states at the time points t_eval
        """
        with tc.enable_grad():
            z0 = z0.detach().requires_grad_()
            return self.integrate_latent_ode(z0, t_eval).detach()

