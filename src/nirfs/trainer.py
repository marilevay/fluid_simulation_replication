# Training logic for the NIRFS framework.

# We conduct training with a short fluid sequence segments uniformly sampled from the full length sequences.
# The buffer and DHNODE are updated based on every frame of each segment 
# The decoder is updated based on every frame uniformly downsampled from each segment 

# In the same epoch, we iterate through the same number of frames of SDF samples as the total numer of framed in a training set
# The buffer and decoder are updated at each batch.
# The neural ODEs arre updated on the order of eery 10 batches. 

import os
import numpy as np
import torch as tc
from torch import nn
from torch.utils.data import DataLoader
import time
from tqdm import tqdm
import matplotlib.pyplot as plt

# run training loop for the DHNODE and INR decoders
# with the SDF sample dataset
class NIRFSTrainer:
    def __init__(self, device, dhnode, inr, seg_dataset, n_sims, n_frames, batch_size=1, 
                 latent_dim = 32, lr_dhnode=1e-3, lr_log_params=1e-2, lr_inr=1e-3, lr_latent=0.01, lamb=2.0, 
                 lamb_max = 2000.0, lamb_growth=1.0, seg_len_growth=None, seg_len_max=None, 
                 num_epochs=1000, checkpoint_dir=None, 
                 checkpoint_every=10, ode_every=10, tolerance=1e-4):

        self.device = device
        self.batch_size = batch_size
        self.dhnode = dhnode.to(device)
        self.inr = inr.to(device)
        self.seg_loader = DataLoader(seg_dataset, batch_size=self.batch_size)

        self.lr_inr = lr_inr
        self.lr_latent = lr_latent 
        self.lr_dhnode = lr_dhnode
        self.lr_log_params = lr_log_params  # mass and damping, which are log-parametrized


        self.lamb = lamb
        self.lamb_max = lamb_max
        self.lamb_growth = lamb_growth

        self.seg_len_growth = seg_len_growth
        self.seg_len_max = seg_len_max
        self.seg_len_start = seg_dataset.seg_len

        self.latent_dim = latent_dim
        self.z_buffer = nn.Parameter(tc.zeros((n_sims, n_frames, 2 * latent_dim), device=device))  # Initialize z_buffer with appropriate dimensions

        log_params = [self.dhnode.log_m, self.dhnode.log_epsilon]
        energy_params = [p for n, p in self.dhnode.named_parameters() if n not in ("log_m", "log_epsilon")]
        self.optimizer_dhnode = tc.optim.Adam([{"params": energy_params, "lr": self.lr_dhnode},
                                               {"params": log_params, "lr": self.lr_log_params}])

        self.optimizer_inr = tc.optim.Adam([{"params": self.inr.parameters(), "lr": self.lr_inr}, {"params": [self.z_buffer], "lr": self.lr_latent}])

        self.epochs = num_epochs
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_every = checkpoint_every
        self.ode_every = ode_every
        self.convergence_tolerance = tolerance  # set a default convergence tolerance

        self.training_loss_history = []
        self.relative_rollout_error_history = []
        self.diagnostics_history = []

    def checkpoint_path(self):
        """Return the path to the latest checkpoint file"""
        return os.path.join(self.checkpoint_dir, f"checkpoint_latest.pt")
    
    def save_checkpoint(self, epoch, global_step):
        """Save the current state of the pipeline at a given epoch and step
        Input:
            epoch (int): Current epoch number
            global_step (int): Current global step number
        Output:
            None
        """
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        tc.save({
                "epoch": epoch,
                "global_step": global_step,
                "lamb": self.lamb,
                "dhnode_state_dict": self.dhnode.state_dict(),
                "inr_state_dict": self.inr.state_dict(),
                "z_buffer": self.z_buffer.data,
                "optimizer_dhnode_state_dict": self.optimizer_dhnode.state_dict(),
                "optimizer_inr_state_dict": self.optimizer_inr.state_dict(),
                "training_loss_history": self.training_loss_history,
                "relative_rollout_error_history": self.relative_rollout_error_history,
                "diagnostics_history": self.diagnostics_history
            }, self.checkpoint_path())

    def load_checkpoint(self):
            """Load the latest checkpoint if it exists, otherwise return 0, 0 for a fresh run"""
            if self.checkpoint_dir is None or not os.path.exists(self.checkpoint_path()):
                return 0, 0 # fresh run 
            
            checkpoint = tc.load(self.checkpoint_path(), map_location=self.device)
            self.dhnode.load_state_dict(checkpoint['dhnode_state_dict'])
            self.inr.load_state_dict(checkpoint['inr_state_dict'])
            with tc.no_grad():
                self.z_buffer.copy_(checkpoint['z_buffer'].to(self.device))
            self.optimizer_dhnode.load_state_dict(checkpoint['optimizer_dhnode_state_dict'])
            self.optimizer_inr.load_state_dict(checkpoint['optimizer_inr_state_dict'])
            self.lamb = checkpoint['lamb']
            self.training_loss_history = checkpoint.get('training_loss_history', [])
            self.relative_rollout_error_history = [tuple(e) for e in checkpoint.get('relative_rollout_error_history', [])]
            self.diagnostics_history = checkpoint.get('diagnostics_history', [])

            return checkpoint["epoch"] + 1, checkpoint["global_step"]

    def train(self, num_epochs, t_steady=10, dt_steady_state=10, n_steady_state=10, start_epoch=0, global_step=0):
        """Train the DHNODE and INR decoders with the SDF sample dataset
        Input:
            num_epochs (int): Number of epochs to train
            t_steady (int): Time step to start evaluating steady state
            dt_steady_state (int): Time step increment for steady state evaluation
            n_steady_state (int): Number of steady state evaluations
            start_epoch (int): Epoch to start training from (useful for resuming)
            global_step (int): Global step to start training from (useful for resuming)
        Output:
            list: Training loss history for each epoch
            list: Relative rollout error history for each checkpoint
        """
        # store training history
        d, training_loss_history, relative_rollout_error_history = self.latent_dim, self.training_loss_history, self.relative_rollout_error_history

        self.global_step = global_step
        epoch = start_epoch - 1

        last_frame = self.z_buffer.shape[1] - 1
        if t_steady <= last_frame:
            raise ValueError("t_steady is too small, it should be larger than the last frame index to ensure steady state is reached.")

        t_steady_state = (t_steady + dt_steady_state * tc.arange(n_steady_state)).float().to(self.device)

        # the z_buffer provides direct inputs to the DHNODE and INR decoders for each frame of a segment
        # the buffer and decoder are updated at each batch/step
        # the neural ODEs are updated at every 10 steps at a time
        seg_ds = self.seg_loader.dataset
        
        for epoch in tqdm(range(start_epoch, num_epochs), desc="Epochs", unit="epoch"):
            epoch_losses = []
            # gradually increase segment length during trainng to allow the learnable latent space 
            # to capture the dynamics of the fluid over longer time horizons
            if self.seg_len_growth:
                seg_ds.seg_len = min(self.seg_len_start * 2 ** (epoch // self.seg_len_growth), self.seg_len_max or last_frame) 

            # progress within the epoch: speed and the latest losses, so a stalled run shows up before the epoch ends
            progress = tqdm(self.seg_loader, desc=f"Epoch {epoch + 1}/{num_epochs}", unit="batch", leave=False)
            for batch in progress:
                batch_start = time.perf_counter()
                # transfer to GPU
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                # extract information from the batch
                simulation_index = batch["simulation index"]
                frames = batch["frames"]
                decoded_frames = batch["decoded_frames"]
                x = batch["x"]
                sdf = batch["sdf"]
                w_geometry = batch["w_geometry"]

                batch_size, n_seg = frames.shape

                z_seg = self.z_buffer[simulation_index[:, None], frames]
                q_decoder = self.z_buffer[simulation_index[:, None], decoded_frames][..., :d]

                t_eval = tc.cat([frames.float(), t_steady_state.expand(batch_size, -1)], dim=1)
                z_roll = self.dhnode.integrate_latent_ode(z_seg[:, 0], t_eval=t_eval)
                z_ode, z_steady_state = z_roll[:, :n_seg], z_roll[:, n_seg:]

                # obtain Gaussian embedding entries from q 
                q_gaussian = q_decoder + tc.randn_like(q_decoder) * 0.01  # Add Gaussian noise to q_decoder
                q_input = q_gaussian[:, :, None, :].expand(-1, -1, x.shape[2], -1)  # Expand q_in to match the shape of x

                # computing the losses
                loss_sdf = self.inr.loss_SDF(self.inr(q_input, x), sdf, w_geometry=w_geometry[..., None])
                loss_ode = self.dhnode.loss_ODE(z_ode, z_seg)
                loss_steady = self.dhnode.loss_steady(z_steady_state)

                loss = loss_sdf + self.lamb * loss_ode + loss_steady

                self.optimizer_inr.zero_grad()
                loss.backward()
                self.optimizer_inr.step()

                # accumulate the DHNODE gradients over ode_every batches, then take one step with their average
                if (global_step + 1) % self.ode_every == 0:
                    for p in self.dhnode.parameters():
                        if p.grad is not None:
                            p.grad /= self.ode_every
                    self.optimizer_dhnode.step()
                    self.optimizer_dhnode.zero_grad()

                global_step += 1

                epoch_losses.append([loss_sdf.item(), loss_ode.item(), loss_steady.item()])
                # time the first batches of the run, so a slow or stuck ODE solve shows up right away
                if global_step - self.global_step <= 3:
                    print(f"batch {global_step}: {time.perf_counter() - batch_start:.2f} s, "
                          f"SDF {loss_sdf.item():.4g}, ODE {loss_ode.item():.4g}, Steady {loss_steady.item():.4g}", flush=True)
                if len(epoch_losses) % 10 == 0:
                    progress.set_postfix(sdf=f"{epoch_losses[-1][0]:.3g}", ode=f"{epoch_losses[-1][1]:.3g}",
                                         steady=f"{epoch_losses[-1][2]:.3g}")

            training_loss_history.append([float(l) for l in np.mean(epoch_losses, axis=0)])

            # adaptively increase the weight of the ODE loss 
            self.lamb = min(self.lamb * self.lamb_growth, self.lamb_max)

            sdf_l, ode_l, steady_l = training_loss_history[-1]
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss SDF: {sdf_l:.4f}, Loss ODE: {ode_l:.4f}, Loss Steady: {steady_l:.4f}')

            converged = False
            # check convergence for the full trajectories rolled out by the latent ODEs
            if (epoch + 1) % self.checkpoint_every == 0:
                relative_rollout_error = self.rollout_error()
                relative_rollout_error_history.append((epoch + 1, relative_rollout_error))
                print(f'Relative Rollout Error: {relative_rollout_error:.6f}')

                # learned mass and damping, and whether the latent state settles by t_steady
                diagnostics = self.latent_diagnostics(t_steady)
                self.diagnostics_history.append({"epoch": epoch + 1, "lambda": self.lamb, "seg_len": seg_ds.seg_len, **diagnostics})
                print(f"lambda {self.lamb:.1f}, seg_len {seg_ds.seg_len}, mass {diagnostics['mass']:.3f}, "
                      f"damping {diagnostics['damping']:.2e}, |q| {[round(v, 2) for v in diagnostics['q_norm']]}, "
                      f"|p| {[round(v, 2) for v in diagnostics['p_norm']]}")

                converged = relative_rollout_error < self.convergence_tolerance

                if self.checkpoint_dir is not None:
                    self.save_checkpoint(epoch, global_step)

            if converged:
                print("Convergence reached based on rollout error. Stopping training.")
                break


        if self.checkpoint_dir and epoch >= start_epoch:
            self.save_checkpoint(epoch, global_step)

        return training_loss_history, relative_rollout_error_history

    def rollout_error(self):
        """Compute the rollout error for the latent ODE trajectories, as the buffer is also trained,
        we can compare the buffer with the rolled out latent ODE trajectories
        
        Output:
            float: Relative rollout error normalized by the variance of the z_buffer
        
        """

        n_sims, n_frames, _ = self.z_buffer.shape
        # obtain t_eval for all simulations and frames, and roll out the latent ODE trajectories
        t_eval = tc.arange(n_frames, dtype=tc.float32, device=self.device).expand(n_sims, -1)
        z_roll = self.dhnode.rollout(self.z_buffer[:, 0], t_eval=t_eval)
        with tc.no_grad():
            rollout_error = tc.mean((self.z_buffer - z_roll) ** 2)
            # return the normalized rollout error by the variance of the z_buffer to account for scale differences
            return (rollout_error / (self.z_buffer.var(dim=1).mean() + 1e-12)).item()

    def latent_diagnostics(self, t_steady):
        """Learned mass and damping, and the size of q and p at the first frame, the last frame and t_steady
        Input:
            t_steady (int): Time step to evaluate the latent state for steady state diagnostics
        Output:
            dict: Dictionary containing mass, damping, and norms of q and p at different time points
        """
        z0 = self.z_buffer[:, 0].detach()
        t = tc.tensor([0.0, self.z_buffer.shape[1] - 1.0, float(t_steady)], device=self.device).expand(len(z0), -1)
        q, p = self.dhnode.rollout(z0, t).chunk(2, dim=-1)
        return {"mass": self.dhnode.log_m.exp().mean().item(),
                "damping": self.dhnode.log_epsilon.exp().mean().item(),
                "q_norm": q.norm(dim=-1).mean(0).tolist(),
                "p_norm": p.norm(dim=-1).mean(0).tolist()}


    def visualize_loss(self, history):
        """Visualize the training loss history for SDF, ODE, and Steady state losses, each on its own log-scale axis,
        since they differ by many orders of magnitude

        Input:
            history (list): List of loss values for each epoch, where each entry is a list of [loss_sdf, loss_ode, loss_steady]
        Output:
            None
        """
        history = np.asarray(history)
        epochs = np.arange(1, len(history) + 1)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, values, name in zip(axes, history.T, ["Loss SDF", "Loss ODE", "Loss Steady"]):
            ax.semilogy(epochs, values, marker="o")
            ax.set_title(name)
            ax.set_xlabel("Epochs")
            ax.grid(True, which="both", alpha=0.3)
        axes[0].set_ylabel("Loss")
        plt.tight_layout()
        plt.show()
