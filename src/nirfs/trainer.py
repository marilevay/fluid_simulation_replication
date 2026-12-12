"""Training loop of NIRFS (Sec. 4.2): short segments are sampled from each simulation; the buffer and DHNODE see every
frame of a segment, the decoder a downsampled subset. The buffer and decoder step every batch, the DHNODE every
ode_every batches."""

import os
import math
import numpy as np
import torch as tc
from torch import nn
from torch.utils.data import DataLoader
import time
from tqdm.auto import tqdm

from .profiler import NullProfiler
from .config import segment_length, lambda_growth, learning_rate_factor

class NIRFSTrainer:
    def __init__(self, device, dhnode, inr, seg_dataset, n_sims, n_frames, batch_size=1, 
                 latent_dim = 32, lr_dhnode=1e-3, lr_log_params=1e-2, lr_inr=1e-3, lr_latent=0.01, lamb=2.0, 
                 lamb_max = 2000.0, seg_len_max=None, lr_decay=1.0, lr_decay_steps=0,
                 num_epochs=1000, checkpoint_dir=None,
                 checkpoint_every=10, ode_every=10, profiler=None,
                 sigma=0.01, min_sign_accuracy=0.97, convergence_frames=10, convergence_points=2048,
                 latent_init_std=0.0, steady_loss=True):
        """Models, buffer, optimizers and schedules of a training run.

        Buffer: z̃ = (q̃, p̃), one state per frame, (n_sims, n_frames, 2d). NIRFS (Sec. 4.2) initializes it to zero or,
        "as in DeepSDF", from a normal distribution with small variance: here N(0, latent_init_std²), where None gives
        DeepSDF's 1/sqrt(latent_dim) and 0 gives z̃ = 0. A resumed run loads the buffer from its checkpoint.

        Gaussian embedding (Sec. 3.1): the decoder is trained on q' = q̃ + N(0, σ²), so it cannot tell apart latents
        closer than about σ.

        Convergence, checked at every checkpoint (Sec. 4.2: "converged when full trajectories rolled out by neural ODE
        match the buffer"): the rollout from each frame-0 state must match q̃ at every frame, with the worst frame's
        MSE per element of q below σ², the scale the Gaussian embedding teaches the decoder to ignore (p is left out,
        since the decoder never reads it). Not specified in NIRFS: the buffer must also reconstruct its frames, with at
        least min_sign_accuracy of the ground-truth points on the correct side of the decoded surface in the worst of
        convergence_frames checked frames per simulation (convergence_points each). This rules out a collapsed buffer
        that is trivially easy to match.

        L_steady (Sec. 4.3) can be switched off: Sec. 6 suggests "removing the damping term and adjusting learning
        strategy without the steady state loss" for inviscid fluids, which cannot come to rest. L_steady is then
        recorded as 0 and t_steady is used only by the diagnostics.
        """
        # MODELS AND DATA
        self.device = device
        self.batch_size = batch_size
        self.dhnode = dhnode.to(device)
        self.inr = inr.to(device)
        self.seg_loader = DataLoader(seg_dataset, batch_size=self.batch_size)
        self.latent_dim = latent_dim
        # time per part of each batch, see profiler.py
        self.profiler = profiler or NullProfiler()

        # LEARNING RATES
        self.lr_inr = lr_inr
        self.lr_latent = lr_latent 
        self.lr_dhnode = lr_dhnode
        # for log m and log γ
        self.lr_log_params = lr_log_params
        # DeepSDF-style step decay of lr_inr and lr_latent (see learning_rate_factor)
        self.lr_decay = lr_decay
        self.lr_decay_steps = lr_decay_steps

        # SCHEDULES
        # λ of the first epoch; self.lamb is the current λ (see lambda_growth)
        self.lamb_start = lamb
        self.lamb = lamb
        self.lamb_max = lamb_max
        self.seg_len_max = seg_len_max
        self.seg_len_start = seg_dataset.seg_len
        self.epochs = num_epochs
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_every = checkpoint_every
        self.ode_every = ode_every

        # BUFFER
        self.latent_init_std = latent_init_std if latent_init_std is not None else 1.0 / math.sqrt(latent_dim)
        z_init = tc.zeros((n_sims, n_frames, 2 * latent_dim), device=device).normal_(0.0, self.latent_init_std)
        self.z_buffer = nn.Parameter(z_init)

        # OPTIMIZERS
        # a fixed γ (learn_gamma=False) is a registered buffer, not a parameter, so it stays out of the optimizer
        log_params = [self.dhnode.log_m] + ([self.dhnode.log_gamma] if isinstance(self.dhnode.log_gamma, nn.Parameter) else [])
        energy_params = [p for n, p in self.dhnode.named_parameters() if n not in ("log_m", "log_gamma")]
        self.optimizer_dhnode = tc.optim.Adam([{"params": energy_params, "lr": self.lr_dhnode},
                                               {"params": log_params, "lr": self.lr_log_params}])
        self.optimizer_inr = tc.optim.Adam([{"params": self.inr.parameters(), "lr": self.lr_inr}, {"params": [self.z_buffer], "lr": self.lr_latent}])

        # LOSSES AND CONVERGENCE
        self.sigma = sigma
        self.steady_loss = steady_loss
        self.convergence_tolerance = sigma ** 2
        self.min_sign_accuracy = min_sign_accuracy
        self.convergence_frames = convergence_frames
        self.convergence_points = convergence_points
        # fixed ground-truth points of the checked frames, loaded at the start of training
        self.shape_check = None

        # HISTORIES
        self.training_loss_history = []
        self.relative_rollout_error_history = []
        self.diagnostics_history = []

    def checkpoint_path(self):
        """Return the path to the latest checkpoint file"""
        return os.path.join(self.checkpoint_dir, f"checkpoint_latest.pt")
    
    def save_checkpoint(self, epoch, global_step):
        """Save networks, buffer, optimizers and histories to the latest checkpoint.
        Input:
            epoch (int): Current epoch
            global_step (int): Current global step
        """
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        # write then rename, so an interrupt while saving keeps the previous checkpoint intact
        partial = self.checkpoint_path() + ".partial"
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
            }, partial)
        os.replace(partial, self.checkpoint_path())

    def load_checkpoint(self):
            """Load the latest checkpoint and return (start_epoch, global_step); (0, 0) for a fresh run."""
            if self.checkpoint_dir is None or not os.path.exists(self.checkpoint_path()):
                return 0, 0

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
            # drop gradients left by an interrupted epoch (e.g. partly accumulated DHNODE gradients)
            self.optimizer_dhnode.zero_grad(set_to_none=True)
            self.optimizer_inr.zero_grad(set_to_none=True)

            return checkpoint["epoch"] + 1, checkpoint["global_step"]

    def train(self, num_epochs, t_steady=10, start_epoch=0, global_step=0):
        """Run _train from start_epoch. After an interrupt, load_checkpoint and train resume from the last checkpoint;
        the schedules depend only on the epoch, so they continue as long as num_epochs is unchanged."""
        self.profiler.resume(start_epoch)
        try:
            return self._train(num_epochs, t_steady, start_epoch, global_step)
        except KeyboardInterrupt:
            self.profiler.interrupt()
            last = self.diagnostics_history[-1]["epoch"] if self.diagnostics_history else None
            print(f"Training interrupted. Resuming continues from the last checkpoint"
                  + (f", saved after epoch {last}" if last else ", or from the start if none was saved yet")
                  + "; the batches since then are trained again.")
            raise

    def _train(self, num_epochs, t_steady=10, start_epoch=0, global_step=0):
        """Train the buffer, INR decoder and DHNODE with L_SDF + λ L_ODE + L_steady (Sec. 4.3).

        The DHNODE integrates each segment from its first buffer state and, with L_steady, on to t_steady, where Eq. 5
        evaluates the rollout. The decoder reads q' = q̃ + N(0, σ²), drawn fresh each step (Gaussian embedding,
        Sec. 3.1); the DHNODE reads q̃. The buffer and decoder step every batch, the DHNODE every ode_every batches
        with the average of the gradients accumulated since its last step (Sec. 4.2).

        Input:
            num_epochs (int): Total number of epochs
            t_steady (int): Time of the steady state of Eq. 5, past the last frame
            start_epoch (int): Epoch to start from, for resuming
            global_step (int): Global step to start from, for resuming
        Output:
            list: Mean [SDF, ODE, steady] losses per epoch
            list: (epoch, relative rollout error) per checkpoint
        """
        # SETUP
        d, training_loss_history, relative_rollout_error_history = self.latent_dim, self.training_loss_history, self.relative_rollout_error_history

        self.global_step = global_step
        epoch = start_epoch - 1

        last_frame = self.z_buffer.shape[1] - 1
        if self.steady_loss and t_steady <= last_frame:
            raise ValueError("t_steady is too small, it should be larger than the last frame index to ensure steady state is reached.")

        # without L_steady the rollout stops at the segment's end
        t_steady_state = tc.tensor([float(t_steady)] if self.steady_loss else [], device=self.device)

        seg_ds = self.seg_loader.dataset
        prof = self.profiler
        run_start = time.perf_counter()

        # segment length of each epoch, from seg_len to seg_len_max (segment_length), within the shortest simulation
        shortest = min(len(frames) for frames in seg_ds.frame_index)
        seg_lens = [min(segment_length(epoch, self.seg_len_start, self.seg_len_max, num_epochs), shortest - 1)
                    for epoch in range(num_epochs)]

        # one progress bar over all batches, showing the epoch, the last batch's losses and the last checkpoint's
        # convergence measures
        bar = tqdm(total=sum(seg_ds.batches_per_epoch(seg_lens[epoch]) for epoch in range(start_epoch, num_epochs)),
                   desc="Training", unit="batch")
        status = {}
        for epoch in range(start_epoch, num_epochs):
            # SCHEDULES
            # set from the epoch number, so a resumed run continues them
            epoch_losses = []
            seg_ds.seg_len = seg_lens[epoch]
            # λ grows geometrically from lamb to lamb_max (see lambda_growth)
            growth = lambda_growth(self.lamb_start, self.lamb_max, num_epochs)
            self.lamb = min(self.lamb_start * growth ** epoch, self.lamb_max)
            # step decay of the learning rates; optimizer_inr groups are [decoder, buffer]
            lr_factor = learning_rate_factor(epoch, num_epochs, self.lr_decay, self.lr_decay_steps)
            self.optimizer_inr.param_groups[0]["lr"] = self.lr_inr * lr_factor
            self.optimizer_inr.param_groups[1]["lr"] = self.lr_latent * lr_factor

            prof.start_epoch(epoch, num_epochs=num_epochs, n_batches=len(self.seg_loader))
            status["epoch"] = f"{epoch + 1}/{num_epochs}"
            for batch in self.seg_loader:
                # BATCH
                prof.begin("transfer")
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                simulation_index = batch["simulation index"]
                frames = batch["frames"]
                decoded_frames = batch["decoded_frames"]
                x = batch["x"]
                sdf = batch["sdf"]
                w_geometry = batch["w_geometry"]

                batch_size, n_seg = frames.shape

                # FORWARD
                prof.begin("ode_forward")
                # the DHNODE reads the buffer states z̃ = (q̃, p̃) of the segment, (batch, n_seg, 2d)
                z_seg = self.z_buffer[simulation_index[:, None], frames]
                # q̃ of the frames the decoder sees, before the Gaussian embedding
                q_tilde = self.z_buffer[simulation_index[:, None], decoded_frames][..., :d]

                t_eval = tc.cat([frames.float(), t_steady_state.expand(batch_size, -1)], dim=1)
                z_roll = self.dhnode.integrate_latent_ode(z_seg[:, 0], t_eval=t_eval)
                z_ode = z_roll[:, :n_seg]

                prof.begin("inr_forward")
                # Gaussian embedding: q' = q̃ + N(0, σ²), read by the decoder only
                q_prime = q_tilde + tc.randn_like(q_tilde) * self.sigma
                # one q' per point of x
                q_input = q_prime[:, :, None, :].expand(-1, -1, x.shape[2], -1)

                # LOSSES
                loss_sdf = self.inr.loss_SDF(self.inr(q_input, x), sdf, w_geometry=w_geometry[..., None])
                loss_ode = self.dhnode.loss_ODE(z_ode, z_seg)
                loss_steady = self.dhnode.loss_steady(z_roll[:, n_seg]) if self.steady_loss else loss_ode.new_zeros(())

                loss = loss_sdf + self.lamb * loss_ode + loss_steady

                # UPDATES
                prof.begin("backward")
                self.optimizer_inr.zero_grad()
                loss.backward()
                prof.begin("optim_inr")
                self.optimizer_inr.step()

                # accumulate the DHNODE gradients over ode_every batches, then take one step with their average
                if (global_step + 1) % self.ode_every == 0:
                    prof.begin("optim_dhnode")
                    for p in self.dhnode.parameters():
                        if p.grad is not None:
                            p.grad /= self.ode_every
                    self.optimizer_dhnode.step()
                    self.optimizer_dhnode.zero_grad()

                global_step += 1

                # LOGGING
                prof.begin("logging")
                epoch_losses.append([loss_sdf.item(), loss_ode.item(), loss_steady.item()])
                bar.update(1)
                # the first batch too, so a slow or stuck ODE solve shows up at once
                if len(epoch_losses) % 10 == 1:
                    status.update(sdf=f"{epoch_losses[-1][0]:.3g}", ode=f"{epoch_losses[-1][1]:.3g}",
                                  steady=f"{epoch_losses[-1][2]:.3g}")
                    bar.set_postfix(status)
                prof.end_batch(step=global_step, epoch=epoch, seg_len=seg_ds.seg_len, losses=epoch_losses[-1],
                               solver_stats=getattr(self.dhnode, "last_stats", None))

            training_loss_history.append([float(l) for l in np.mean(epoch_losses, axis=0)])

            # CHECKPOINT
            # converged when the worst frame's rollout MSE of q is below σ² and the worst checked frame of the buffer
            # reaches min_sign_accuracy (see __init__)
            converged = False
            if (epoch + 1) % self.checkpoint_every == 0:
                with prof.task("rollout_error", epoch):
                    rollout_mse_q_max, rollout_mse, relative_rollout_error = self.rollout_error()
                    shape = self.buffer_shape_check()
                relative_rollout_error_history.append((epoch + 1, relative_rollout_error))
                buffer_ok = shape["buffer_sign_accuracy_min"] >= self.min_sign_accuracy
                rollout_ok = rollout_mse_q_max < self.convergence_tolerance
                status.update(rollout_q=f"{rollout_mse_q_max:.2g}/{self.convergence_tolerance:.2g}",
                              sign_min=f"{shape['buffer_sign_accuracy_min']:.1%}")
                bar.set_postfix(status)

                # learned m and γ, and whether the latent state settles by t_steady
                with prof.task("diagnostics", epoch):
                    diagnostics = self.latent_diagnostics(t_steady)
                self.diagnostics_history.append({"epoch": epoch + 1, "lambda": self.lamb, "seg_len": seg_ds.seg_len,
                                                 "lr_inr": self.optimizer_inr.param_groups[0]["lr"],
                                                 "lr_latent": self.optimizer_inr.param_groups[1]["lr"],
                                                 "rollout_mse_q_max": rollout_mse_q_max, "rollout_mse": rollout_mse,
                                                 "relative_rollout_error": relative_rollout_error,
                                                 "tolerance": self.convergence_tolerance,
                                                 "min_sign_accuracy": self.min_sign_accuracy, **shape, **diagnostics})
                converged = buffer_ok and rollout_ok
                prof.log_checkpoint(dict(self.diagnostics_history[-1], rollout_error=relative_rollout_error,
                                         converged=converged))

                if self.checkpoint_dir is not None:
                    with prof.task("checkpoint", epoch):
                        self.save_checkpoint(epoch, global_step)

            prof.end_epoch(epoch)
            if converged:
                bar.write(f"Converged at epoch {epoch + 1}: the buffer puts at least {self.min_sign_accuracy:.0%} of the points on the "
                      f"correct side in every checked frame, and the rollout matches q̃ within {self.convergence_tolerance:.3g} in every frame; stopping training.")
                break

        # END OF TRAINING
        bar.close()
        if self.checkpoint_dir and epoch >= start_epoch:
            self.save_checkpoint(epoch, global_step)
        prof.finish()
        if epoch >= start_epoch:
            sdf_l, ode_l, steady_l = training_loss_history[-1]
            print(f"Trained epochs {start_epoch + 1}-{epoch + 1} in {(time.perf_counter() - run_start) / 60:.1f} min. "
                  f"Last epoch losses: SDF {sdf_l:.4g}, ODE {ode_l:.4g}, Steady {steady_l:.4g}")

        return training_loss_history, relative_rollout_error_history

    def rollout_error(self):
        """Error of the full rollout from each simulation's frame-0 buffer state against the buffer over all frames.

        Output:
            float: MSE per element of q in the worst frame, averaged over simulations and dimensions; compared with
                the tolerance σ²
            float: MSE per element of z = (q, p) over all frames, the convergence measure of runs up to 25
            float: that MSE divided by the buffer variance over time, the metric logged by runs up to training_run_22
        """
        n_sims, n_frames, _ = self.z_buffer.shape
        d = self.latent_dim
        t_eval = tc.arange(n_frames, dtype=tc.float32, device=self.device).expand(n_sims, -1)
        z_roll = self.dhnode.rollout(self.z_buffer[:, 0], t_eval=t_eval)
        with tc.no_grad():
            squared = (self.z_buffer - z_roll) ** 2
            # per frame over simulations and q, worst frame
            rollout_mse_q_max = squared[..., :d].mean(dim=(0, 2)).max()
            rollout_mse = squared.mean()
            relative = rollout_mse / (self.z_buffer.var(dim=1).mean() + 1e-12)
            return rollout_mse_q_max.item(), rollout_mse.item(), relative.item()

    def _load_shape_check(self, seed=0, n=10):
        """Load fixed ground-truth points for convergence_frames evenly spaced frames per simulation, weighted by
        (|s| + 1)^-n as in training so they concentrate near the surface."""
        seg_ds = self.seg_loader.dataset
        files = seg_ds.sdf_dataset.files
        rng = np.random.default_rng(seed)
        sims, frames, xs, sdfs = [], [], [], []
        for s, frame_files in enumerate(seg_ds.frame_index):
            for f in np.unique(np.linspace(0, len(frame_files) - 1, self.convergence_frames).round().astype(int)):
                info = files[frame_files[f]]
                x, sdf = np.load(info["points_file"]), np.load(info["distances_file"])
                w = (np.abs(sdf) + 1) ** -n
                idx = rng.choice(len(sdf), min(self.convergence_points, len(sdf)), replace=False, p=w / w.sum())
                sims.append(s), frames.append(int(f)), xs.append(x[idx]), sdfs.append(sdf[idx])
        # equal point counts, so the frames stack
        n_min = min(len(s) for s in sdfs)
        self.shape_check = {"sims": tc.as_tensor(sims, device=self.device), "frames": tc.as_tensor(frames, device=self.device),
                            "x": tc.as_tensor(np.stack([x[:n_min] for x in xs]), dtype=tc.float32, device=self.device),
                            "sdf": tc.as_tensor(np.stack([s[:n_min] for s in sdfs]), dtype=tc.float32, device=self.device)}

    def buffer_shape_check(self):
        """How well the buffer reconstructs its frames: q̃ of the checked frames is decoded directly (no Gaussian
        embedding noise) at their fixed ground-truth points.

        Output:
            dict: buffer_sign_accuracy_min (worst checked frame), buffer_sign_accuracy_mean and buffer_sdf_mse
        """
        if self.shape_check is None:
            self._load_shape_check()
        check = self.shape_check
        with tc.no_grad():
            q = self.z_buffer[check["sims"], check["frames"], :self.latent_dim]
            pred = self.inr(q[:, None, :].expand(-1, check["x"].shape[1], -1), check["x"])
            sign_accuracy = ((pred < 0) == (check["sdf"] < 0)).float().mean(-1)
            return {"buffer_sign_accuracy_min": sign_accuracy.min().item(),
                    "buffer_sign_accuracy_mean": sign_accuracy.mean().item(),
                    "buffer_sdf_mse": ((pred - check["sdf"]) ** 2).mean().item()}

    def latent_diagnostics(self, t_steady):
        """Learned m and γ, and the norms of q and p of the rollout at frame 0, the last frame and t_steady.

        Input:
            t_steady (int): Time at which the steady state is checked
        Output:
            dict: m, γ, |q| and |p|, buffer spread, stiffness at the buffer (DHNODE.stiffness_summary) and solver steps
        """
        z0 = self.z_buffer[:, 0].detach()
        t = tc.tensor([0.0, self.z_buffer.shape[1] - 1.0, float(t_steady)], device=self.device).expand(len(z0), -1)
        q, p = self.dhnode.rollout(z0, t).chunk(2, dim=-1)
        # solver steps of the rollout from frame 0 to t_steady
        steps = self.dhnode.solver_steps(t_steady)

        # stiffness at 10 buffer frames per simulation, where the dynamics are trained
        frames = tc.linspace(0, self.z_buffer.shape[1] - 1, 10, device=self.device).long()
        stiffness = self.dhnode.stiffness_summary(self.z_buffer[:, frames, :self.latent_dim].detach().reshape(-1, self.latent_dim))
        # spread of q̃ (path length and variance over time), to detect a buffer collapsing onto one shape
        q_buffer = self.z_buffer[..., :self.latent_dim].detach()
        return {"mass": self.dhnode.log_m.exp().mean().item(),
                "damping": self.dhnode.log_gamma.exp().mean().item(),
                "q_norm": q.norm(dim=-1).mean(0).tolist(),
                "p_norm": p.norm(dim=-1).mean(0).tolist(),
                "buffer_path_length": (q_buffer[:, 1:] - q_buffer[:, :-1]).norm(dim=-1).sum(-1).mean().item(),
                "buffer_variance": q_buffer.var(dim=1).sum(-1).mean().item(),
                **stiffness, **steps}
