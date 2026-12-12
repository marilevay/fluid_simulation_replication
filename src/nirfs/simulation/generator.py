"""New simulations from a trained run: initial states sampled inside the convex hull of the training z0 in a 2D PCA,
rolled out by the DHNODE and decoded into meshes."""
import numpy as np
import torch as tc
from scipy.spatial import ConvexHull

from src.nirfs.architectures.inr import decode_grid, extract_mesh, unit_grid
from src.nirfs.evaluation.latent_space import PCA


class SimulationGenerator:
    def __init__(self, dhnode, inr, z_buffer, seed=42):
        self.dhnode = dhnode
        self.inr = inr
        self.rng = np.random.default_rng(seed)
        # frame-0 buffer states, (n_sims, 2d)
        self.z0 = z_buffer[:, 0].detach().cpu().numpy()
        # 2D hull needs at least 3 points
        self.pca = PCA(self.z0, k=2) if len(self.z0) >= 3 else None

    def sample_z0(self, n, max_tries=1000):
        """Sample new initial states z0 uniformly inside the convex hull of the training z0 in 2D PCA space.
        Input:
            n (int): Number of states to sample
            max_tries (int): Maximum number of rejection-sampling rounds
        Output:
            tc.Tensor: New z0 in latent space, (n, 2d)
            np.ndarray: The same points in PCA space, (n, 2)
        """
        if self.pca is None:
            raise ValueError("PCA has not been computed. Please initialize the SimulationGenerator with a valid z_buffer.")
        Y = self.pca.transform(self.z0)
        hull = ConvexHull(Y)
        # inside where A x + b <= 0
        A, b = hull.equations[:, :2], hull.equations[:, 2]
        lo, hi = Y[hull.vertices].min(axis=0), Y[hull.vertices].max(axis=0)

        samples = []

        for _ in range(max_tries):
            # oversample from the bounding box, keep points inside
            point = self.rng.uniform(lo, hi, size=(4*n, 2))
            inside = np.all(point @ A.T + b <= 1e-12, axis=1)
            samples.extend(point[inside])
            if len(samples) >= n:
                break

        if len(samples) < n:
            raise RuntimeError(f"Could not sample {n} points inside the convex hull after {max_tries} tries. Only sampled {len(samples)} points.")

        new_point = np.array(samples[:n])
        z0_new = self.pca.inverse_transform(new_point)
        device = next(self.dhnode.parameters()).device
        return tc.as_tensor(z0_new, dtype=tc.float32, device=device), new_point

    def rollout(self, z0, n_frames, stride = 1):
        """Integrate the DHNODE from z0 to get a latent trajectory.
        Input:
            z0 (tc.Tensor): Initial states, (n, 2d)
            n_frames (int): Number of frames to roll out
            stride (int): Keep every stride-th frame
        Output:
            tc.Tensor: Latent trajectory, (n, ceil(n_frames / stride), 2d)
        """
        t_eval = tc.arange(0, n_frames, stride, dtype=tc.float32, device=z0.device).expand(z0.shape[0], -1)
        return self.dhnode.rollout(z0, t_eval)

    def decode(self, q, grid_res=128, chunk=262_144):
        """Decode one latent geometry q into a mesh (INR on a grid over [-1, 1]^3, then marching cubes).
        Returns (verts, faces), or None when the grid has no surface."""
        device = next(self.inr.parameters()).device
        return extract_mesh(decode_grid(self.inr, q, unit_grid(grid_res, device), chunk=chunk))
