import numpy as np
import torch as tc
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
import torch.nn as nn
from src.nirfs.data import MeshLoader
from skimage.measure import marching_cubes

# PCA of the latent state trajectories 
# The landscape of the latent spaces were explored through the eigenvalues of the Hessian from 
# the learned energy function H(V(q))
# without imposing any constraints, the energy function naturally learns to be convex around an equilibrium point 

class PCA:
    def __init__(self, latent_vectors, k=2, standardize=True, eps=1e-8):
        X = np.array(latent_vectors, dtype=float)
        if X.shape[0] <= k:
            raise ValueError("Number of latent vectors must be greater than the number of principal components (k).")

        self.k = k
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0, ddof=1) + eps if standardize else np.ones(X.shape[1])
        Xs = (X - self.mean) / (self.std)

        # single value decomposition (SVD) of standardized data
        # X_standardized = U @ diag(S) @ V^t
        _, S, Vt = np.linalg.svd(Xs, full_matrices=False)
        self.eigenvalues = S ** 2 / (X.shape[0] - 1)
        self.explained_variance = self.eigenvalues / self.eigenvalues.sum()
        self.components = Vt[:k].T

        self.total_explained_variance = self.explained_variance[:k].sum()
        self.reduced_data = Xs @ self.components

    def transform(self, Z):
        """Transform higher dimensional embeddings to 2D
        Input:
            Z (np.ndarray): Higher dimensional embeddings
        Output:
            np.ndarray: 2D embeddings
        """
        return ((np.asarray(Z) - self.mean) / self.std) @ self.components

    def inverse_transform(self, Y):
        """Transform 2D embeddings back to the original higher dimensional space"""
        return (np.asarray(Y) @ self.components.T) * self.std + self.mean

    def visualize_cumulative_variance_ratio(self):
        """Visualize the cumulative explained variance ratio by principal components"""
        plt.figure(figsize=(10, 5))
        plt.plot(np.cumsum(self.explained_variance), marker='o')
        plt.xlabel('Number of Principal Components')
        plt.ylabel('Cumulative Explained Variance')
        plt.title('Cumulative Explained Variance Ratio by Principal Components')
        plt.grid()
        plt.show()

    def visualize_embedding(self, Y_new=None):
        """Visualize the 2D embedding of the latent vectors with the convex hull
        Input:
            Y_new (np.ndarray, optional): New points to plot on the embedding
        Output:
            None
        """
        Y = self.reduced_data 
        hull = ConvexHull(Y)
        loop = np.append(hull.vertices, hull.vertices[0])
        plt.figure(figsize=(6, 6))
        plt.plot(Y[loop, 0], Y[loop, 1], 'r-')
        if Y_new is not None:
            plt.scatter(*np.asarray(Y_new).T, marker='x', label="sampled z0", s=50)
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.title(f'2D Embedding of z0 ({self.total_explained_variance:.2f} variance)')
        plt.legend()
        plt.show()

# creating new simulations 
# fist attempted method: a novel simulation of a binary droplet collision is randomly sampled 
# from its domain. Two droplets of new sizes collide at new angle and speed 
# we achieve this by sampling the convex hull of a 2D embedding of the latent initial conditions of the training set

class SimulationGenerator:
    def __init__(self, dhnode, inr, z_buffer, seed=42):
        self.dhnode = dhnode
        self.inr = inr
        self.rng = np.random.default_rng(seed)
        self.z0 = z_buffer[:, 0].detach().cpu().numpy()  # initial latent states for all simulations
        self.pca = PCA(self.z0, k=2) if len(self.z0) >= 3 else None# obtain PCA of the latent vectors to reduce the dimensionality to 2D for visualization and sampling

    def sample_z0(self, n, max_tries=1000):
        """Sample new initial latent states z0 from the convex hull of the PCA-reduced latent space
        Input:
            n (int): Number of new initial latent states to sample
            max_tries (int): Maximum number of attempts to sample points inside the convex hull
        Output:
            tc.Tensor: Sampled initial latent states z0 in the original latent space
            np.ndarray: Corresponding 2D PCA-reduced points
        """
        if self.pca is None:
            raise ValueError("PCA has not been computed. Please initialize the SimulationGenerator with a valid z_buffer.")
        Y = self.pca.transform(self.z0)
        hull = ConvexHull(Y) # sample from the ConvexHull
        A, b = hull.equations[:, :2], hull.equations[:, 2]
        lo, hi = Y[hull.vertices].min(axis=0), Y[hull.vertices].max(axis=0)

        samples = []

        for _ in range(max_tries):
            point = self.rng.uniform(lo, hi, size=(4*n, 2))  # sample more points to increase the chance of finding valid ones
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

    def rollout(self, z0, n_frames, stride = 1): # DHNODE integration
        """Take the sampled initial condition and turn it into a latent trajectory
        Input:
            z0 (tc.Tensor): Initial latent states
            n_frames (int): Number of frames to rollout
            stride (int): Stride for time evaluation
        Output:
            tc.Tensor: Rolled out latent trajectory
        """ 
        t_eval = tc.arange(0, n_frames, stride, dtype=tc.float32, device=z0.device).expand(z0.shape[0], -1)
        with tc.no_grad():
            return self.dhnode.integrate_latent_ode(z0, t_eval)

    def decode(self, q, grid_res=128, chunk=262_144): # INR + marching cubes to reconstruct the mesh on 64**3 batch size 
        """
        Decode the latent representation into a 3D mesh using an Implicit Neural Representation (INR) and marching cubes.
        
        Input:
            q (tc.Tensor): Latent representation
            grid_res (int): Resolution of the 3D grid for marching cubes
            chunk (int): Size of chunks to process the grid in
        Output:
            tuple: Vertices and faces of the reconstructed mesh
        """
        device = next(self.inr.parameters()).device
        linspace = tc.linspace(-1, 1, grid_res, device=device)
        grid = tc.stack(tc.meshgrid(linspace, linspace, linspace, indexing='ij'), dim=-1).reshape(-1, 3)

        with tc.no_grad():
            sdf = tc.cat([self.inr(q.expand(len(g), -1), g) for g in grid.split(chunk)])
        sdf = sdf.reshape(grid_res, grid_res, grid_res).cpu().numpy()
        if sdf.min() > 0 or sdf.max() < 0:
            return None 

        spacing = 2.0 / (grid_res - 1)
        verts, faces, _, _ = marching_cubes(sdf, level=0.0, spacing=(spacing,)*3)
        verts = verts - 1.0

        # orient faces outward so the signed volume is positive
        if MeshLoader.mesh_volume(verts, faces) < 0:
            faces = np.ascontiguousarray(faces[:, ::-1])
        return verts, faces
                