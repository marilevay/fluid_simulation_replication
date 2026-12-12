"""SDF sampling of each normalized mesh frame, half inside and half outside the surface, saved to the processed
directory."""
import os

import igl
import numpy as np
from tqdm.auto import tqdm

from src.nirfs.preprocessing.meshes import MeshLoader


class SampleProcessor:
    """Samples points and signed distances for every frame of a simulation and saves them as .npy files."""
    def __init__(self, raw_dir="data/raw", processed_dir="data/processed", n_samples=1000, n_uniform=100000, inside_frac=0.5,
                 sample_surface=False, scale=None, outside_region="ball", norm_radius=0.95):
        """
        Inputs:
            n_samples (int): SDF samples per frame
            n_uniform (int): candidate points drawn per sampling round
            inside_frac (float): share of samples inside the surface
            scale (float or None): shared normalization scale; None computes each simulation's own
            outside_region (str): "ball" samples outside points in the unit ball, as the paper; "cube" in [-1, 1]^3,
                the mesh extraction grid, so none of it is left without samples
            norm_radius (float): radius the meshes are normalized to, used only when scale is None
        """
        assert outside_region in ("ball", "cube"), f"outside_region must be 'ball' or 'cube', not {outside_region!r}"
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        if not os.path.exists(processed_dir):
            os.makedirs(processed_dir)
        self.n_samples = n_samples
        self.n_uniform = n_uniform
        self.sample_surface = sample_surface
        self.inside_frac = inside_frac
        self.scale = scale
        self.outside_region = outside_region
        self.norm_radius = norm_radius

    def sample_ball(self, n_uniform, rng=np.random):
        """Uniform points in the unit ball: a uniform direction from normalized Gaussians, radius u^(1/3).

        Inputs:
            n_uniform (int): number of points
            rng (np.random.Generator): random number generator
        Outputs:
            points (np.ndarray): (n_uniform, 3)
        """
        gaussian_points = rng.normal(size=(n_uniform, 3))
        norms = np.linalg.norm(gaussian_points, axis=1, keepdims=True)

        # cube root of u gives a uniform density in volume
        u = rng.uniform(size=(n_uniform, 1))
        return gaussian_points / norms * np.power(u, 1/3)

    def sample_outside_region(self, n_uniform, rng=np.random):
        """Uniform candidate points for the outside samples, in the unit ball or the cube [-1, 1]^3 (see outside_region)."""
        if self.outside_region == "cube":
            return rng.uniform(-1.0, 1.0, size=(n_uniform, 3))
        return self.sample_ball(n_uniform, rng)

    def sample_uniformly(self, vertices, faces, max_reps=20):
        """Sample points uniformly inside the mesh (from its bounding box) and outside it (from outside_region), equal
        numbers of each, shuffled. Fewer than n_samples are returned if max_reps rounds do not find enough.

        Inputs:
            vertices (np.ndarray): vertices, (V, 3)
            faces (np.ndarray): faces, (F, 3)
            max_reps (int): maximum sampling rounds per side
        Outputs:
            X (np.ndarray): points, (N, 3), float32
            SDF (np.ndarray): signed distances, (N,), float32
        """
        n_inside = int(self.n_samples * self.inside_frac)
        n_outside = self.n_samples - n_inside

        # inside: bounding-box points with negative signed distance are uniform inside the mesh
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        X_inside, SDF_inside, count = [], [], 0
        for _ in range(max_reps):
            X = np.random.uniform(lo, hi, size=(self.n_uniform, 3))
            SDF = igl.signed_distance(X, vertices, faces)[0]
            X_inside.append(X[SDF < 0]); SDF_inside.append(SDF[SDF < 0])
            count += int((SDF < 0).sum())
            if count >= n_inside:
                break

        # outside: points of the outside region with non-negative signed distance
        X_outside, SDF_outside, count = [], [], 0
        for _ in range(max_reps):
            X = self.sample_outside_region(self.n_uniform)
            SDF = igl.signed_distance(X, vertices, faces)[0]
            X_outside.append(X[SDF >= 0]); SDF_outside.append(SDF[SDF >= 0])
            count += int((SDF >= 0).sum())
            if count >= n_outside:
                break

        X_inside, SDF_inside = np.concatenate(X_inside), np.concatenate(SDF_inside)
        X_outside, SDF_outside = np.concatenate(X_outside), np.concatenate(SDF_outside)
        k = min(len(X_inside), len(X_outside), n_inside, n_outside)

        X = np.concatenate([X_inside[:k], X_outside[:k]]).astype(np.float32)
        SDF = np.concatenate([SDF_inside[:k], SDF_outside[:k]]).astype(np.float32)
        random_index = np.random.permutation(len(X))
        return X[random_index], SDF[random_index]

    def generate_point_cloud(self, sim_id="mesh", mesh_loader=None):
        """Sample every frame of a simulation and save points and signed distances to the processed directory. Existing
        files are kept, so clear the directory before resampling with different settings.

        Inputs:
            sim_id (str): simulation ID, prefix of the output files
            mesh_loader (MeshLoader or None): loader of this simulation that already has its scale and frame centres,
                so the meshes are not scanned again; None creates one
        """
        if mesh_loader is None:
            mesh_loader = MeshLoader(self.raw_dir, norm_radius=self.norm_radius)
        if self.scale is not None:
            # shared scale, so this simulation's own is not computed
            mesh_loader.scale = self.scale
        elif mesh_loader.scale is None:
            mesh_loader.compute_scaling()

        frames = mesh_loader.get_frames()
        
        for frame in tqdm(frames.keys(), desc="Processing frames"):
            vertices, faces, name =  mesh_loader.get_frame_mesh(frame)

            points_file = f"{self.processed_dir}/{sim_id}_{name}_sampled_points.npy"
            distances_file = f"{self.processed_dir}/{sim_id}_{name}_signed_distances.npy"

            if os.path.exists(points_file) and os.path.exists(distances_file):
                sampled_points = np.load(points_file)
                distances = np.load(distances_file)
            else:
                sampled_points, distances = self.sample_uniformly(vertices, faces)
                np.save(points_file, sampled_points)
                np.save(distances_file, distances)
