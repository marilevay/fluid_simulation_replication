import os
import re
import json
import random
import numpy as np
import igl
import torch as tc
from torch.utils.data import Dataset
from pathlib import Path
import polyscope as ps
from tqdm import tqdm

class MeshLoader:
    """Load meshes from a directory"""
    
    def __init__(self, raw_dir="data/raw", resolution=125):
        self.raw_dir = raw_dir
        self.frames = self.get_frames()
        self.center = None
        self.scale = None
        self.resolution = resolution

    def frame_at(self, scene):
        """Extract the frame number from the scene name using regex"""
        return int(re.search(r"(\d+)", scene.name).group(1))

    def get_frames(self):
        """Get all frames from the raw directory and return a dictionary mapping frame numbers to file paths"""
        found_frames = {self.frame_at(scene): scene for scene in Path(self.raw_dir).glob("*.obj")}
        #print(found_frames)
        return {frame: found_frames[frame] for frame in sorted(found_frames)}

    def load_mesh(self, path_to_frames):
        """Load mesh and return raw vertices and faces
        Input:
            path_to_frames (Path): Path to the mesh file
        Output:
            vertices (np.ndarray): Vertices of the mesh
            faces (np.ndarray): Faces of the mesh
            name (str): Name of the mesh
        """
        mesh = igl.read_triangle_mesh(str(path_to_frames))
        vertices = mesh[0]
        faces = mesh[1]
        name = path_to_frames.stem
        
        return vertices, faces, name

    @staticmethod
    # make mesh_volume a static method since it does not depend on the instance
    def mesh_volume(V, F, per_tetrahedron=False):
        """Compute the volume of a mesh
        
        Input:
            V (np.ndarray): The vertices of the mesh
            F (np.ndarray): The faces of the mesh
            per_tetrahedron (bool): Whether to return the volume of each tetrahedron or the total volume
        Output:
            float or np.ndarray: The total volume of the mesh or the volume of each tetrahedron if per_tetrahedron is True
        """
        # Compute the volume of each tetrahedron formed by the mesh faces and the origin
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        vol = np.einsum('ij,ij->i', a, np.cross(b, c)) / 6.0
        return vol if per_tetrahedron else vol.sum()

    @staticmethod
    def volume_centroid(V, F, return_volume=False):
        """Compute the volume centroid of a mesh
        
        Input:
            V (np.ndarray): The vertices of the mesh
            F (np.ndarray): The faces of the mesh
            return_volume (bool): Whether to return the total volume along with the centroid
        Output:
            np.ndarray or tuple: The volume centroid, or a tuple of the centroid and the total volume if return_volume is True
        """
        vol = MeshLoader.mesh_volume(V, F, per_tetrahedron=True)
        total = vol.sum()
        if total <= 0:
            raise ValueError("Mesh volume is non-positive, cannot compute centroid.")
        centroid = (V[F].sum(axis=1) / 4.0 * vol[:, None]).sum(axis=0) / total

        return (centroid, total) if return_volume else centroid

    def cross_section_area(self, V, F, center, axis):
        """Compute the cross-sectional area of a mesh at a given center along a specified axis
        
        Input:
            V (np.ndarray): The vertices of the mesh
            F (np.ndarray): The faces of the mesh
            center (np.ndarray): The center of the cross-section
            axis (np.ndarray): The axis along which to compute the cross-section
        Output:
            float: The cross-sectional area
        """
        # obtain the orthonormal basis (u, v) of the plane orthogonal to the collision axis
        axis = axis / np.linalg.norm(axis)  # normalize the axis of the simulation
        u = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 1.0 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)

        # points on a reglar grid on the plane, where inside points have negative signed distance values
        lin = np.linspace(-1.0, 1.0, self.resolution)
        a, b = np.meshgrid(lin, lin)
        points = center + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v
        inside = igl.signed_distance(points, V, F)[0] < 0
        return inside.sum() * (2.0 / (self.resolution - 1)) ** 2

    def collision_parameters(self, setup):
        """Derive the collision axis, relative speed, impact offset, total volume and momentum
        
        Input:
            setup (dict): Setup parameters for the simulation
        Output:
            dict: A dictionary containing the collision parameters
        """
        r1, r2 = float(setup["r1"]), float(setup["r2"])
        x1, x2, v1, v2 = (np.asarray(setup[k], dtype=float) for k in ["x1", "x2", "v1", "v2"])
        v_rel = v1 - v2 
        axis = v_rel / np.linalg.norm(v_rel)
        # offset of the impact point from the center of the two droplets, normalized by the sum of their radii
        distance = x2 - x1 
        impact_offset = np.linalg.norm(distance - (distance @ axis) * axis) / (r1 + r2)
        momentum = r1 ** 3 * v1 + r2 ** 3 * v2
        return {
            "axis": axis.tolist(),
            "relative_speed": float(np.linalg.norm(v_rel)),
            "impact_offset": float(impact_offset),
            "total_volume": float((4.0 / 3.0) * np.pi *(r1 ** 3 + r2 ** 3)),
            "momentum": momentum.tolist()
        }

    def geometry_weights(self, axis, early_weight, late_weight, smooth=5):
        """Obtain the weight frames from the initial geometry to the end of radial expansion of the droplets by 
        early_weight and late_weight, with a smooth transition between the two weights
        
        Input:
            axis (np.ndarray): The collision axis
            early_weight (float): The weight for early frames
            late_weight (float): The weight for late frames
            smooth (int): The size of the smoothing window
        Output:
            weights (np.ndarray): The computed weights for each frame
            areas (np.ndarray): The computed cross-sectional areas for each frame
            end_expansion (int): The frame where the expansion ends
        """
        areas = []
        for frame in tqdm(self.frames, desc="Computing cross-sectional areas"):
            V, F, _ = self.get_frame_mesh(frame)
            centroid = MeshLoader.volume_centroid(V, F)
            area = self.cross_section_area(V, F, centroid, axis)
            areas.append(area)
        areas = np.array(areas)

        # smooth the areas using np.convolve with a window of size smooth
        smoothed = np.convolve(areas, np.ones(smooth) / smooth, mode='same')
        # frames where the droplets are in contact with each other 
        contact = np.argmax(smoothed > 0)
        # potential local maxima in the smoothed areas
        peaks = [t for t in range(max(contact, 1), len(smoothed) - 1) if smoothed[t] > smoothed[t - 1] and smoothed[t] > smoothed[t + 1]]
        # end of the expansion corresponds to the first local maximum after the contact frame, or the last frame there there are no local maxima
        end_expansion = peaks[0] if peaks else len(smoothed) - 1
        if not peaks:
            print("No local maxima found, all frames will be weighted as early_weight")

        weights = np.where(np.arange(len(areas)) <= end_expansion, early_weight, late_weight)
        return weights, areas, end_expansion

    def compute_scaling(self):
        """Normalize mesh to unit sphere and center it at the origin, based on the maximum radius from the centroid across all frames"""
        # loops over all frames, then computes each frame's centroid and maximum radius
        first_frame = next(iter(self.frames))
        V, F, _ = self.load_mesh(self.frames[first_frame])
        self.center = MeshLoader.volume_centroid(V, F)

        max_radius = 0.0
        for frame, path_to_frame in self.frames.items():
            V, F, _ = self.load_mesh(path_to_frame)
            # calculate the volume centroid
            radius = np.linalg.norm(V - self.center, axis=1).max()
            max_radius = max(max_radius, radius)

        self.scale = 0.95 / max_radius if max_radius > 0 else 1.0
    
    def write_metadata(self, json_path, sim_id, setup, early_weight, late_weight):
        """Write metadata for the simulation, including collision parameters, normalization, and frame-wise data
        Input:
            json_path (str): Path to the output JSON file
            sim_id (str): ID of the simulation
            setup (dict): Setup parameters for the simulation
            early_weight (float): Weight for early frames
            late_weight (float): Weight for late frames
        Output:
            metadata (dict): The generated metadata
        """
        if self.scale is None:
            self.compute_scaling()

        collision = self.collision_parameters(setup)
        w_geometry, areas, end_expansion = self.geometry_weights(np.asarray(collision['axis']), early_weight, late_weight)
        collision["end_expansion"] = int(end_expansion)

        rows = []
        for frame, path_to_frame in tqdm(self.frames.items(), desc="Writing metadata"):
            V, F, _ = self.load_mesh(path_to_frame)
            centroid, volume = MeshLoader.volume_centroid(V, F, return_volume=True)
            rows.append([frame, volume, *centroid])

        rows = np.array(rows)
        frames, volume, center_of_mass = rows[:, 0], rows[:, 1], rows[:, 2:5]
        volume_drift_perc = 100 * (volume - volume[0]) / volume[0]
        center_of_mass_drift = np.linalg.norm(center_of_mass - center_of_mass[0], axis=1)

        center_of_mass_velocity, center_of_mass_offset = np.polyfit(frames, center_of_mass, deg=1)
        center_of_mass_line_dev = np.linalg.norm(center_of_mass - (center_of_mass_velocity * frames[:, None] + center_of_mass_offset), axis=1)

        metadata = {
            "sim_id": sim_id,
            "manual": setup.get("manual", {}),
            "setup": {k: v for k, v in setup.items() if k != "manual"},
            "collision": collision,
            "normalization": {
                "center": self.center.tolist(),
                "scale": float(self.scale)
            },
            "summary": {
                "center_of_mass_velocity": center_of_mass_velocity.tolist(),
                "final_volume_drift_perc": float(volume_drift_perc[-1]),
            },

            "frames": {
                "frame": frames.astype(int).tolist(),
                "volume": volume.tolist(),
                "volume_drift_perc": volume_drift_perc.tolist(),
                "center_of_mass": center_of_mass.tolist(),
                "center_of_mass_drift": center_of_mass_drift.tolist(),
                "center_of_mass_line_dev": center_of_mass_line_dev.tolist(),
                "cross_section_area": areas.tolist(),
                "w_geometry": w_geometry.tolist()
            }
        }

        json_path = Path(json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(metadata, f, indent=2)
        return metadata

    def get_frame_mesh(self, frame):
        """Get mesh for a specific frame
        Input:
            frame (int): Frame number to retrieve the mesh for
        Output:
            V (np.ndarray): Vertices of the mesh
            F (np.ndarray): Faces of the mesh
            name (str): Name of the mesh
        """
        if self.scale is None:
            self.compute_scaling()
        V, F, name = self.load_mesh(self.frames[frame])
        return (V - self.center) * self.scale, F, name


class SampleProcessor:
    """Pipeline for generating point clouds from meshes"""
    def __init__(self, raw_dir="data/raw", processed_dir="data/processed", n_samples=1000, n_uniform=100000, inside_frac=0.5, sample_surface=False, scale=None):
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        if not os.path.exists(processed_dir):
            os.makedirs(processed_dir)
        self.n_samples = n_samples
        self.n_uniform = n_uniform
        self.sample_surface = sample_surface
        self.inside_frac = inside_frac
        self.scale = scale

    def sample_ball(self, n_uniform, rng=np.random):
        """Uniformly smapling points from unit sphere using Gaussian variables for x, y, z

        Input:
            n_uniform (int): Number of points to sample
            rng (np.random.Generator): Random number generator
        
        Output:
            points (np.ndarray): Sampled points in 3D space
        """
        gaussian_points = rng.normal(size=(n_uniform, 3))
        norms = np.linalg.norm(gaussian_points, axis=1, keepdims=True) # ||p|| = 1 fo follow a uniform direction

        u = rng.uniform(size=(n_uniform, 1)) # u in [0, 1] 
        return gaussian_points / norms * np.power(u, 1/3)

    def sample_uniformly(self, vertices, faces, max_reps=10):
        """Sample points uniformly in the bounding box of the mesh and classify them as inside or outside
        
        Input:
            vertices (np.ndarray): Vertices of the mesh
            faces (np.ndarray): Faces of the mesh
            max_reps (int): Maximum number of repetitions to sample points if not enough inside/outside points are found
        Output:
            X (np.ndarray): Sampled points
            SDF (np.ndarray): Signed distances of the sampled points
        """
        
        expected_inside = int(self.n_samples * self.inside_frac)
        expected_outside = self.n_samples - expected_inside

        # initialize arrays to store inside and outside points
        X_inside, X_outside, SDF_inside, SDF_outside = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0)
        inside_count, outside_count = 0, 0

        for _ in range(max_reps):
            if inside_count >= expected_inside and outside_count >= expected_outside:
                break

            # Sample random points in the bounding box
            X = self.sample_ball(self.n_uniform)
            # Compute signed distances
            SDF = igl.signed_distance(X, vertices, faces)[0]

            # Use negative SDFs as a mask to classify points as inside or outside
            negative_SDF = SDF < 0

            # Check if we have enough inside and outside points
            if inside_count < expected_inside:
                X_inside = np.vstack([X_inside, X[negative_SDF]])
                SDF_inside = np.hstack([SDF_inside, SDF[negative_SDF]])
                inside_count += int(negative_SDF.sum())

            if outside_count < expected_outside:
                X_outside = np.vstack([X_outside, X[~negative_SDF]])
                SDF_outside = np.hstack([SDF_outside, SDF[~negative_SDF]])
                outside_count += int((~negative_SDF).sum())

        # Compute the minimum points to be distributed between inside and outside to ensure we have enough samples  
        k = min(inside_count, outside_count, expected_outside, expected_inside)
        
        # Concatenate the inside and outside points
        X = np.concatenate([X_inside[:k], X_outside[:k]]).astype(np.float32)
        SDF = np.concatenate([SDF_inside[:k], SDF_outside[:k]]).astype(np.float32)
        random_index = np.random.permutation(len(X))

        return X[random_index], SDF[random_index]

    def generate_point_cloud(self, sim_id="mesh"):
        """
        Generate point clouds from meshes per frame and save them to the processed directory.
        
        Input:
            sim_id (str): Identifier for the simulation, used in naming the output files.
        Output:
            Saves sampled points and signed distances for each frame in the processed directory.
        """

        mesh_loader = MeshLoader(self.raw_dir)
        mesh_loader.compute_scaling()
        if self.scale is not None:
            mesh_loader.scale = self.scale

        frames = mesh_loader.get_frames()
        
        for frame in tqdm(frames.keys(), desc="Processing frames"):
            vertices, faces, name =  mesh_loader.get_frame_mesh(frame)
            
            # Check if data already exists
            points_file = f"{self.processed_dir}/{sim_id}_{name}_sampled_points.npy"
            distances_file = f"{self.processed_dir}/{sim_id}_{name}_signed_distances.npy"
            
            # Load data
            if os.path.exists(points_file) and os.path.exists(distances_file):
                # print(f"    [Existing File] Loading data for {name}")
                sampled_points = np.load(points_file)
                distances = np.load(distances_file)
            else:
                # print(f"    [New File] Sampling points for {name}")
                sampled_points, distances = self.sample_uniformly(vertices, faces)
                
                # Save data
                np.save(points_file, sampled_points)
                np.save(distances_file, distances)
    
    def get_dataset_stats(self, sim_id, mesh_name):
        """Get statistics about generated dataset for all files of a specific mesh."""
        points_file = f"{self.processed_dir}/{sim_id}_{mesh_name}_sampled_points.npy"
        distances_file = f"{self.processed_dir}/{sim_id}_{mesh_name}_signed_distances.npy"
        
        if os.path.exists(points_file) and os.path.exists(distances_file):
            points = np.load(points_file)
            distances = np.load(distances_file)
            
            print(f"Dataset stats for {sim_id}_{mesh_name}:")
            print(f"  Total points: {len(points)}")
            print(f"  SDF range: [{distances.min():.4f}, {distances.max():.4f}]")
            print(f"  Inside surface (SDF < 0): {(distances < 0).sum()}")
            print(f"  Outside surface (SDF > 0): {(distances > 0).sum()}")
            print(f"  Near surface (|SDF| < 0.01): {(np.abs(distances) < 0.01).sum()}")
            
            return {'points': points, 'distances': distances}
        else:
            print(f"No dataset found for {sim_id}_{mesh_name}")
            return None

class SDFDataset(Dataset):
    """
    SDF Dataset class that uses preprocessed data from DataProcessor.
    Compatible with DeepSDF training pipeline - supports latent code learning.
    """
    
    def __init__(self, processed_dir, n_points, sim_ids = ["mesh"], seed_value=42, split='train'):
        """
        Initialize dataset from DataProcessor output.
        
        Parameters:
            n_points (int): Number of points to sample from each mesh
            seed_value (int): Random seed for reproducibility
            split (str): 'train' or 'val'
            processed_dir (str): Directory containing processed data
            sim_ids (list): List of simulation IDs to include in the dataset
            n_points (int): Number of points to sample from each mesh
        """
        self.split = split
        self.seed = np.random.seed(seed_value)
        self.n_points = n_points
        
        # Get file list for this split
        self.files, self.frame_index = self.build_index(processed_dir, sim_ids)

    def build_index(self, processed_dir, simulation_ids):
        files, frame_index = [], []
        for sim_id in simulation_ids:
            points = sorted(Path(processed_dir).glob(f"{sim_id}_*_sampled_points.npy"))
            if not points:
                raise FileNotFoundError(f"No processed data found for simulation ID '{sim_id}' in directory '{processed_dir}'. Please run SampleProcessor to generate the data.")
            frame_nums = [int(re.search(r"(\d+)_sampled_points", p.stem).group(1)) for p in points]
            assert frame_nums == list(range(frame_nums[0], frame_nums[0] + len(frame_nums))), "Frame numbers are not consecutive."

            # find per-frame open weights from the simulation metadata, looked up by the frame number 
            with open(Path(processed_dir) / f"{sim_id}_metadata.json", "r") as f:
                frames_metadata = json.load(f)["frames"]
            w_geometry = dict(zip(frames_metadata["frame"], frames_metadata["w_geometry"]))
            missing = [p for p in points if not p.with_name(p.name.replace('_sampled_points.npy', '_signed_distances.npy')).exists()]
            assert not missing, f"{len(missing)} Frames of {sim_id} have no signed distances file"

            simulation_frames = []
            for p, frame_num in zip(points, frame_nums):
                files.append({
                    'points_file': str(p),
                    'distances_file': str(p.with_name(p.name.replace('_sampled_points.npy', '_signed_distances.npy'))),
                    'frame_num': frame_num,
                    'simulation_id': sim_id, 
                    'w_geometry': w_geometry[frame_num]
                })
                simulation_frames.append(len(files) - 1)
            frame_index.append(simulation_frames)

        return files, frame_index
    
    def __getitem__(self, idx, n=10):           
        
        # load preprocessed data from SampleProcessor
        file_info = self.files[idx]
        sampled_points = np.load(file_info['points_file'])
        # samples are drawn from the SDF dataset according to a weight w_point
        # for a given SDF x = SDF(x) for a point x in binary collision if w_point = (|s| + 1)^-n
        # n = 10
        sdf_values = np.load(file_info['distances_file'])
        # point sampling probability 
        w_points = (np.abs(sdf_values) + 1) ** -n
        # convert to tensors
        idx = np.random.choice(len(sdf_values), self.n_points, replace=False, p = w_points / np.sum(w_points))
        
        return tc.from_numpy(sampled_points[idx]), tc.from_numpy(sdf_values[idx]), tc.tensor(file_info['w_geometry'],  dtype=tc.float32)
    
    def __len__(self):
        return len(self.files)

class SegmentDataset(Dataset):
    def __init__(self, sdf_dataset, seg_len, n_decode, epoch_size):
        self.sdf_dataset = sdf_dataset
        self.frame_index = sdf_dataset.frame_index
        self.seg_len = seg_len
        self.n_decode = n_decode
        self.epoch_size = epoch_size

    def __getitem__(self, _):
        simulation_index = random.randrange(len(self.frame_index))
        start_frame = random.randrange(len(self.frame_index[simulation_index]) - self.seg_len)
        frames = tc.arange(start_frame, start_frame + self.seg_len + 1)
        # obtain the frames in the segment that go through the decoder to computer L_SDF
        decoded_frames = frames[tc.linspace(0, self.seg_len, self.n_decode).long()]
        x, sdf, w = zip(*(self.sdf_dataset[self.frame_index[simulation_index][f]] for f in decoded_frames.tolist()))
        return {"simulation index": simulation_index, "frames": frames, "decoded_frames": decoded_frames, 
                "x": tc.stack(x), "sdf": tc.stack(sdf), "w_geometry": tc.stack(w)}

    def __len__(self):
        return self.epoch_size