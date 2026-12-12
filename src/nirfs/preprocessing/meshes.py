"""Loading of the Mantaflow surface meshes of one simulation: normalization, volumes, collision parameters, geometry
weights and the per-simulation metadata."""
import json
import re
from pathlib import Path

import igl
import numpy as np
from tqdm.auto import tqdm


class MeshLoader:
    """Meshes of one simulation (one .obj per frame), centred on each frame's volume centroid and scaled by a shared
    factor so the farthest surface point sits at norm_radius."""
    def __init__(self, raw_dir="data/raw", resolution=125, per_frame_center=True, norm_radius=0.95):
        self.raw_dir = raw_dir
        self.frames = self.get_frames()
        self.centers = {}
        self.per_frame_center = per_frame_center
        self.scale = None
        self.resolution = resolution
        # largest distance of the fluid from its centre after normalization
        self.norm_radius = norm_radius

    def frame_center(self, frame, V=None, F=None):
        """Volume centroid of a frame, cached per frame. With per_frame_center=False it returns self.centers as is."""
        if not self.per_frame_center:
            return self.centers
        if frame not in self.centers:
            if V is None:
                V, F, _ = self.load_mesh(self.frames[frame])
            self.centers[frame] = MeshLoader.volume_centroid(V, F)
        return self.centers[frame]

    def frame_at(self, scene):
        """Frame number of a mesh file, the first number in its name."""
        return int(re.search(r"(\d+)", scene.name).group(1))

    def get_frames(self):
        """Mesh files of raw_dir by frame number, in frame order."""
        found_frames = {self.frame_at(scene): scene for scene in Path(self.raw_dir).glob("*.obj")}
        return {frame: found_frames[frame] for frame in sorted(found_frames)}

    def load_mesh(self, path_to_frames):
        """Load a mesh as stored, without centring or scaling.

        Inputs:
            path_to_frames (Path): mesh file
        Outputs:
            vertices (np.ndarray): (V, 3)
            faces (np.ndarray): (F, 3)
            name (str): file name without extension
        """
        mesh = igl.read_triangle_mesh(str(path_to_frames))
        vertices = mesh[0]
        faces = mesh[1]
        name = path_to_frames.stem
        
        return vertices, faces, name

    @staticmethod
    def mesh_volume(V, F, per_tetrahedron=False):
        """Signed volume of a closed mesh, from the tetrahedra spanned by each face and the origin; negative when the
        faces point inwards.

        Inputs:
            V (np.ndarray): vertices, (V, 3)
            F (np.ndarray): faces, (F, 3)
            per_tetrahedron (bool): return the volume of each tetrahedron, (F,), instead of the total
        Outputs:
            float or np.ndarray: total volume, or per-tetrahedron volumes
        """
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        vol = np.einsum('ij,ij->i', a, np.cross(b, c)) / 6.0
        return vol if per_tetrahedron else vol.sum()

    @staticmethod
    def volume_centroid(V, F, return_volume=False):
        """Volume centroid (centre of mass at uniform density) of a closed mesh.

        Inputs:
            V (np.ndarray): vertices, (V, 3)
            F (np.ndarray): faces, (F, 3)
            return_volume (bool): also return the total volume
        Outputs:
            centroid (np.ndarray): (3,), or (centroid, volume) with return_volume
        """
        vol = MeshLoader.mesh_volume(V, F, per_tetrahedron=True)
        total = vol.sum()
        if total <= 0:
            raise ValueError("Mesh volume is non-positive, cannot compute centroid.")
        centroid = (V[F].sum(axis=1) / 4.0 * vol[:, None]).sum(axis=0) / total

        return (centroid, total) if return_volume else centroid

    def cross_section_area(self, V, F, center, axis):
        """Area of the mesh's cross-section through center, in the plane orthogonal to axis, counted on a
        resolution x resolution grid over [-1, 1]^2.

        Inputs:
            V (np.ndarray): vertices, (V, 3)
            F (np.ndarray): faces, (F, 3)
            center (np.ndarray): point on the plane, (3,)
            axis (np.ndarray): plane normal, e.g. the collision axis, (3,)
        Outputs:
            float: cross-sectional area
        """
        # orthonormal basis (u, v) of the plane
        axis = axis / np.linalg.norm(axis)
        u = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 1.0 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)

        # grid points on the plane; inside points have negative signed distance
        lin = np.linspace(-1.0, 1.0, self.resolution)
        a, b = np.meshgrid(lin, lin)
        points = center + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v
        inside = igl.signed_distance(points, V, F)[0] < 0
        return inside.sum() * (2.0 / (self.resolution - 1)) ** 2

    def collision_parameters(self, setup):
        """Collision axis, relative speed, impact offset, total volume and momentum of the two droplets.

        Inputs:
            setup (dict): simulation setup with radii r1, r2, positions x1, x2 and velocities v1, v2
        Outputs:
            dict: collision parameters
        """
        r1, r2 = float(setup["r1"]), float(setup["r2"])
        x1, x2, v1, v2 = (np.asarray(setup[k], dtype=float) for k in ["x1", "x2", "v1", "v2"])
        v_rel = v1 - v2 
        axis = v_rel / np.linalg.norm(v_rel)
        # impact offset: distance between the droplet centres orthogonal to the axis, over the sum of the radii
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

    @staticmethod
    def n_bodies(V, F, min_share=0.01):
        """Number of separate fluid bodies: connected parts of the mesh with at least min_share of its vertices, so
        stray splash fragments do not count."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
        graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(V), len(V)))
        _, labels = connected_components(graph, directed=False)
        return int((np.bincount(labels) >= min_share * len(V)).sum())

    def geometry_weights(self, axis, early_weight, late_weight, expansion_frames=None, smooth=5, prominence=0.1):
        """Geometry weights w_geometry (Sec. 4.3): early_weight "from the pre-collision initial geometry to the end of
        radial expansion", late_weight after. As in NIRFS, the end of expansion is "the earliest local maximum of the
        cross-sectional area orthogonal to the collision axis". Not specified in NIRFS: the plane passes through each
        frame's volume centroid, and the maximum is searched only from contact on (the first frame where the droplets
        form one body), since before contact the plane can cut one droplet and give a meaningless area. A maximum must
        stand out by prominence times the area's range after contact, so noise on a slowly changing area does not
        count.

        Without such a maximum, the fluid is still spreading at the last frame. NIRFS then weights every frame
        early_weight (expansion_frames=None). Different from NIRFS, expansion_frames=n ends the expansion n frames
        after contact instead, so the collision and early merging keep their emphasis.

        Inputs:
            axis (np.ndarray): collision axis, (3,)
            early_weight (float): weight up to the end of expansion
            late_weight (float): weight after it
            expansion_frames (int or None): frames after contact where expansion ends when the area has no maximum
            smooth (int): width of the moving-average window on the areas
            prominence (float): smallest prominence of a maximum, as a share of the area's range after contact
        Outputs:
            weights (np.ndarray): weight per frame
            areas (np.ndarray): cross-sectional area per frame
            end_expansion (int): index of the frame where expansion ends
            contact (int): index of the first frame with one body
            method (str): how the end was found: "area maximum", "contact + expansion_frames" or "no end (all early)"
        """
        from scipy.signal import find_peaks
        axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
        areas, bodies = [], []
        for frame in tqdm(self.frames, desc="Computing cross-sectional areas"):
            V, F, _ = self.get_frame_mesh(frame)
            areas.append(self.cross_section_area(V, F, MeshLoader.volume_centroid(V, F), axis))
            bodies.append(MeshLoader.n_bodies(V, F))
        areas, bodies = np.array(areas), np.array(bodies)
        last = len(areas) - 1

        contact = int(np.argmax(bodies == 1)) if (bodies == 1).any() else 0
        # moving average, with the ends padded by their own values so the smoothing makes no maximum at the edges
        half = smooth // 2
        padded = np.pad(areas, (half, smooth - 1 - half), mode="edge")
        after_contact = np.convolve(padded, np.ones(smooth) / smooth, mode="valid")[contact:]
        spread = after_contact.max() - after_contact.min()
        peaks = find_peaks(after_contact, prominence=prominence * spread)[0] if spread > 0 else []

        if len(peaks):
            end_expansion, method = contact + int(peaks[0]), "area maximum"
        elif expansion_frames is not None:
            end_expansion, method = min(contact + expansion_frames, last), "contact + expansion_frames"
        else:
            end_expansion, method = last, "no end (all early)"
        if not len(peaks):
            print(f"No maximum of the cross-sectional area after contact (frame index {contact}), the fluid is still "
                  f"spreading at the last frame; end of expansion at frame index {end_expansion} ({method})")

        weights = np.where(np.arange(len(areas)) <= end_expansion, early_weight, late_weight)
        return weights, areas, end_expansion, contact, method

    def compute_scaling(self):
        """Set the scale that puts the farthest surface point from its frame's centroid, over all frames, at
        norm_radius. norm_radius < 1 leaves a band of air inside the unit domain, so the decoder learns where the fluid
        ends."""
        max_radius = 0.0
        for frame, path_to_frame in self.frames.items():
            V, F, _ = self.load_mesh(path_to_frame)
            radius = np.linalg.norm(V - self.frame_center(frame, V, F), axis=1).max()
            max_radius = max(max_radius, radius)

        self.scale = self.norm_radius / max_radius if max_radius > 0 else 1.0
    
    def set_geometry_weights(self, metadata, early_weight, late_weight, expansion_frames=None):
        """Compute the geometry weights (see geometry_weights) and store them in a simulation's metadata, in place:
        contact, end of expansion, how it was found and the settings in "collision", the cross-sectional area and
        w_geometry per frame in "frames". Used by write_metadata, and to update the weights of existing metadata
        without resampling.

        Inputs:
            metadata (dict): metadata with "collision" (with "axis") and "frames"
            early_weight, late_weight (float): w_geometry up to and after the end of expansion
            expansion_frames (int or None): see geometry_weights
        """
        collision = metadata["collision"]
        w_geometry, areas, end_expansion, contact, method = self.geometry_weights(
            np.asarray(collision["axis"]), early_weight, late_weight, expansion_frames)
        collision.update(contact=int(contact), end_expansion=int(end_expansion), end_expansion_method=method,
                         expansion_frames=expansion_frames, early_weight=early_weight, late_weight=late_weight)
        metadata["frames"].update(cross_section_area=areas.tolist(), w_geometry=w_geometry.tolist())

    def write_metadata(self, json_path, sim_id, setup, early_weight, late_weight, sampling=None, expansion_frames=None):
        """Write the simulation's metadata JSON: collision parameters, normalization, sampling settings, and per-frame
        volume, centre of mass drift, cross-section area and w_geometry.

        Inputs:
            json_path (str): output JSON file
            sim_id (str): simulation ID
            setup (dict): simulation setup
            early_weight (float): w_geometry up to the end of expansion
            late_weight (float): w_geometry after it
            sampling (dict or None): SDF sampling settings, stored so later sessions can check the processed data
                matches their config
            expansion_frames (int or None): see geometry_weights
        Outputs:
            metadata (dict): the written metadata
        """
        if self.scale is None:
            self.compute_scaling()

        collision = self.collision_parameters(setup)

        # VOLUME AND CENTRE OF MASS PER FRAME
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

        # METADATA AND GEOMETRY WEIGHTS
        metadata = {
            "sim_id": sim_id,
            "manual": setup.get("manual", {}),
            "setup": {k: v for k, v in setup.items() if k != "manual"},
            "collision": collision,
            "normalization": {
                "scale": float(self.scale),
                "norm_radius": float(self.norm_radius)
            },
            "sampling": sampling or {},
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
            }
        }
        self.set_geometry_weights(metadata, early_weight, late_weight, expansion_frames)

        # WRITE
        json_path = Path(json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(metadata, f, indent=2)
        return metadata

    def get_frame_mesh(self, frame):
        """Normalized mesh of a frame: centred on its centroid and scaled.

        Inputs:
            frame (int): frame number
        Outputs:
            V (np.ndarray): vertices, (V, 3)
            F (np.ndarray): faces, (F, 3)
            name (str): file name without extension
        """
        if self.scale is None:
            self.compute_scaling()
        V, F, name = self.load_mesh(self.frames[frame])
        return (V - self.frame_center(frame, V, F)) * self.scale, F, name
