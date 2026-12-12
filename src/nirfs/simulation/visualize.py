'''Polyscope viewers for decoded latent trajectories and SDF point clouds.'''
import polyscope as ps
import polyscope.imgui as psim
import numpy as np
from src.nirfs.preprocessing.meshes import MeshLoader

def visualize_trajectories(generator, trajectory, grid_res=128, ground_truth=None, n_training_frames=None):
        """Show the decoded meshes of a latent trajectory, with sliders for simulation and frame.
        Input:
            generator (SimulationGenerator): Provides decode
            trajectory (tc.Tensor): Latent states z = (q, p), (n_sims, n_steps, 2d)
            grid_res (int): Grid resolution for marching cubes
            ground_truth (object or None): Ground-truth mesh loader (frames, get_frame_mesh) to overlay
            n_training_frames (int or None): Frames past this are marked as extrapolation
        """
        d = trajectory.shape[-1] // 2
        n_sims, n_steps = trajectory.shape[:2]
        ground_truth_frames = list(ground_truth.frames) if ground_truth is not None else []
        state = dict(sim=0, frame=0, play=False, show_ground_truth=ground_truth is not None)
        cache = {}

        def draw():
            """Draw the current frame, and the ground truth if selected; decoded meshes are cached."""
            key = (state["sim"], state["frame"])
            if key not in cache:
                cache[key] = generator.decode(trajectory[state["sim"], state["frame"], :d], grid_res=grid_res)
            mesh = cache[key]
            if mesh is None:
                if ps.has_surface_mesh("nirfs"):
                    ps.remove_surface_mesh("nirfs")
            else:
                ps.register_surface_mesh("nirfs", *mesh, smooth_shade=True, color=(0.2, 0.5, 0.9))

            if ps.has_surface_mesh("ground_truth"):
                ps.remove_surface_mesh("ground_truth")

            if state["show_ground_truth"] and state["frame"] < len(ground_truth_frames):
                V, F, _ = ground_truth.get_frame_mesh(ground_truth_frames[state["frame"]])
                ps.register_surface_mesh("ground_truth", V, F, transparency=0.4, color=(0.7, 0.7, 0.7))

        def callback():
            """Polyscope UI callback: sliders, play and ground-truth toggles."""
            changed_sim, changed_frame, changed_ground_truth = False, False, False
            if n_sims > 1:
                changed_sim, state["sim"] = psim.SliderInt("Simulation", state["sim"], 0, n_sims - 1)
            changed_frame, state["frame"] = psim.SliderInt("Frame", state["frame"], 0, n_steps - 1)
            _, state["play"] = psim.Checkbox("play", state["play"])
            if ground_truth is not None:
                changed_ground_truth, state["show_ground_truth"] = psim.Checkbox("show ground truth", state["show_ground_truth"])
            if state["play"]:
                state["frame"] = (state["frame"] + 1) % n_steps
                changed_frame = True

            if changed_sim or changed_frame or changed_ground_truth:
                draw()

            mesh = cache.get((state["sim"], state["frame"]))
            psim.Text("no surface at this frame" if mesh is None else f"volume {MeshLoader.mesh_volume(*mesh):.4f}")
            if n_training_frames is not None and state["frame"] >= n_training_frames:
                psim.Text(f"beyond the training length (extrapolation)")
            
        ps.init()
        ps.set_up_dir("z_up")
        ps.remove_all_structures()
        draw()
        ps.set_user_callback(callback)
        ps.show()
        ps.clear_user_callback()


def visualize_point_cloud(points, distances, mesh_name="samples"):
    """Show SDF sample points coloured by signed distance, on a colour scale symmetric about 0.
    Input:
        points (np.ndarray): Sample positions, (N, 3)
        distances (np.ndarray): SDF values, (N,)
        mesh_name (str): Name of the point cloud in Polyscope
    """
    ps.init()
    ps.set_up_dir("z_up")
    ps.remove_all_structures()

    ps_cloud = ps.register_point_cloud(mesh_name, points, radius=0.005)
    limit = float(np.max(np.abs(distances)))
    ps_cloud.add_scalar_quantity("SDF Values", distances, cmap='coolwarm', vminmax=(-limit, limit), enabled=True)
    ps.show()