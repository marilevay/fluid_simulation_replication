"""INR decoder D(q, x) of NIRFS, and helpers that decode latent geometries into signed distances and meshes."""
import numpy as np
import torch as tc
import torch.nn as nn


class INR(nn.Module):
    """Decoder D(q, x) of signed distances. NIRFS (Sec. 5), binary droplet collisions: "eight fully connected layers",
    "256 neurons for each layer and uses tanh activation. The latent space has 32 dimensions." These are the defaults
    (config inr_width, inr_depth).

    Not specified for droplets: how q and x enter (the crown splash decoder concatenates the input at a middle layer).
    Here [q, x] is concatenated once at the input, as in DeepSDF's first layer. Fourier features (Sec. 3.1) are used
    only for the crown splash, so x enters as raw coordinates and the input has latent_dim + 3 dimensions."""

    def __init__(self, latent_dim=32, width=256, depth=8):
        """
        Inputs:
            latent_dim (int): dimensions of the latent geometry vector q
            width (int): neurons in each hidden layer
            depth (int): fully connected layers, output layer included; named fc1 to fc{depth} so checkpoints of the
                original eight-layer decoder load unchanged
        """
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be at least 2: an input and an output layer")
        self.depth = depth
        sizes = [latent_dim + 3] + [width] * (depth - 1) + [1]
        for i in range(depth):
            setattr(self, f"fc{i + 1}", nn.Linear(sizes[i], sizes[i + 1]))
        self.tanh = nn.Tanh()

    def forward(self, q, x):
        """Signed distance D(q, x) for each pair of latent geometry q and query point x.

        Inputs:
            q (tc.Tensor): latent geometries, (..., latent_dim)
            x (tc.Tensor): query points, (..., 3)
        Outputs:
            tc.Tensor: predicted signed distances, (...)
        """
        h = tc.cat([q, x], dim=-1)
        for i in range(1, self.depth):
            h = self.tanh(getattr(self, f"fc{i}")(h))
        return getattr(self, f"fc{self.depth}")(h).squeeze(-1)

    def loss_SDF(self, pred, target, w_geometry = 1.0):
        """L_SDF: mean squared error between predicted and ground-truth signed distances, weighted by w_geometry.

        Inputs:
            pred (tc.Tensor): predicted signed distances, (batch_size,)
            target (tc.Tensor): ground-truth signed distances, (batch_size,)
            w_geometry (float or tc.Tensor): geometry weight (Sec. 4.3), broadcast against pred
        Outputs:
            tc.Tensor: scalar loss
        """
        return ((w_geometry * (pred - target)** 2) ).mean()


def clip_to_unit_ball(sdf, points, radius=1.0):
    """Intersect a decoded SDF with a ball, max(sdf, |x| - radius), before mesh extraction only. The decoder was never
    trained outside the unit ball and can predict spurious fluid there; this treats it as air and closes the surface.

    Inputs:
        sdf (tc.Tensor): decoded signed distances at points, shape (N,) or (N, 1)
        points (tc.Tensor): the points, shape (N, 3)
        radius (float): radius of the trained domain
    Outputs:
        tc.Tensor: clipped signed distances, shape (N,)
    """
    return tc.maximum(sdf.reshape(-1), points.norm(dim=-1) - radius)


def decode_points(inr, q, x, chunk=25):
    """Decoded signed distances (T, P) of latent geometries q (T, d) at points x (T, P, 3), in chunks of frames."""
    out = []
    for i in range(0, len(q), chunk):
        qi, xi = q[i:i + chunk], x[i:i + chunk]
        out.append(inr(qi[:, None, :].expand(-1, xi.shape[1], -1), xi))
    return tc.cat(out)


def unit_grid(grid_res, device):
    """Points of a regular grid over [-1, 1]^3, (grid_res^3, 3), in the order decode_grid reshapes them."""
    lin = tc.linspace(-1, 1, grid_res, device=device)
    return tc.stack(tc.meshgrid(lin, lin, lin, indexing="ij"), dim=-1).reshape(-1, 3)


def decode_grid(inr, q, grid, chunk=262_144):
    """Decoded signed distances of one latent geometry q (d,) on a unit_grid, clipped to the unit ball (see
    clip_to_unit_ball), as a (res, res, res) numpy array."""
    res = round(len(grid) ** (1 / 3))
    with tc.no_grad():
        sdf = tc.cat([inr(q.expand(len(g), -1), g) for g in grid.split(chunk)])
    return clip_to_unit_ball(sdf, grid).reshape(res, res, res).cpu().numpy()


def extract_mesh(sdf):
    """Marching cubes on a decoded grid over [-1, 1]^3, with faces oriented outwards.

    Outputs:
        (verts, faces), or None when the grid has no surface
    """
    from skimage.measure import marching_cubes
    from src.nirfs.preprocessing.meshes import MeshLoader
    if sdf.min() > 0 or sdf.max() < 0:
        return None
    spacing = 2.0 / (sdf.shape[0] - 1)
    verts, faces, _, _ = marching_cubes(sdf, level=0.0, spacing=(spacing,) * 3)
    verts = verts - 1.0
    if MeshLoader.mesh_volume(verts, faces) < 0:
        faces = np.ascontiguousarray(faces[:, ::-1])
    return verts, faces
