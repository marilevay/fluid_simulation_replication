"""The latent space of a trained run (notebook section 5): a PCA of the buffer, and the learned potential V and the
stability of the dynamics along the trajectories. Their figures are in plots.py."""
import numpy as np
import pandas as pd
import torch as tc


class PCA:
    def __init__(self, latent_vectors, k=2, standardize=True, eps=1e-8):
        X = np.array(latent_vectors, dtype=float)
        if X.shape[0] <= k:
            raise ValueError("Number of latent vectors must be greater than the number of principal components (k).")

        self.k = k
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0, ddof=1) + eps if standardize else np.ones(X.shape[1])
        Xs = (X - self.mean) / (self.std)

        # singular value decomposition of the centred (and, if standardize, scaled) data: Xs = U @ diag(S) @ Vt
        _, S, Vt = np.linalg.svd(Xs, full_matrices=False)
        self.eigenvalues = S ** 2 / (X.shape[0] - 1)
        self.explained_variance = self.eigenvalues / self.eigenvalues.sum()
        self.components = Vt[:k].T

        self.total_explained_variance = self.explained_variance[:k].sum()
        self.reduced_data = Xs @ self.components

    def transform(self, Z):
        """Project latent vectors onto the k principal components.
        Inputs:
            Z (np.ndarray): latent vectors, (n, dim)
        Outputs:
            np.ndarray: projections, (n, k)
        """
        return ((np.asarray(Z) - self.mean) / self.std) @ self.components

    def inverse_transform(self, Y):
        """Map projections back to the latent space."""
        return (np.asarray(Y) @ self.components.T) * self.std + self.mean

def latent_geometry(dhnode, z_buffer, t_steady, n_sampled=32, seed=0):
    """The paper's latent space figures (Sec. 5.1), and a summary table:
      - Fig. 6, the reduced phase portrait: the training simulations rolled out from z0 until t_steady, and "grey
        trajectories ... uniformly sampled from the latent spaces to illustrate the Hamiltonian structure". The paper
        does not say over which region; here z0 is drawn uniformly from the box that the buffer spans in each dimension
        of q and of p
      - the figure next to "90% with less than 5 components": the cumulative explained variance ratio of q and of p
        against the number of principal components
      - the summary adds the curvature of V at the rest state q = 0, for the paper's "the energy function naturally
        learns to be convex around an equilibrium point", and whether the rollouts come to rest by t_steady
    The latent dimensions are not standardized, since the dynamics act on the raw coordinates.

    Inputs:
        n_sampled (int): sampled trajectories for the phase portrait
        seed (int): seed of the sampled initial states
    Outputs:
        result (dict): PCAs of q and p, the buffer, the rollouts from z0 until t_steady, the sampled trajectories, the
            cumulative explained variances, and "summary" (pandas.Series)
    """
    n_sims, n_frames, two_d = z_buffer.shape
    d, device = two_d // 2, z_buffer.device
    # PCA OF THE BUFFER
    Z_buffer = z_buffer.cpu().numpy()
    pca_q = PCA(Z_buffer[..., :d].reshape(-1, d), k=1, standardize=False)
    pca_p = PCA(Z_buffer[..., d:].reshape(-1, d), k=1, standardize=False)
    rest = dhnode.stiffness_metrics(tc.zeros(1, d, device=device))

    # ROLLOUTS FROM z0
    t_long = tc.arange(0, t_steady + 1, dtype=tc.float32, device=device).expand(n_sims, -1)
    z_long = dhnode.rollout(z_buffer[:, 0], t_long)
    q_long, p_long = z_long.chunk(2, dim=-1)
    distance = (q_long - q_long[:, :1]).norm(dim=-1).cpu().numpy()
    settles = [int(np.argmax(dist >= 0.95 * dist[-1])) for dist in distance]

    # SAMPLED TRAJECTORIES
    # initial states drawn uniformly over the region the buffer spans
    flat = z_buffer.reshape(-1, two_d)
    lo_z, hi_z = flat.min(0).values, flat.max(0).values
    generator = tc.Generator(device="cpu").manual_seed(seed)
    z_sampled0 = lo_z + (hi_z - lo_z) * tc.rand(n_sampled, two_d, generator=generator).to(device)
    z_sampled = dhnode.rollout(z_sampled0, t_long[:1].expand(n_sampled, -1))

    cumulative_q, cumulative_p = np.cumsum(pca_q.explained_variance), np.cumsum(pca_p.explained_variance)
    summary = pd.Series({
        "total variance of q over the buffer": pca_q.eigenvalues.sum(),
        "share of PC1 of q": pca_q.explained_variance[0],
        "share of PC1 of p": pca_p.explained_variance[0],
        "components for 90% of the variance of q (paper: < 5)": int(np.searchsorted(cumulative_q, 0.9) + 1),
        "components for 90% of the variance of p (paper: < 5)": int(np.searchsorted(cumulative_p, 0.9) + 1),
        "components for 99% of the variance of q": int(np.searchsorted(cumulative_q, 0.99) + 1),
        "rest state q = 0: negative Hessian eigenvalues (paper: none, V convex)": f"{int((rest['hessian_eigenvalues'][0] < 0).sum())} of {d}",
        "rest state q = 0: growth rate (1/frame)": float(rest["growth_rate"][0]),
        "|q| at t_steady (median)": float(np.median(q_long[:, -1].norm(dim=-1).cpu().numpy())),
        "|p| at t_steady (median)": float(np.median(p_long[:, -1].norm(dim=-1).cpu().numpy())),
        "rollout reaches 95% of its final distance from z0 at frame (median)": float(np.median(settles)),
    })
    return {"pca_q": pca_q, "pca_p": pca_p, "Z_buffer": Z_buffer, "Z_long": z_long.cpu().numpy(),
            "Z_sampled": z_sampled.cpu().numpy(), "cumulative_q": cumulative_q, "cumulative_p": cumulative_p,
            "summary": summary}
