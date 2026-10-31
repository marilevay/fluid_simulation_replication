# NIRFS replication: binary droplet collision

A replication of **Neural Implicit Reduced Fluid Simulation** (Tao, Puhachov, Nowrouzezahrai, Kry, SIGGRAPH Asia 2024) for the binary droplet collision scenario. Ground truth is simulated with Blender **Mantaflow** instead of the FLIP Fluids add-on used in the paper.

NIRFS learns two networks jointly from a set of simulations:

- an **INR decoder** `D(q, x)` that maps a latent geometry vector `q` and a point `x` to a signed distance, so every frame is an implicit surface;
- a **latent damped Hamiltonian neural ODE** (DHNODE) that evolves the latent state `z = (q, p)` in time.

A new simulation is then an ODE solve in a 64-dimensional latent space followed by marching cubes, instead of a full fluid solve, which is the main contribution of the publication. 

## Repository layout

```
IL181_Project/
├── src/nirfs/
│   ├── config.py      default settings, run paths, train/held-out split, config.json I/O
│   ├── data.py        MeshLoader (normalization, volume, COM, geometry weights, metadata),
│   │                  SampleProcessor (SDF samples), SDFDataset, SegmentDataset
│   ├── inr.py         INR decoder: 8 fully connected layers, 256 neurons, tanh
│   ├── dhnode.py      DHNODE: energy MLP 2×128 tanh, diagonal mass and damping, Tsit5 via torchode
│   ├── trainer.py     joint training with the latent buffer, curriculum, checkpoints
│   ├── analysis.py    PCA, SimulationGenerator (novel z0 from the convex hull, rollout, decoding)
│   └── visualize.py   polyscope viewers for trajectories and SDF samples
├── notebooks/
│   ├── train.ipynb     data preparation and training (Colab GPU)
│   └── evaluate.ipynb  evaluation and visualization (local, or Colab without polyscope)
├── data/               not versioned, see "Dataset"
│   ├── raw/sim_00X/    mesh/*.obj and setup.json per simulation
│   └── processed/      metadata and SDF samples, created by train.ipynb
└── runs/<run_name>/    checkpoint_latest.pt, config.json, training_loss_history.json
```

## Dataset

### Simulations

Six Mantaflow simulations of two droplets colliding in zero gravity, 250 frames each:

| Simulation | Collision | Speed per droplet (m/s) | Split |
|---|---|---|---|
| sim_001 | diagonal | 0.25 | train |
| sim_002 | diagonal | 0.32 | held out |
| sim_003 | diagonal | 0.39 | train |
| sim_004 | head-on along x | 0.20 | train |
| sim_005 | head-on along x | 0.25 | held out |
| sim_006 | head-on along x | 0.30 | train |

The radii are the same in all simulations (r1 = 0.25 m, r2 = 0.15 m), so the total volume is constant. The held-out simulations are the middle speed of each collision type, which tests interpolation.

The paper trains on 51 simulations of about 500 frames each, so this dataset is much smaller. With 4 training simulations, novel simulations sampled from the convex hull of z0 lie close to the training set.

### Blender setup

- Domain: Mantaflow liquid domain, 250 × 250 × 150 (Item → Dimensions in the N panel, with scale applied), Resolution Divisions 125.
- Droplets: two UV spheres as Flow objects with Geometry behavior and Initial Velocity enabled.
- Scene gravity set to zero; viscosity base 1.0, exponent 6; surface tension 0.
- Mesh cache exported as `.obj`, frames 1 to 250.

### setup.json

Each simulation folder has a hand-written `setup.json` with the initial conditions in Blender world units:

```json
{
  "units": "Blender world coordinates, m and m/s",
  "r1": 0.250, "x1": [-0.2, 0.0, 0.1], "v1": [0.2, 0.0, -0.15],
  "r2": 0.150, "x2": [0.2, 0.0, -0.2], "v2": [-0.2, 0.0, 0.15],
  "resolution": 125, "frame_start": 1, "frame_end": 250,
  "gravity": [0.0, 0.0, 0.0],
  "viscosity_base": 1.0, "viscosity_exponent": 6, "surface_tension": 0.0,
  "manual": {"bake_seconds": 421, "hardware": "", "notes": ""}
}
```

`x1` and `x2` are the droplet centres, `r1` and `r2` the radii (sphere dimension / 2 after applying scale). `bake_seconds` is the Mantaflow bake time used for the speedup comparison.

### Where the dataset lives

The dataset is about 9 GB with the Mantaflow cache and 3.9 GB without it, so it is **not in the repository**. Only the meshes and `setup.json` are used; the `cache/` folders (OpenVDB and `.uni` files) are never read.

The canonical copy is a single archive of the meshes and setup files, extracted to `data/raw/`:

```bash
zip -r nirfs_dataset.zip data/raw/*/setup.json data/raw/*/mesh
```

- **For training on Colab**, the archive is extracted on Google Drive under `MyDrive/IL181-NIRFS/`, next to `src/`, so the Drive folder has the same layout as the repository.
- **For local evaluation**, the same archive is extracted into the local project folder.

Keeping one archive means the local copy and the Drive copy cannot drift apart. For a public release, the archive belongs on a host with a persistent identifier (for example Zenodo), linked from here.

`data/processed/` and `runs/` are outputs and can always be regenerated from `data/raw/`.

## Environment

The code depends on:

| Package | Used for |
|---|---|
| `torch` | INR, DHNODE, training |
| `torchode` | adaptive Tsit5 ODE solver |
| `numpy`, `scipy` | geometry, PCA, convex hull |
| `libigl` | mesh loading, signed distances |
| `scikit-image` | marching cubes |
| `polyscope` | 3D viewers (local only) |
| `matplotlib`, `tqdm` | plots, progress bars |

### Local (evaluation and polyscope)

Python 3.10 or later is required.

```bash
conda create --name nirfs python=3.11
conda activate nirfs
python -m pip install torch torchode numpy scipy libigl scikit-image polyscope matplotlib tqdm
```

In VS Code, select the `nirfs` environment as the notebook kernel.

### Colab (training)

The notebooks can run on a Colab GPU runtime from VS Code with the Colab extension, or in the browser. Colab already has `torch`, `numpy`, `scipy`, `matplotlib` and `tqdm`; the first notebook cell installs the rest:

```
%pip install torchode libigl polyscope scikit-image
```

The notebooks find the project root themselves: on Colab they mount Drive and use `MyDrive/IL181-NIRFS`; locally they use the folder above `notebooks/`.

## Running

### 1. Upload to Drive

```
MyDrive/IL181-NIRFS/
├── src/nirfs/*.py
└── data/raw/sim_00X/{setup.json, mesh/}
```

Check after mounting that every simulation has 250 meshes:

```python
for sim in sorted((BASE / "data/raw").iterdir()):
    print(sim.name, len(list((sim / "mesh").glob("*.obj"))), (sim / "setup.json").exists())
```

### 2. Smoke run

In `train.ipynb`, the config cell is set to a short run on two simulations:

```python
CONFIG = make_config(run_name="smoke", sim_ids=["sim_001", "sim_002"], held_out_ids=["sim_002"],
                     epochs=2, checkpoint_every=1)
```

Run all cells on a GPU runtime. This checks every stage: metadata and geometry weights, SDF sampling, two epochs of training, checkpointing. It produces `runs/smoke/`. The SDF samples it writes are reused by the full run, so keep the sampling settings the same in both.

### 3. Full run

```python
CONFIG = make_config(epochs=500)
```

All settings default to `DEFAULT_CONFIG` in `src/nirfs/config.py`; `make_config` rejects unknown keys. Training stops early when the relative rollout error falls below `tolerance`.

Colab sessions disconnect. Checkpoints are written to Drive every `checkpoint_every` epochs and at the end of training, together with the loss histories. Running the training cell again resumes from the last checkpoint.

### 4. Evaluation

Set `RUN_NAME` in `evaluate.ipynb` and run it. It needs only:

- `runs/<run_name>/` (checkpoint and `config.json`),
- `data/processed/sim_00X_metadata.json` (ground-truth volume and centre of mass),
- `data/raw/sim_00X/mesh/` (ground-truth overlay in the viewer).

To use the polyscope viewers, run it locally after downloading those files from Drive. On Colab the viewers are skipped and all plots still work.

## Method notes

| | Paper | This replication |
|---|---|---|
| Solver | FLIP Fluids | Mantaflow |
| Training data | 51 simulations, ~500 frames | 4 simulations, 250 frames |
| SDF samples per mesh | 250k inside, 250k outside | `n_samples` (default 100k, half inside) |
| INR | 8 layers, 256 neurons, tanh | same |
| Energy function | 2 layers, 128 neurons, tanh | same |
| Latent dimension | 32 (z has 64) | same |
| Point sampling weight | (\|s\|+1)^-10 | same |
| Geometry weight | 5 until the end of radial expansion, then 1 | same; the end of radial expansion is the first local maximum of the cross-sectional area orthogonal to the collision axis |
| Loss | L_SDF + λ L_ODE + L_steady, λ from 2 to 2000 | same, with segment length doubling every 10 epochs |
| Steady state | t_steady = 1200, N = 10, Δt = 10 | same |
| ODE solver | Tsit5, adaptive | Tsit5 with a PID controller (torchode) |

Normalization: every simulation is centred on its frame-0 volume centroid and scaled by one **shared** factor (the smallest per-simulation scale), so all frames fit the unit sphere and sizes stay comparable across simulations.

## Evaluation

The paper has no validation set. NIRFS is evaluated through physical consistency and the structure of the latent space:

- **Training curves**: SDF, ODE and steady-state losses, and the relative rollout error (mean squared error between the ODE rollout from z0 and the latent buffer, divided by the buffer variance).
- **Rollout vs. buffer**: per-frame error for each training simulation.
- **Phase portraits**: first principal component of q against that of p, with the PCAs fitted on the buffer.
- **Novel simulations**: z0 sampled from the convex hull of the 2D PCA of the training z0, rolled out to 1.5× the training length; volume drift and centre-of-mass drift relative to their own first frame.
- [TODO] **Hessian of V at q = 0**: positive eigenvalues mean the learned energy is convex around the equilibrium.
- [TODO] **Timing**: ODE solve, SDF evaluation and marching cubes, compared with the Mantaflow bake time.
- [TODO] **Reconstruction vs. ground truth**: volume drift relative to the ground-truth initial volume, and centre-of-mass error.

## Reference

Yuanyuan Tao, Ivan Puhachov, Derek Nowrouzezahrai, Paul Kry. *Neural Implicit Reduced Fluid Simulation.* SIGGRAPH Asia 2024 Conference Papers.
