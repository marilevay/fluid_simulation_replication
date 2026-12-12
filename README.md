# NIRFS replication: binary droplet collision

A replication of **Neural Implicit Reduced Fluid Simulation** (Tao, Puhachov, Nowrouzezahrai, Kry, SIGGRAPH Asia 2024) for the binary droplet collision scenario. Ground truth is simulated with Blender **Mantaflow** instead of the FLIP Fluids add-on used in the paper.

NIRFS learns two networks jointly from a set of simulations:

- an **INR decoder** `D(q, x)` that maps a latent geometry vector `q` and a point `x` to a signed distance, so every frame is an implicit surface;
- a **latent damped Hamiltonian neural ODE** (DHNODE) that evolves the latent state `z = (q, p)` in time.

A new simulation is then an ODE solve in a 64-dimensional latent space followed by marching cubes, instead of a full fluid solve.

## Repository layout

```
IL181_Project/
├── src/nirfs/
│   ├── config.py           default settings, run paths, config.json I/O
│   ├── trainer.py          joint training with the latent buffer, curriculum, checkpoints
│   ├── storage.py          archives on Drive, loading a trained run
│   ├── profiler.py         training and generation cost
│   ├── architectures/
│   │   ├── inr.py          INR decoder (8 layers, 256 neurons, tanh), decoding to SDF grids and meshes
│   │   └── dhnode.py       DHNODE: potential V(q) 2×128 tanh, diagonal mass m and damping γ, Tsit5 via torchode
│   ├── preprocessing/
│   │   ├── meshes.py       MeshLoader: normalization, volume, centroid, geometry weights, metadata
│   │   ├── sampling.py     SampleProcessor: SDF samples per frame
│   │   └── datasets.py     SDFDataset, SegmentDataset
│   ├── evaluation/
│   │   ├── plots.py        every evaluation figure: losses, consistency, reconstruction, latent space, PCA
│   │   ├── math_checks.py  derivatives, integrator convergence, energy balance, buffer consistency
│   │   ├── latent_space.py PCA, learned potential and stability along the trajectories
│   │   └── validation.py   reconstruction quality, leave-one-out cross-validation, run comparison
│   └── simulation/
│       ├── generator.py    SimulationGenerator: new z0 from the convex hull, rollout, decoding
│       └── visualize.py    polyscope viewers for trajectories and SDF samples
├── notebooks/
│   ├── train.ipynb     data preparation and training (Colab GPU)
│   ├── evaluate.ipynb  accuracy of a run: losses, consistency checks, reconstruction quality, cross-validation, latent dynamics
│   ├── profile.ipynb   cost of a run: training time and memory, new z0 and generation speed (Colab GPU)
│   └── view.ipynb      SDF samples, decoded buffer and rollout, novel simulations in 3D (plotly on Colab, polyscope locally)
├── data/               not versioned, see "Dataset"
│   ├── raw/sim_00X/    mesh/*.obj and setup.json per simulation
│   └── processed/      metadata and SDF samples, created by train.ipynb
└── runs/<run_name>/    checkpoint_latest.pt, config.json, training_loss_history.json
```

## Dataset

### Simulations

Six Mantaflow simulations of two droplets colliding in zero gravity, 250 frames each. All of them use the same two droplets, a large one (r1 = 0.25 m) and a small one (r2 = 0.15 m), so the total volume is the same in every simulation: 4/3·π·(r1³ + r2³) ≈ 0.080 m³. The droplets move towards each other with equal and opposite velocities, all in the xz plane (y = 0).

Initial conditions from each `setup.json` (Blender world units, m and m/s):

| Simulation | x1 (large droplet) | v1 | x2 (small droplet) | v2 | 
|---|---|---|---|---|
| sim_001 | (−0.2, 0, 0.1) | (0.20, 0, −0.15) | (0.2, 0, −0.2) | (−0.20, 0, 0.15) |
| sim_002 | (−0.2, 0, 0.1) | (0.25, 0, −0.20) | (0.2, 0, −0.2) | (−0.25, 0, 0.20) |
| sim_003 | (−0.2, 0, 0.1) | (0.30, 0, −0.25) | (0.2, 0, −0.2) | (−0.30, 0, 0.25) | 
| sim_004 | (−0.3, 0, 0) | (0.20, 0, 0) | (0.3, 0, 0) | (−0.20, 0, 0) |
| sim_005 | (−0.3, 0, 0) | (0.25, 0, 0) | (0.3, 0, 0) | (−0.25, 0, 0) |
| sim_006 | (−0.3, 0, 0) | (0.30, 0, 0) | (0.3, 0, 0) | (−0.30, 0, 0) | 

Collision quantities derived from these values (the same ones `MeshLoader.collision_parameters` stores in the metadata):

| Simulation | Collision | Collision axis (angle below x) | Relative speed | Impact offset | Gap at frame 1 | Time to contact | Centre-of-mass velocity |
|---|---|---|---|---|---|---|---|
| sim_001 | diagonal, head-on | 36.9° | 0.50 | 0.00 | 0.1 m | 0.20 s | (0.13, 0, −0.10) |
| sim_002 | diagonal, slightly off-centre | 38.7° | 0.64 | 0.04 | 0.1 m | 0.16 s | (0.16, 0, −0.13) |
| sim_003 | diagonal, slightly off-centre | 39.8° | 0.78 | 0.06 | 0.1 m | 0.13 s | (0.19, 0, −0.16) |
| sim_004 | along x, head-on | 0° | 0.40 | 0.00 | 0.2 m | 0.50 s | (0.13, 0, 0) |
| sim_005 | along x, head-on | 0° | 0.50 | 0.00 | 0.2 m | 0.40 s | (0.16, 0, 0) |
| sim_006 | along x, head-on | 0° | 0.60 | 0.00 | 0.2 m | 0.33 s | (0.19, 0, 0) |

- **Collision axis**: direction of the relative velocity v1 − v2. In the diagonal simulations the line between the droplet centres is at 36.9° below the x axis; only in sim_001 does the velocity point exactly along it.
- **Impact offset**: distance between the droplet centres perpendicular to the collision axis, divided by r1 + r2. 0 is a head-on collision. sim_002 and sim_003 increase the velocity faster in z than in x, so they become slightly off-centre.
- **Gap and time to contact**: distance between the droplet surfaces at frame 1, and the time it takes to close it at the relative speed.
- **Centre-of-mass velocity**: (r1³ v1 + r2³ v2) / (r1³ + r2³). The velocities are equal and opposite, but the large droplet has about 4.6 times the volume of the small one, so the merged droplet keeps moving in the direction of v1. The total momentum is conserved, so the centre of mass moves on a straight line at this constant velocity.

The speeds form two families of three: three diagonal collisions and three collisions along x. All six simulations are used for training.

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

The dataset is about 3.9 GB, so it is **not in the repository**. It lives in a shared Google Drive folder, `IL181-NIRFS`:

```
IL181-NIRFS/
├── src/nirfs/                the code, with its subfolders and their __init__.py files
├── nirfs_dataset.zip        data/raw/sim_00X/{setup.json, mesh/}
├── nirfs_processed.zip      data/processed/ (metadata and SDF samples, created by the first run)
└── runs/<run_name>/         checkpoints and config.json of each run
```

Only the meshes and `setup.json` of each simulation are included. The Mantaflow `cache/` folders (OpenVDB and `.uni` files) are never read, so they are not shared.

The data is kept as zip archives because Colab reads thousands of small files from Drive slowly. At the start of each session, the notebooks extract the archives to the Colab machine's local disk (`/content/data/`) and work from there. Checkpoints and configs are written directly to `runs/` on Drive, so they survive a disconnect.

`nirfs_processed.zip` and `runs/` are outputs and can always be regenerated from `nirfs_dataset.zip`.

### Contents of nirfs_processed.zip

```
data/processed/
├── sim_00X_metadata.json                         per simulation
├── sim_00X_fluid_mesh_NNNN_sampled_points.npy    per frame, (n_samples, 3) float32
└── sim_00X_fluid_mesh_NNNN_signed_distances.npy  per frame, (n_samples,) float32
```

- **SDF samples**: points in the normalized unit sphere and their signed distance to the mesh (negative inside). Half are inside the fluid, half outside.
- **Metadata**: collision parameters derived from `setup.json` (axis, relative speed, impact offset, end of radial expansion), the normalization (centre, shared scale), and per-frame volume, volume drift (%), centre of mass, cross-sectional area and geometry weight. Volumes and centres of mass are in Blender units; areas are in normalized units.

No figures are stored; the notebooks plot them from the metadata.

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
%pip install torchode libigl scikit-image
```

The notebooks find the project root themselves: on Colab they mount Drive and use `MyDrive/IL181-NIRFS`; locally they use the folder above `notebooks/`.

**From VS Code (Colab extension)**

1. Install the Google Colab extension and open a notebook from this repository.
2. **Select Kernel → Colab → New Colab Server**, sign in with Google, and pick a GPU (T4, L4 or A100).
3. Run the cells. `drive.mount` asks for Drive access in the browser the first time.

The notebook files stay local, but the code is imported from `src/` in the Drive folder. After editing a file in `src/nirfs/`, upload it to the same place on Drive and choose **Restart** on the kernel; otherwise the runtime keeps the old version. Progress bars print as plain text rather than as widgets.

**From the browser (colab.research.google.com)**

1. **File → Upload notebook**, and choose a notebook from `notebooks/`.
2. **Runtime → Change runtime type → GPU**.
3. **Runtime → Run all**, and allow Drive access when asked.

In `view.ipynb`, set `pio.renderers.default = "colab"` in the first cell so that the plotly figures render.

In both cases, the extracted dataset lives in `/content`. **Restart session** keeps it. **Disconnect and delete runtime** removes it, so the next session extracts the zips from Drive again, which takes a few minutes. Checkpoints in `runs/` are on Drive and are kept either way.

## Running

### 1. Add the shared folder to your Drive

Open the shared `IL181-NIRFS` folder in Google Drive and choose **Organize → Add shortcut → My Drive**. The notebooks mount Drive and look for the project at `MyDrive/IL181-NIRFS`; a folder that only appears under "Shared with me" is not visible at that path.

Training writes checkpoints to `runs/`, so you need **edit access** to the shared folder. With view access only, make a copy of the folder in your own Drive instead.

After the dataset is extracted, check that every simulation has 250 meshes:

```python
for sim in sorted(RAW.iterdir()):
    print(sim.name, len(list((sim / "mesh").glob("*.obj"))), (sim / "setup.json").exists())
```

### 2. Smoke run

In `train.ipynb`, the config cell is set to a short run on two simulations:

```python
CONFIG = make_config(run_name="smoke_5", sim_ids=["sim_001"])
```

Run all cells on a GPU runtime. This checks every stage: extracting the dataset, metadata and geometry weights, SDF sampling, five epochs of training, checkpointing. It produces `runs/smoke_5/` and `nirfs_processed.zip` on Drive. The SDF samples are reused by later runs, so keep the sampling settings the same in both.

### 3. Full run

```python
CONFIG = make_config(epochs=500)
```

All settings default to `DEFAULT_CONFIG` in `src/nirfs/config.py`; `make_config` rejects unknown keys. Training stops early when the relative rollout error falls below `tolerance`.

The full run samples the four simulations the smoke run did not, and writes `nirfs_processed.zip` again so it contains all six. Later sessions extract it and skip the sampling.

Colab sessions disconnect. Checkpoints are written to Drive every `checkpoint_every` epochs and at the end of training, together with the loss histories. Running the training cell again resumes from the last checkpoint.

### 4. Evaluation

Set `RUN_NAME` in `evaluate.ipynb` and run it to check whether the run reproduces its simulations. Then set the same `RUN_NAME` in `profile.ipynb` for its cost: the training time and memory, and the speed of generating simulations, which also saves the new z0 that `view.ipynb` rolls out. Both read from the same shared folder:

- `runs/<run_name>/` (checkpoint and `config.json`),
- the metadata in `nirfs_processed.zip` (ground-truth volume and centre of mass),
- the meshes in `nirfs_dataset.zip` (ground-truth overlay in the viewer).

On Colab, all plots run and the polyscope viewers are skipped, since they need a local display. To use the viewers, run the notebook on a local kernel.

## Method notes

| | Paper | This replication |
|---|---|---|
| Solver | FLIP Fluids | Mantaflow |
| Training data | 51 simulations, ~500 frames | 6 simulations, 250 frames (the smoke run uses 2) |
| SDF samples per mesh | 250k inside, 250k outside | `n_samples` = 10k: 5k uniform inside the mesh, 5k uniform outside it in the unit ball |
| INR | 8 layers, 256 neurons, tanh | same |
| Energy function | 2 layers, 128 neurons, tanh | same |
| Latent dimension | 32 (z has 64) | same |
| Point sampling weight | (\|s\|+1)^-10 | same |
| Geometry weight | 5 until the end of radial expansion, then 1 | same; the end of radial expansion is the first local maximum of the cross-sectional area orthogonal to the collision axis |
| Loss | L_SDF + λ L_ODE + L_steady, λ from 2 to 2000 | same, with segment length doubling every 10 epochs |
| Steady state | t_steady = 1200, N = 10, Δt = 10 | 11 frames from 1200 to 1300, Δt = 10 |
| ODE solver | Tsit5, adaptive | Tsit5 with a PID controller (torchode) |

Normalization: every simulation is centred on its frame-0 volume centroid and scaled by one **shared** factor (the smallest per-simulation scale), so all frames fit the unit sphere and sizes stay comparable across simulations.

## Evaluation

The paper has no validation set. NIRFS is evaluated through physical consistency and the structure of the latent space:

- **Training curves**: SDF, ODE and steady-state losses, and the relative rollout error (mean squared error between the ODE rollout from z0 and the latent buffer, divided by the buffer variance).
- **Rollout vs. buffer**: per-frame error for each training simulation.
- **Phase portraits**: first principal component of q against that of p, with the PCAs fitted on the buffer.
- **Reconstruction vs. ground truth**: volume drift relative to the ground-truth initial volume, and centre-of-mass error.
- **Novel simulations**: z0 sampled from the convex hull of the 2D PCA of the training z0, rolled out to 1.5× the training length; volume drift and centre-of-mass drift relative to their own first frame.
- (TODO) **Hessian of V at q = 0**: positive eigenvalues mean the learned energy is convex around the equilibrium.
- (TODO) **Timing**: ODE solve, SDF evaluation and marching cubes, compared with the Mantaflow bake time.

## Reference

Yuanyuan Tao, Ivan Puhachov, Derek Nowrouzezahrai, Paul Kry. *Neural Implicit Reduced Fluid Simulation.* SIGGRAPH Asia 2024 Conference Papers.
