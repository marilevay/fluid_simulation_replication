# Dataset

## Simulations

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

The paper trains on 51 simulations of about 500 frames each, so this dataset is much smaller: about 6% of the paper's training frames. With 6 training simulations, novel simulations sampled from the convex hull of z0 lie close to the training set. Generalization to unseen simulations is tested with leave-one-simulation-out cross-validation instead (one fold per simulation, trained on the other five).

## Blender setup

- Domain: Mantaflow liquid domain, 250 × 250 × 150 (Item → Dimensions in the N panel, with scale applied), Resolution Divisions 125.
- Droplets: two UV spheres as Flow objects with Geometry behavior and Initial Velocity enabled.
- Scene gravity set to zero; viscosity base 1.0, exponent 6; surface tension 0.
- Mesh cache exported as `.obj`, frames 1 to 250.

## setup.json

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

## Where the dataset lives

The dataset is about 3.9 GB, so it is **not in the repository**. It lives in a shared Google Drive folder, `IL181-NIRFS`:

```
IL181-NIRFS/
├── src/nirfs/                     the code, with its subfolders and their __init__.py files
├── nirfs_dataset.zip              data/raw/sim_00X/{setup.json, mesh/}
├── nirfs_processed.zip            data/processed/ (metadata and SDF samples, created by the first run)
├── nirfs_processed_rXXX_<region>.zip   the same for other preprocessing settings (norm_radius, outside_region)
├── figures/                       figures that belong to no single run: SDF point clouds, compute across runs,
│                                  experiments/experiment_N.html
└── runs/
    ├── <run_name>/
    │   ├── checkpoint_latest.pt   networks, buffer, loss and diagnostics histories (checkpoint_best.pt if chosen)
    │   ├── config.json            the run's settings
    │   ├── profile/               profile.html (training), generation.html, and the records they are built from
    │   └── figures/               evaluation figures (PNG), 3D views (HTML) and decoded meshes (.npz)
    ├── <run_name>_loo_<sim>/      one cross-validation fold per held-out simulation
    └── <run_name>_loo_overview.html
```

Every processed archive is named after its preprocessing settings, so differently preprocessed data never overwrite each other; a run's config selects its archive.

Only the meshes and `setup.json` of each simulation are included. The Mantaflow `cache/` folders (OpenVDB and `.uni` files) are never read, so they are not shared.

The data is kept as zip archives because Colab reads thousands of small files from Drive slowly. At the start of each session, the notebooks extract the archives to the Colab machine's local disk (`/content/data/`) and work from there. Checkpoints and configs are written directly to `runs/` on Drive, so they survive a disconnect.

The processed archives, `figures/` and `runs/` are outputs and can always be regenerated from `nirfs_dataset.zip`.

## Contents of nirfs_processed.zip

```
data/processed/
├── sim_00X_metadata.json                         per simulation
├── sim_00X_fluid_mesh_NNNN_sampled_points.npy    per frame, (n_samples, 3) float32
└── sim_00X_fluid_mesh_NNNN_signed_distances.npy  per frame, (n_samples,) float32
```

- **SDF samples**: points in the normalized unit sphere and their signed distance to the mesh (negative inside). Half are inside the fluid, half outside (in the unit ball, or in the cube with `outside_region="cube"`).
- **Metadata**: collision parameters derived from `setup.json` (axis, relative speed, impact offset, contact frame, end of radial expansion), the normalization (per-frame centre, shared scale), and per-frame volume, volume drift (%), centre of mass, cross-sectional area and geometry weight. Volumes and centres of mass are in Blender units; areas are in normalized units.

No figures are stored; the notebooks plot them from the metadata.
