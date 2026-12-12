# NIRFS replication: binary droplet collision

A replication of **Neural Implicit Reduced Fluid Simulation** (Tao, Puhachov, Nowrouzezahrai, Kry, SIGGRAPH Asia 2024) for the binary droplet collision scenario. Ground truth is simulated with Blender **Mantaflow** instead of the FLIP Fluids add-on used in the paper.

NIRFS learns two networks jointly from a set of simulations:

- an **INR decoder** `D(q, x)` that maps a latent geometry vector `q` and a point `x` to a signed distance, so every frame is an implicit surface;
- a **latent damped Hamiltonian neural ODE** (DHNODE) that evolves the latent state `z = (q, p)` in time.

A new simulation is then an ODE solve in a 64-dimensional latent space followed by marching cubes, instead of a full fluid solve.

## Headline experiments: quick start

The headline results compare six trained runs in three pairs:

| Experiment | Runs |
|---|---|
| Experiment 1 | `training_run_46` and `training_run_47` |
| Experiment 2 | `training_run_49` and `training_run_51` |
| Experiment 3 | `training_run_48` and `training_run_50` |

Their checkpoints are on the shared Drive, so no training is needed:

1. **Get the checkpoints.** Open the shared `IL181-NIRFS` folder in Google Drive and choose **Organize → Add shortcut → My Drive**. Each run's `checkpoint_latest.pt`, `config.json` and `profile/` records are then in `MyDrive/IL181-NIRFS/runs/<run>/`, where the notebook reads them.
2. **Open [`notebooks/experiments.ipynb`](notebooks/experiments.ipynb) on a Colab GPU runtime** (T4, L4 or A100); see [Colab](docs/running.md#colab-training).
3. **Run all cells**, and allow Drive access when asked. `EXPERIMENTS` already lists the three pairs; `SIM` picks the simulation shown in 3D.

For each experiment, the notebook shows:

- one page with the settings that differ, the final metrics, the losses and the training cost, saved to `IL181-NIRFS/figures/experiments/`;
- the 3D rollout of each run over the Mantaflow ground truth, saved to `IL181-NIRFS/runs/<run>/figures/`.

To retrain a run, copy its `config.json` settings into [`train.ipynb`](notebooks/train.ipynb) under a new `run_name` ([docs/running.md](docs/running.md#running-a-training)).

## Documentation

| File | Contents |
|---|---|
| [docs/dataset.md](docs/dataset.md) | the six simulations and their collision parameters, the Blender setup, `setup.json`, where the data lives on Drive, and what the processed archives contain |
| [docs/running.md](docs/running.md) | environment (local and Colab), configuring and training a run, cross-validation folds, and which notebook to use for what |
| [docs/method.md](docs/method.md) | the paper against this replication, setting by setting, and what is evaluated |
| [src/nirfs/config.py](src/nirfs/config.py) | every default setting, with its source (NIRFS section, DeepSDF, deviation or unspecified) |
| [REPORT.md](REPORT.md) | the replication study: questions, runs and findings |

## Repository layout

| Path | Contents |
|---|---|
| [src/nirfs/](src/nirfs/) | settings ([config.py](src/nirfs/config.py)), training ([trainer.py](src/nirfs/trainer.py)), Drive archives and run loading ([storage.py](src/nirfs/storage.py)), cost reports ([profiler.py](src/nirfs/profiler.py)) |
| [src/nirfs/architectures/](src/nirfs/architectures/) | INR decoder ([inr.py](src/nirfs/architectures/inr.py)) and DHNODE ([dhnode.py](src/nirfs/architectures/dhnode.py)) |
| [src/nirfs/preprocessing/](src/nirfs/preprocessing/) | mesh normalization and metadata, SDF sampling, datasets |
| [src/nirfs/evaluation/](src/nirfs/evaluation/) | figures, consistency checks, latent space, validation, experiment pages |
| [src/nirfs/simulation/](src/nirfs/simulation/) | new simulations, plotly and polyscope viewers |
| [notebooks/](notebooks/) | [train](notebooks/train.ipynb), [evaluate](notebooks/evaluate.ipynb), [profiling_and_generation](notebooks/profiling_and_generation.ipynb), [view](notebooks/view.ipynb), [experiments](notebooks/experiments.ipynb) |


## Reference

Yuanyuan Tao, Ivan Puhachov, Derek Nowrouzezahrai, Paul Kry. *Neural Implicit Reduced Fluid Simulation.* SIGGRAPH Asia 2024 Conference Papers.
