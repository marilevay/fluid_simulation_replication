# Environment and running

The code depends on:

| Package | Used for |
|---|---|
| `torch` | INR, DHNODE, training |
| `torchode` | adaptive Tsit5 ODE solver |
| `numpy`, `scipy` | geometry, PCA, convex hull |
| `libigl` | mesh loading, signed distances |
| `scikit-image` | marching cubes |
| `plotly` | interactive 3D views and phase portraits |
| `polyscope` | 3D viewers (local only) |
| `matplotlib`, `pandas`, `tqdm` | plots, tables, progress bars |

## Local (evaluation and polyscope)

Python 3.10 or later is required.

```bash
conda create --name nirfs python=3.11
conda activate nirfs
python -m pip install torch torchode numpy scipy libigl scikit-image plotly polyscope matplotlib pandas tqdm
```

In VS Code, select the `nirfs` environment as the notebook kernel.

## Colab (training)

The notebooks can run on a Colab GPU runtime from VS Code with the Colab extension, or in the browser. Colab already has `torch`, `numpy`, `scipy`, `plotly`, `matplotlib`, `pandas` and `tqdm`; the first notebook cell installs the rest:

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

The plotly figures use the `"vscode"` renderer, which draws in both Colab and VS Code, also when a notebook saved on Colab is opened locally.

In both cases, the extracted dataset lives in `/content`. **Restart session** keeps it. **Disconnect and delete runtime** removes it, so the next session extracts the zips from Drive again, which takes a few minutes. Checkpoints in `runs/` are on Drive and are kept either way.

## Add the shared folder to your Drive

Open the shared `IL181-NIRFS` folder in Google Drive and choose **Organize → Add shortcut → My Drive**. The notebooks mount Drive and look for the project at `MyDrive/IL181-NIRFS`; a folder that only appears under "Shared with me" is not visible at that path.

Training writes checkpoints to `runs/`, so you need **edit access** to the shared folder. With view access only, make a copy of the folder in your own Drive instead.

After the dataset is extracted, check that every simulation has 250 meshes:

```python
for sim in sorted(RAW.iterdir()):
    print(sim.name, len(list((sim / "mesh").glob("*.obj"))), (sim / "setup.json").exists())
```
