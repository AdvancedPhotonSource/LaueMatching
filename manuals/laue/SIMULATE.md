# Simulating Laue frames: step by step

How to make simulated Laue detector frames with `laue_torch.simulate`, from the
first test frame to a labelled training dataset. The full list of every
configuration key is in [`docs/laue-simulate.md`](../../docs/laue-simulate.md).
This page is the order to do things in.

**Read this before trusting the output.**

- Spot **positions** have been checked against one measured APS 34-ID-E silicon
  frame. Check them again against your own data (step 5).
- Spot **intensities** have not been compared with measurements. Extinction and
  thermal diffuse scattering are physical models with parameters you choose. The
  template spectrum is flat, and with it single spots can be wrong by more than a
  factor of ten.
- The detector's background, blur, gain and noise in the `34ide` template come
  from one silicon exposure. Yours will differ.

## 0. Using Claude Code

Claude Code can run these steps with you. Clone the repository so it picks up
the `laue` skill that points here:

```bash
git clone https://github.com/AdvancedPhotonSource/LaueMatching.git
cd LaueMatching
claude
```

Then describe what you have, for example:

```
Use the laue skill. I want to simulate 34-ID-E frames for training a model.
Geometry file:   /path/to/geoN_xxx.xml (detector 0)
Real frames:     /path/to/frames/
Indexing result: /path/to/xxx_Index.txt
Material:        Ni, sample 100 um thick, surface at 45 degrees
Spectrum file:   /path/to/spectrum.txt (or: I do not have one)
Computer:        one GPU / CPU only
Goal:            predict orientation of up to 3 grains per frame
```

## 1. Install

Python 3.9 or newer. A fresh virtual environment avoids clashes:

```bash
python3 -m venv laue-env
source laue-env/bin/activate
pip install "laue-torch>=0.3.0" matplotlib
laue-simulate --help
```

On a GPU machine, check that PyTorch sees the card:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

If this prints `False` on a machine with an NVIDIA card, install the PyTorch
build that matches its driver (see pytorch.org), then repeat. Everything below
also runs on CPU, more slowly.

## 2. First frame

```bash
mkdir mysim && cd mysim
laue-simulate --example 34ide -o config.yaml
laue-simulate config.yaml -o frame.h5
```

This writes `frame.h5` (plus `frame_peaks.csv` and `frame_spots.csv`): a
2048 x 2048 frame of one nickel crystal. On a laptop CPU expect some seconds to half a minute and about
2 GB of memory. Look at it:

```python
# look.py
import h5py, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with h5py.File("frame.h5") as f:
    frame = f["entry1/data/data"][()]                # recorded frame [row, column]
    bragg = f["entry1/truth/bragg_adu"][()]          # spots only, no noise
    x = f["entry1/truth/peaks/x_px"][()]             # column
    y = f["entry1/truth/peaks/y_px"][()]             # row
    on = f["entry1/truth/peaks/on_panel"][()].astype(bool)

fig, ax = plt.subplots(1, 2, figsize=(14, 7))
ax[0].imshow(frame, cmap="gray_r", vmax=np.percentile(frame, 99.8))
ax[0].set_title("recorded frame")
ax[1].imshow(np.log10(bragg + 1), cmap="magma")
ax[1].plot(x[on], y[on], "o", mfc="none", mec="cyan", ms=9)
ax[1].set_title("noise-free spots with truth positions")
plt.tight_layout(); plt.savefig("frame.png", dpi=110)
```

```bash
python look.py     # then open frame.png
```

Other templates: `--example reflection` and `--example transmission_pink`.

## 3. Describe your experiment

Edit `config.yaml`. Change one thing at a time and look at the frame again.

### Geometry

From a 34-ID-E geometry file (`--detector 0` is the central panel):

```bash
laue-simulate --from-geon geoN_xxx.xml --detector 0 -o config.yaml
```

This replaces only the detector size and pose. Material, spectrum, background and
noise stay those of the template, so edit them afterwards. From a LaueMatching
parameter file instead: `laue-simulate --from-params params.txt -o config.yaml`.
Such a file usually lists no atoms (unless it has `PhaseAtom` lines), and then
every reflection gets the same structure factor: add `atoms` to the material.

### Material

The names under `materials` are yours; every entry in `crystals` must use one of
them. Either give the structure:

```yaml
materials:
  Ni:
    space_group: 225
    lattice_nm: [0.35238, 0.35238, 0.35238, 90, 90, 90]   # nm and degrees
    atoms: ["Ni 0 0 0 1.0 0.4"]                           # element x y z occupancy B_iso(A^2)
```

or a CIF file (`pip install "midas-hkls[cif]"` first):

```yaml
materials:
  Ni: {cif: Ni.cif}
```

For space groups with two origin choices (diamond structure Si or Ge, group 227,
and others) add `setting: "1"` or `setting: "2"` to match your atom
coordinates. The simulator warns when it has to guess. Wrong settings give wrong
missing reflections without any other sign.

### Sample

```yaml
sample:
  surface_normal: [0, 1, -1]    # surface at 45 degrees to the beam
  thickness_um: 100             # leave out for a thick (bulk) sample
```

### Spectrum

The template is flat from 5 to 30 keV. If you have the source spectrum, save it
as two columns (energy in keV, flux) and use:

```yaml
beam:
  spectrum: {type: table, file: spectrum.txt, units: photons_per_keV}
```

Use `units: photons_per_bandwidth` if the file is in photons per 0.1 % bandwidth.
Other types (`flat`, `pink`, `bending_magnet`, `peaks`) are listed in the
reference.

### Detector blur, gain and noise

In the `detector` block: `psf`, `gain_adu_per_photon`, `offset_adu`,
`read_noise_adu`, `saturation_adu`, `gaps`, `mask_circles`. Measure the spot
width on sharp spots of a good crystal, and offset and read noise on dark frames.

### Background from your own frames

A smooth background built from many frames at different sample positions:

```python
# make_background.py
import glob
import h5py, numpy as np
from scipy import ndimage

DARK = 0.0                                        # your detector offset in ADU
files = sorted(glob.glob("/path/to/frames/*.h5"))[:40]
stack = np.stack([h5py.File(f, "r")["entry1/data/data"][()].astype(np.float32) for f in files])
bg = np.median(stack, axis=0)                     # spots that move drop out
bg = ndimage.median_filter(bg, 15)                # remove what is left of them
np.save("background.npy", np.clip(bg - DARK, 0, None))
print("background median", float(np.median(bg - DARK)), "ADU from", len(files), "frames")
```

Then in `config.yaml` replace the template's `background` block with:

```yaml
background:
  image: {file: background.npy}
```

### Extinction and thermal diffuse scattering (optional)

Both are off by default. Add them to a crystal when you need strong reflections
to saturate less (extinction) or diffuse tails around spots (thermal):

```yaml
crystals:
  - material: Ni
    orientation: random
    spread: {sigma_deg: 0.05}
    depth_um: [0, 10]
    extinction: {block_um: 4.0}
    tds: {temperature_K: 300, elastic_GPa: {C11: 246.5, C12: 147.3, C44: 124.7}}
```

Block size, mosaic and elastic constants are your inputs. The reference explains
each one and its limits.

## 4. Orientations

In `crystals`, `orientation` can be `random`, `{euler_deg: [phi1, Phi, phi2]}`
(Bunge), `{quat: [w, x, y, z]}` or `{matrix: [9 numbers, row by row]}`. The
matrix takes crystal axes to the lab frame (z along the beam, y up). Crystal axes
have a along x and b in the x-y plane.

To reuse an indexing result, do not copy Euler angles from another program, whose
convention may differ. Use the matrices:

- **LaueMatching** solutions file: `laue_torch.io.load_orientations("solutions.txt")`
  returns the matrices directly.
- **LaueGo** index file (`*_Index.txt`): convert the reciprocal lattice as in the
  script in step 5.

## 5. Check against one of your real frames

Do this before making any dataset. It tells you whether geometry, image layout
and orientation convention are right. You need one real frame and its indexing
result.

```python
# check_frame.py
import argparse, re
import h5py, numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from laue_torch.geometry import reciprocal_matrix
from laue_torch.io import load_orientations
from laue_torch.simulate import Simulator


def from_lauego(path):
    """Crystal-to-lab matrices of every pattern in a LaueGo index file."""
    text = open(path).read()
    lat = re.search(r"\$latticeParameters\s*\{([^}]*)\}", text).group(1)
    lat = [float(v) for v in lat.split(",")]                       # nm, degrees
    sg = re.search(r"\$SpaceGroupID\s+(\d+)", text) or re.search(r"\$SpaceGroup\s+(\d+)", text)
    B0 = reciprocal_matrix(torch.tensor(lat, dtype=torch.float64), int(sg.group(1))).numpy()
    out = []
    for block in re.findall(r"\$recip_lattice\d+\s+(\{\{.*?\}\})", text):
        vals = re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", block)
        Gstar = np.array([float(v) for v in vals]).reshape(3, 3).T  # columns a*, b*, c*
        u, _, vt = np.linalg.svd(Gstar @ np.linalg.inv(B0))         # rotation, strain removed
        out.append(u @ vt)
    return out


ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("frame")
ap.add_argument("--solutions", help="LaueMatching solutions file")
ap.add_argument("--lauego", help="LaueGo index file")
ap.add_argument("--material", help="name in the config (default: the first)")
ap.add_argument("--dataset", default="entry1/data/data")
ap.add_argument("--tol", type=float, default=3.0, help="match distance, pixels")
ap.add_argument("--brightest", type=int, default=30, help="measured spots to test")
a = ap.parse_args()

mats = from_lauego(a.lauego) if a.lauego else list(load_orientations(a.solutions).numpy())
sim = Simulator(a.config)
name = a.material or list(sim.cfg["materials"])[0]

with h5py.File(a.frame, "r") as f:
    img = f[a.dataset][()].astype(np.float64)
H, W = img.shape
small = ndimage.median_filter(img[::4, ::4], 9)
bg = ndimage.zoom(small, (H / small.shape[0], W / small.shape[1]), order=1)
sig = img - bg
noise = 1.4826 * np.median(np.abs(sig - np.median(sig)))
lab, n = ndimage.label(sig > max(8 * noise, 30))
idx = np.arange(1, n + 1)
area = ndimage.sum_labels(np.ones_like(sig), lab, idx)
total = ndimage.sum_labels(sig, lab, idx)
keep = idx[area >= 6][np.argsort(-total[area >= 6])][: a.brightest]
meas = np.array(ndimage.center_of_mass(sig, lab, keep))[:, ::-1]   # (x = column, y = row)


def predict(matrices):
    crystals = [{"material": name, "orientation": {"matrix": m.ravel().tolist()}} for m in matrices]
    p = sim.run(crystals=crystals, noise=False).peaks
    on = p["on_panel"].astype(bool)
    return np.stack([p["x_px"][on], p["y_px"][on]], 1)


def matched(pred):
    if len(pred) == 0:
        return 0
    return int(sum(np.hypot(*(pred - m).T).min() < a.tol for m in meas))


pred = predict(mats)
print(f"{len(meas)} brightest measured spots, {len(pred)} predicted on the panel")
print(f"  as given            : {matched(pred)} matched within {a.tol} px")
flip_x = np.stack([W - 1 - pred[:, 0], pred[:, 1]], 1)
flip_y = np.stack([pred[:, 0], H - 1 - pred[:, 1]], 1)
for label, other in (("flipped left-right", flip_x), ("flipped up-down", flip_y),
                     ("rotated 180", np.stack([flip_x[:, 0], flip_y[:, 1]], 1)),
                     ("transposed", pred[:, ::-1])):
    print(f"  {label:20s}: {matched(other)}")
rng = np.random.default_rng(0)
chance = []
for _ in range(3):
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    q[:, 0] *= np.sign(np.linalg.det(q))
    chance.append(matched(predict([q] * len(mats))))
print(f"  random orientations : {chance}   <- chance level")

plt.figure(figsize=(10, 10))
plt.imshow(np.log10(np.clip(sig, 1, None)), cmap="gray_r")
plt.plot(meas[:, 0], meas[:, 1], "s", mfc="none", mec="tab:orange", ms=14, label="measured")
plt.plot(pred[:, 0], pred[:, 1], "o", mfc="none", mec="tab:blue", ms=9, label="predicted")
plt.xlim(0, W); plt.ylim(H, 0); plt.legend()
plt.tight_layout(); plt.savefig("overlay.png", dpi=140)
print("wrote overlay.png")
```

```bash
python check_frame.py config.yaml real_frame.h5 --lauego real_frame_Index.txt
# or
python check_frame.py config.yaml real_frame.h5 --solutions solutions.txt
```

The config needs your geometry and your material (step 3); its crystals are
replaced by the indexed ones.

Open `overlay.png`, and read the numbers against the chance level.

- **Most measured spots match "as given" and random orientations match almost
  none:** geometry, layout and orientation are consistent. Spots left over may be
  other grains, so index them too.
- **A flipped, rotated or transposed row matches instead:** your frames are
  stored differently from the geometry file's layout. Find out why before going
  on.
- **Nothing matches better than chance:** check the geometry file belongs to the
  same run, the detector number, the material setting and the energy range.

What this check does and does not show:

- With a 3 px tolerance it does not see errors of about 1 px. If you need that,
  look at the offsets of the matched spots too.
- Detections smaller than 6 pixels are ignored on purpose: on a real detector
  many of them are hot pixels. Without that cut the counts fall.
- "Flipped: 0 matches" holds for the orientation you gave. An orientation
  refitted to a flipped frame can match some spots, so index your frames in the
  same layout you simulate.
- On measured data it has been tried on one silicon (cubic) crystal only.

This tests positions only. For intensities, simulate with your spectrum and
compare ratios of well separated, unsaturated spots yourself.

## 6. Single frames and their ground truth

```bash
laue-simulate config.yaml -o run/frame.h5 --frames 100      # run/frame_<seed>.h5
laue-simulate config.yaml -o gpu.h5 --device cuda
```

Each file holds the recorded frame (`entry1/data/data`), noise-free parts and
tables under `entry1/truth/`: `peaks` (one row per visible spot) and `spots`
(one row per crystal and hkl), plus `orientation_matrices`. The saved
`entry1/config` reproduces the frame.

From Python, with new crystals on every frame:

```python
from laue_torch.simulate import Simulator

sim = Simulator("config.yaml")
res = sim.run(seed=1, crystals=[
    {"material": "Ni", "orientation": "random", "spread": {"sigma_deg": 0.1}, "depth_um": [0, 20]},
    {"material": "Ni", "orientation": "random", "depth_um": [20, 40]},
])
res.image, res.peaks["x_px"], res.peaks["counts_adu"]
res.save("two_grains.h5")
```

## 7. Training datasets

`laue-simulate-batch` takes your `config.yaml` plus a `dataset:` block that says
what changes from frame to frame (its own `crystals` list is ignored). Copy the
config to `batch.yaml` and add this at the end:

```yaml
dataset:
  frames: 10000
  seed: 0                          # frame i uses seed + i
  shard_size: 256
  mode: shared                     # shared: many frames at once (GPU). independent: one at a time
  batch_frames: 16                 # lower it if memory runs out
  store:
    noisy: true                    # the frame as recorded
    bragg: true                    # noise-free spots
    tds: true                      # noise-free thermal diffuse part
    dtype: float16
    format: dense
  grains:
    count: {int: [1, 3]}           # grains per frame, random orientations
    materials: [Ni]
    spread_sigma_deg: {log_uniform: [0.01, 0.2]}
    strain_sigma: {log_uniform: [1.0e-5, 5.0e-4]}
    weight: {uniform: [0.3, 1.0]}
    depth_um: {start: {uniform: [0, 30]}, length: {uniform: [10, 60]}}
    extinction: {probability: 0.5, block_um: {log_uniform: [1, 20]}}
    tds: {probability: 0.7, temperature_K: {uniform: [200, 400]}, rays: 2048,
          elastic_GPa: {Ni: {C11: 246.5, C12: 147.3, C44: 124.7}}}   # one entry per material
  background: {constant_adu: {uniform: [0, 50]}}    # sets background.constant_adu; other parts stay
  exposure: {peak_counts_adu: {log_uniform: [2000, 30000]}}
  noise: {read_noise_adu: {uniform: [1, 6]}}
  variants:                        # 8 spectrum and detector variants, each frame picks one
    count: 8
    spectrum: {e_min_keV: {uniform: [5, 7]}, e_max_keV: {uniform: [26, 30]}}
    detector: {P_mm_sigma: 0.5, R_rad_sigma: 0.002}
    # for a config with distance_mm / beam_center_px (transmission_pink), use instead:
    # detector: {distance_mm_sigma: 2.0, beam_center_px_sigma: 3.0}
```

Things to adapt:

- `materials` and `elastic_GPa` must name materials in your config.
- With a `table` spectrum, vary only `e_min_keV` and `e_max_keV` inside the
  table's range, or leave `spectrum` out of `variants`.
- Remove `extinction` or `tds` if you do not want them. Without `tds`, also set
  `tds: false` under `store` so you do not save empty images.
- A warning that the elastic constants imply a different Debye-Waller B than the
  structure is expected when `temperature_K` varies.

### Always run a small pilot first

```bash
# GPU
laue-simulate-batch batch.yaml -o data/pilot --frames 32 --devices cuda:0 --batch-frames 8
# CPU
laue-simulate-batch batch.yaml -o data/pilot --frames 8 --devices cpu --mode independent --workers-per-device 2
```

Then check, before the long run:

1. Look at several frames beside a real one.
2. Read the warnings printed at the end, and the `n_warnings` column of
   `data/pilot/manifest.csv`. "Under-sampled" means some spots are grainy: raise
   `sampling.max_samples`.
3. Note the time per frame and the folder size, and multiply up.

### Size and speed

At 2048 x 2048, the noisy frame, spots and diffuse images together are about
25 MB per frame uncompressed (the shared mode default), so 10 000 frames are
about 250 GB and 100 000 are 2.5 TB. Independent mode compresses and is roughly
half that. To reduce it: drop channels under `store`, set `compression: lzf`
(slower writing), set `bin: 2` (a third to a half of the size; remove
`dtype: float16` so binned sums cannot overflow), crop with `roi`, or generate on
the fly.
Throughput depends strongly on hardware and settings. The figures in the
reference are from one shared GPU server; measure your own with the pilot.

On CPU each worker can use about 3 GB of memory at full detector size, so set
`--workers-per-device` to fit your machine.

### The full runs

Use separate folders and seed ranges for training, validation and test:

```bash
laue-simulate-batch batch.yaml -o data/train --seed 0       --frames 10000 --devices cuda:0
laue-simulate-batch batch.yaml -o data/val   --seed 1000000 --frames 1000  --devices cuda:0
laue-simulate-batch batch.yaml -o data/test  --seed 2000000 --frames 1000  --devices cuda:0
```

The `variants` are drawn from the seed, so validation and test also get detector
and spectrum variants the training set has not seen. Several GPUs:
`--devices cuda:0,cuda:1`. If a run stops, repeat the same command: finished
shards are kept. A changed config in an existing folder is refused unless you add
`--overwrite`, which deletes the old shards.

On a shared machine, check which GPUs are free (`nvidia-smi`) before starting.

### Reading the data

```python
# read.py
import torch
from laue_torch.simulate.reader import ShardDataset, collate

if __name__ == "__main__":
    ds = ShardDataset("data/pilot", images=("image", "bragg_adu"), tables=("spots",))
    item = ds[0]
    print(len(ds), "frames;", item["image"].shape, "; grains:", item["orientations"].shape[0])
    s = item["spots"]
    good = s["on_panel"] & ~s["truncated"] & (s["snr_estimate"] > 5)
    print(int(good.sum()), "of", len(good), "spots are on the panel, whole and visible")
    print("materials:", ds.materials)

    loader = torch.utils.data.DataLoader(ds, batch_size=4, num_workers=2, collate_fn=collate)
    batch = next(iter(loader))
    print(batch["image"].shape, len(batch["spots"]))
```

Each item has the images as `(1, rows, cols)` tensors, `orientations`
`(n_grains, 3, 3)`, the spot table (`x_px` column, `y_px` row, `h k l`,
`energy_keV`, `crystal`, `material`, ...), and the frame's `seed`, `variant`,
exposure and noise settings. `variants.json` gives the geometry of each variant.

### Without writing files

```python
# stream.py
from laue_torch.simulate.batch import iter_batches

for indices, images, results in iter_batches("batch.yaml", device="cuda", batch_frames=8,
                                             start=0, frames=64):
    x = images["image"]                       # (8, rows, cols) tensor on the GPU
    spots = results[0]["spots"]
    print(indices[0], tuple(x.shape), len(spots["x_px"]))
```

Leave `frames` out to generate without end. With several processes, give each its
own `start` range or they all make the same frames. Use `device="cpu"` and a
small `batch_frames` to try it without a GPU.

## 8. Using the labels

- **Filter the spots** on `on_panel`, `truncated` (or `recorded_fraction`) and
  `snr_estimate`. The tables also list faint, cut and off-panel spots.
- **Orientations have symmetry copies.** For cubic crystals 24 matrices describe
  the same crystal. A model target or loss must treat them as equal
  (`midas_stress.orientation` computes misorientation with symmetry).
- **Lattice size is not learnable from positions.** A uniform expansion of the
  lattice leaves white-beam spot directions unchanged, so do not expect a model
  to recover the volume part of `strain_sigma` from spot positions.
- **Do not let the model lean on simulated intensities.** They are not validated.
  Randomise spectrum, exposure, background and extinction, and test on real
  frames early.
- **Keep some real, indexed frames aside** as the test that matters.

## 9. When something goes wrong

| Message or symptom | What to do |
|---|---|
| `variants.detector.distance_mm_sigma needs detector.distance_mm` | your pose is `P_m` / `R_rodrigues_rad`: use `P_mm_sigma`, `R_rad_sigma` |
| `dataset.grains.tds.elastic_GPa maps every listed material ...` | give constants for every material under `dataset.grains.materials` |
| `a noise-free image exceeds the float16 range` | remove `dtype: float16` or set `dtype: float32` |
| warning that elastic constants imply a different Debye-Waller B | expected if `temperature_K` varies; otherwise match `B_iso` to your temperature, or set `tds.scale` |
| warnings about `under-sampled` or `max_samples` | raise `sampling.max_samples` (slower), or accept grainier spots |
| out of memory | lower `--batch-frames`, use fewer workers, or `bin` / a smaller detector |
| the output folder is refused | the config, an input file or the package version changed: use a new folder, or `--overwrite` |
| `input files changed during the run` | an input file was edited while the dataset was being made; leave it alone and run again |
| the reader says a shard is missing | rerun the same `laue-simulate-batch` command |
| predicted spots do not match real ones | step 5: geometry file and detector number, image flips, material setting, energy range |
| no diffraction in the frame, with a warning | no spot qualifies for `exposure.peak_counts_adu` (see the reference), or the energy range or geometry gives no reflections on the panel |

## 10. What the simulator does not include

Multiple diffraction and other dynamical effects beyond the extinction model,
fault streaks, optic-mode and higher-order diffuse scattering, powder rings from
mounts or substrates, charge sharing, afterglow, and a blur that varies across
the detector. See "Not modelled" in the reference.

When you report results made with this simulator, state the `laue-torch` version,
keep the `batch.yaml` and `dataset_config.json`, and say that intensities were
not validated unless you validated them.
