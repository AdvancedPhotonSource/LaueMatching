# Laue forward simulator (`laue_torch.simulate`)

Simulates Laue detector frames from crystal orientations (with spread, bending
and strain), an incident spectrum (white or pink), and a detector model (point
spread function, background, noise). Every frame comes with its ground truth.

This page is the reference. For a step-by-step walk through, including how to
check the simulator against your own frames, see
[`manuals/laue/SIMULATE.md`](../manuals/laue/SIMULATE.md).

**Status.** Physics-based, and checked against analytic and independent software
references (see [Checks](#checks)). Against measured data only **spot positions**
have been tested, on one APS 34-ID-E silicon calibrant frame. Relative
intensities have not: with the flat spectrum of the templates, individual spots
can differ from a measurement by more than a factor of ten. Supply your own
spectrum, point spread function and background before relying on appearance.

## Install

```bash
pip install laue-torch          # a release that contains laue_torch.simulate
# or, from a checkout of the repository
pip install -e packages/laue_torch
```

Python 3.9+, PyTorch 2.0+. Runs on CPU; `--device cuda` selects a GPU.

## Quick start

```bash
laue-simulate --example 34ide -o config.yaml    # or reflection, transmission_pink
laue-simulate config.yaml -o frame.h5
laue-simulate config.yaml -o run/frame.h5 --frames 100   # run/frame_<seed>.h5 for seed, seed+1, ...
```

```python
from laue_torch.simulate import Simulator

sim = Simulator("config.yaml")
res = sim.run(seed=1)
res.image            # recorded frame, numpy, [row, column]
res.peaks            # ground truth, one entry per visible spot
res.save("frame.h5")
```

If you already have a LaueMatching parameter file:
`laue-simulate --from-params params.txt -o config.yaml`.

## APS 34-ID-E

`--example 34ide` is a white-beam reflection setup for the central detector
(Perkin Elmer, 2048 × 2048, 200 µm) with the geoN calibration of 2026-07-07,
sample surface at 45°, and spot width, background and noise levels read from one
silicon exposure taken on it. For another calibration, or a side detector:

```bash
laue-simulate --from-geon geoN_xxx.xml --detector 0 -o config.yaml
```

This replaces only the detector size and pose; the other values stay those of the
template. Frames are `image[row, column]`, the layout of the beamline's HDF5
files. Check the template against one of your frames: the spectrum (flat in the
template), gain, background and spot width change with the setup.

## Conventions

| Item | Convention |
|---|---|
| Lab frame | `z` along the incident beam, `y` up, `x = y × z` (horizontal) |
| Orientation matrix | maps crystal Cartesian axes to the lab: `v_lab = U v_crystal` |
| Crystal axes | `a` along x, `b` in the x-y plane (rhombohedral axes: 3-fold along [111]) |
| Euler angles | Bunge (Z-X-Z) in degrees, `U = Rz(φ1) Rx(Φ) Rz(φ2)` |
| Lattice | **nm** and degrees |
| Strain | `[e11, e22, e33, e23, e13, e12]`, tensor components in the crystal frame; positive = stretched. First order (`q = (I − ε) q₀`): at 1 % strain expect position errors from a few tenths of a pixel to a few pixels. Structure factors are evaluated at the unstrained `|q|` |
| Images | `image[row, column]`; pixel centres at integer coordinates |
| Positions in tables | `x_px` = column, `y_px` = row |

**Detector pose.** Either the LaueMatching / 34-ID pair `P_m` (translation, m)
and `R_rodrigues_rad` (rotation vector, rad), or, for an untilted detector
normal to the beam, `distance_mm` and `beam_center_px: [column, row]`. In
detector coordinates a ray `kf` is `R^T kf`; it meets the plane `z = P[2]` at
column `(X - P[0]) / pixel_x + (Ncol - 1)/2`, row likewise.

With `R = 0`, columns increase along lab `+x` and rows along lab `+y`. Your
detector's readout may be flipped or rotated relative to this. Check one known
frame before comparing.

## Configuration

YAML or JSON. Unknown or repeated keys, non-finite numbers, wrong-length
vectors and out-of-range values are errors. File names are relative to the config
file. The templates from `--example` are commented line by line.

### `detector`

| Key | Default | Meaning |
|---|---|---|
| `n_pixels` | required | `[columns, rows]` |
| `pixel_size_um` | required | `[x, y]` |
| `P_m`, `R_rodrigues_rad` | | pose, form 1 |
| `distance_mm`, `beam_center_px` | | pose, form 2 |
| `sensor` | none (100 %) | `{material: Si, thickness_um: 300}` or `{formula: {Cs: 1, I: 1}, density_g_cm3: 4.51, thickness_um: 150}` |
| `response` | `photon` | `photon` (counting) or `energy` (integrating: signal ∝ photon energy) |
| `reference_energy_keV` | 10 | energy at which the gain is quoted |
| `parallax` | false | shift/elongation from absorption depth in the sensor (needs `sensor`) |
| `psf` | Gaussian, 1 px | see below |
| `gain_adu_per_photon` | 1 | |
| `offset_adu`, `read_noise_adu` | 0 | dark level and Gaussian read noise (std) |
| `flatfield_sigma` | 0 | fixed pixel-to-pixel gain variation (std, fraction) |
| `saturation_adu`, `dtype` | 65535, `uint16` | also `uint32`, `float32` |
| `hot_pixel_fraction`, `dead_pixel_fraction` | 0 | fixed across frames |
| `zingers_per_frame` | 0 | mean number of cosmic-ray hits |
| `gaps` | `[]` | e.g. `[{x: [1022, 1025]}, {y: [511, 513]}]`, inclusive |
| `mask_circles` | `[]` | `[column, row, radius]`, e.g. a beamstop |
| `mask_value_adu` | 0 | value written in masked pixels |
| `fixed_pattern_seed` | 12345 | seed of flat field, hot and dead pixels |

Point spread function (`psf.type`):

| Type | Keys |
|---|---|
| `gaussian` | `sigma_px` or `fwhm_px` (number or `[x, y]`) |
| `double_gaussian` | `sigma_px`, `wide_sigma_px`, `wide_fraction` (core plus halo) |
| `pseudo_voigt` | `fwhm_px`, `eta` (Lorentzian fraction), `radius_px` (tail cut-off, default 10 FWHM) |
| `image` | `file` (`.npy` or TIFF), `kernel_pixels_per_detector_pixel` |

All PSFs conserve counts and integrate over the pixel area. An `image` PSF
should describe the blur **before** pixel binning, sampled several times per
detector pixel; a kernel measured at native resolution already contains the
pixel and would be blurred twice.

### `beam`

| Key | Default | Meaning |
|---|---|---|
| `spectrum` | required | see below |
| `polarization_horizontal_fraction` | 0.99 | 0.5 = unpolarised |
| `size_um` | `[0, 0]` | FWHM (Gaussian) or full width (top-hat) |
| `profile` | `gaussian` | or `tophat` |
| `divergence_mrad` | `[0, 0]` | FWHM |

| `spectrum.type` | Keys |
|---|---|
| `flat` | `e_min_keV`, `e_max_keV` |
| `pink` | `center_keV`, `bandwidth_fwhm_percent`, `shape: gaussian\|tophat` |
| `bending_magnet` | `critical_keV`, `e_min_keV`, `e_max_keV` |
| `peaks` | `peaks: [[centre, sigma, height], ...]`, `pedestal`, band (undulator-like shapes) |
| `table` | `file` (two columns: keV, flux), `units: photons_per_keV\|photons_per_bandwidth`, optional band |

Spectra are photons per unit energy. A source file in photons/s/0.1 % bandwidth
needs `units: photons_per_bandwidth`.

### `sample`, `attenuation`

| Key | Meaning |
|---|---|
| `sample.surface_normal` | lab vector out of the entrance face (negative `z`), e.g. `[0, 1, -1]` |
| `sample.thickness_um` | plate thickness along the normal. With a normal but no thickness the sample is bulk (semi-infinite) |
| `attenuation.air_path` | attenuate diffracted rays in air from sample to detector |
| `attenuation.windows` | `[{material: Al, thickness_um: 50}]`, normal incidence |

Sample absorption (path in plus path out) is applied when a surface normal or
thickness is given **and** a crystal has a depth. With a bulk sample nothing
(spots, fluorescence, scatter) leaves through the back: **transmission needs
`thickness_um`**. A thickness without a normal means a plate facing the beam.

### `materials`

```yaml
materials:
  Cu:
    space_group: 225                  # number, or a symbol such as "P b n m"
    lattice_nm: [0.3615, 0.3615, 0.3615, 90, 90, 90]
    atoms: ["Cu 0 0 0 1.0 0.55"]      # element x y z occupancy B_iso(Å²)
    # setting: "2"                    # origin choice / axes code, with a number
    # density_g_cm3: 8.9              # default: from the cell contents
    # anomalous: false
  Other: {cif: structure.cif}         # needs: pip install 'midas-hkls[cif]'
```

Without `atoms` every reflection gets `|F|² = 1` and there is no sample
absorption (geometry-only mode).

**Check the setting.** Systematic absences and structure factors depend on it.

- A **CIF** keeps the setting it declares.
- A **symbol** (`"P b n m"`, `"P 1 21/n 1"`, `"R -3 c"`, `"F d -3 m:2"`)
  selects that setting.
- A **number** means the standard setting (SG 14 = P2₁/c, SG 62 = Pnma).
- **R groups** follow the lattice: rhombohedral parameters use rhombohedral
  axes, `90, 90, 120` uses hexagonal axes. Coordinates must match.
- Groups with **two origin choices** (e.g. 227, Fd-3m) default to choice 1 for
  a number or symbol, and warn. Coordinates from International Tables or most
  CIFs need `setting: "2"`. A CIF of such a group also warns, because a file
  that does not say which choice it uses is read as one of them.

Rounded special positions (`0.3333`) are placed exactly on their site (a move
larger than four-decimal rounding is reported as a warning), and split entries of
one element on one site are added. A CIF space-group symbol that cannot be read
falls back to the standard setting with a warning. After a run,
`info["materials"]` lists atoms per cell and density; compare them with what you
expect.

### `crystals`

A list; each entry is one grain, domain, layer or phase.

| Key | Default | Meaning |
|---|---|---|
| `material` | required | name from `materials` |
| `orientation` | | `random`, `{matrix: [9, row-major]}`, `{euler_deg: [3]}`, `{quat: [w,x,y,z]}` |
| `spread` | none | `{sigma_deg: s, frame: lab\|crystal}`; `s` a number, `[x,y,z]`, or a 3×3 covariance in deg² |
| `bend` | none | `{axis, angle_deg, frame, along: random\|depth\|beam_x\|beam_y}`: uniform rotation range `angle_deg` |
| `orientation_list` | | text file: 9 numbers per row, optionally a weight, optionally 6 strains. Replaces `orientation`, `spread`, `bend` |
| `strain`, `strain_sigma` | none | mean and Gaussian spread |
| `weight` | 1 | relative amount of material |
| `depth_um` | whole plate, or a thin layer | `[z0, z1]` along the beam from the surface |
| `position_um` | `[0,0,0]` | lab offset of the diffracting volume |
| `extinction` | none (kinematical) | perfect blocks and/or a mosaic, see [Extinction](#extinction) |
| `tds` | none | thermal diffuse scattering from the elastic constants, see [Thermal diffuse scattering](#thermal-diffuse-scattering) |

- `sigma_deg` is the standard deviation of each component of the rotation vector.
  For an isotropic spread the mean misorientation is about `1.6 σ`.
- `bend.angle_deg` is the full range over all samples (`along: random`) or all
  depths (`along: depth`), which gives flat-topped streaks. With `beam_x` /
  `beam_y` it is the rotation per beam FWHM, so the streak has the beam's shape:
  flat for a top-hat beam, bell-shaped for a Gaussian one. A Gaussian `spread`
  can be added.
- `orientation_list` is rendered exactly as listed (thermal diffuse scattering,
  which has its own `rays`, samples the list in proportion to the weights). A
  coarse list gives beaded
  spots. The truth orientation and `nominal_*` positions refer to the
  highest-weight row (the first on ties), not to the mean.
- `position_um` moves the diffracting volume but does not change its absorption,
  which is set by `depth_um`.
- Relative intensity between crystals is `weight × depth path (µm)`. A crystal
  without a depth counts as 1 µm, so do not mix the two unless you mean it.

### `background`

Each level is the value, in ADU, at that component's brightest pixel.

| Key | Meaning |
|---|---|
| `constant_adu` | uniform |
| `fluorescence` | `{level_adu, energy_keV, material}`: isotropic from the sample, with solid angle, air, sensor and (bulk sample) escape angle from `material` (default: that of the first crystal in the config; per-frame crystals do not change it) |
| `scatter_adu` | smooth polarisation-weighted diffuse scatter |
| `image` | `{file, dataset, subtract, scale}`: a measured mean background (`.h5`, `.npy`, TIFF) |
| `smooth_random` | `{amplitude, scale_px}`: random low-frequency modulation, new each frame |

Levels must be zero or positive. `image` is treated as a mean and noise is added on top, so smooth or median-
filter a single measured frame first.

### `exposure`, `noise`, `sampling`, `output`

| Key | Default | Meaning |
|---|---|---|
| `exposure.peak_counts_adu` | 20000 | brightest noise-free diffraction pixel. Needs a spot that is mostly on unmasked detector and carries at least 1 % of the strongest signal reaching it; otherwise no diffraction is added and a warning is given |
| `exposure.scale` | | alternative: a fixed factor, so intensities are comparable between frames (read `info["intensity_scale"]` from a first run) and partly visible spots are always kept |
| `noise.poisson` | true | photon shot noise |
| `sampling.n_samples` | `auto` | sub-rays per crystal |
| `sampling.min_samples`, `max_samples` | 1024, 500000 | limits for `auto` |
| `sampling.samples_per_resolution_element` | 500 | target density; higher = smoother and slower |
| `sampling.oversample` | 3 | fine grid per pixel (1 or 2 is faster; positions stay exact, widths grow by up to `0.25/oversample²` px²) |
| `sampling.seed` | 0 | |
| `output.truth_images` | true | noise-free signal, spots and background |
| `output.per_crystal_images` | false | one spot image per crystal (segmentation labels) |
| `output.min_spot_counts_adu` | 1 | weaker reflections are left out of the tables |
| `output.tiff`, `output.spots_csv` | false, true | |

## What is computed

For each crystal, many quasi-random sub-rays sample orientation, bend, strain,
beam position, divergence and depth. Each sub-ray that satisfies the Bragg
condition inside the spectrum carries

```
N_E(E) |F(hkl, E)|² P / (E² sin²θ V_cell²) × path × transmission × efficiency
```

With `n_samples: auto` the number of sub-rays grows until the strong spots reach
the target density; if `max_samples` stops it, or a strong spot (at least 2 % of
the brightest) is still badly sampled, the run **warns**. Weaker spots are not
checked and are noisier. At the defaults, on the reflection example, pixels above
20 % of a spot's peak scatter between seeds by about 1.5 % (median), 2 % (rms)
and up to about 12 % (worst pixels); centres are stable to a few thousandths of
a pixel and integrated counts to within about 2 %. Raise
`samples_per_resolution_element` for smoother frames. Narrow bands are harder:
around 0.1 % bandwidth integrated counts can be off by a few percent without a
warning, and well below that the run warns and results can be badly wrong.

- `N_E / (E² sin²θ)` is the integrated Laue intensity of a small crystallite
  (`N ∝ i(λ) λ⁴ |F|² P V / (V_cell² sin²θ)`, rewritten per unit energy).
- `F` includes occupancy, isotropic or anisotropic Debye-Waller factors and
  anomalous `f'`, `f''` at the ray's own energy.
- Harmonics are separate reflections on the same pixels and add.
- Form factors, anomalous terms, absorption and polarisation come from
  `midas-hkls`.

Detector chain, in order: sensor efficiency → PSF and pixel integration → scale
to ADU → add background → shot noise → flat field → offset → read noise →
hot/dead pixels → zingers → saturation and clipping at zero → masks → integer
rounding. With a small offset, clipping at zero biases weak pixels upwards.

Shot noise has the correct mean and variance in every pixel. For one photon
energy it is exact photon counting; where energies mix in an `energy` response
it matches those two moments only.

### Extinction

Off by default, so the intensities are kinematical and strong low-order
reflections of a good crystal come out too bright. Per crystal:

```yaml
crystals:
  - material: Cu
    extinction:
      block_um: 4.0              # perfect blocks of this thickness (primary)
      mosaic_sigma_deg: 0.05     # or "spread": the crystal's own spread (secondary)
      path_um: 30.0              # mean path through the crystal (with the mosaic)
      geometry: laue             # laue (transmission, default) or bragg
```

At least `block_um` or `mosaic_sigma_deg` with `path_um`. Each ray's intensity is
multiplied by a factor from `midas_hkls.white_beam_extinction_factor` (formulas,
conventions and limits are in its docstrings):

- **Primary.** A perfect block of thickness `t` diffracts the fraction
  `(1/2A) ∫₀²ᴬ J₀(u) du`, `A = π t / Λ`, of the kinematical integrated intensity
  (exact for a perfect slab, symmetric Laue case, no absorption), with the
  Pendellösung length `Λ` of the ray's own reflection, wavelength, Bragg angle and
  polarisation. A path of 0.18 Λ already costs 10 %.
- **Secondary.** Blocks misoriented by a Gaussian of standard deviation `η`:
  Darwin's energy-transfer equations over the mean path give a factor of
  `x = Q T / (√(2π) η)`, `Q = r_e² λ³ |F|² C² / (V² sin 2θ)`. With blocks as well,
  `Q` carries the block's own factor (the Becker–Coppens construction). For white
  radiation the integral over the deflection at fixed wavelength is the integral
  over wavelength at fixed direction, so the factor applies to a polychromatic
  ray with `Q` at its own wavelength.
- σ and π polarisation are treated separately and weighted by the beam
  polarisation.

The spot table gets `extinction_factor` (photon-weighted, 1 without extinction).
Limits: no absorption inside the two-beam equations (sample absorption
multiplies separately), symmetric geometry, a Gaussian mosaic, a single mean
path, no multiple diffraction. `mosaic_sigma_deg` is a separate parameter from
`spread`: `spread` only widens the spots; use `"spread"` when they are the same
mosaic. Extinction needs a material with atoms.

### Thermal diffuse scattering

Off by default. Per crystal:

```yaml
crystals:
  - material: Cu
    tds:
      temperature_K: 300
      elastic_GPa: {C11: 168.4, C12: 121.4, C44: 75.4}   # cubic; or C11 C12 C13 C33 C44 (hexagonal),
                                                         # or a 6x6 Voigt matrix
      cutoff: 1.0       # fraction of the Brillouin-zone radius (default 1)
      scale: 1.0        # multiplies the amplitude
      rays: 4096        # diffuse sub-rays (quasi-random q); more = smoother. Sums are
                        # accurate at the default but single pixels are grainy (tens of
                        # per cent): raise it if the diffuse image is a training target
```

Crystals whose orientations differ by more than about 6 degrees (a wide list,
spread or bend) trace every reflection that could contribute, which is much
slower.

Around every reciprocal-lattice node the acoustic phonons scatter first-order
diffuse intensity `|F|² e^{-2M} k_B T Q·Γ⁻¹(q̂)·Q / (q² (2π)³)` per reciprocal
volume (`Γ` is the Christoffel matrix `C_ijkl q̂_j q̂_l`, `Q = G + q`), in the same
units as the Bragg weight (`midas_hkls.diffuse` has the formulas). Each diffuse
sub-ray is a Bragg-type ray at the point `G + q` (energy and pixel follow from
the same Laue condition), so it passes through absorption, polarisation, sensor
and PSF like the spots (the PSF at pixel rather than sub-pixel resolution, as the
diffuse field is smooth) and shows the radial streaks, the diffuse halo and the
cusp at each spot. The elastic axes are the crystal frame of the
simulator (`a` along x, `b` in the x-y plane; for hexagonal `z` along `c`).

The result has `tds_adu` (noise-free, added to `expected_adu`; also in the
file's `truth` group) and `info["tds"]` with the cut-off radius, the node count
and `b_elastic_A2`: the isotropic Debye-Waller B that the same elastic constants
imply. A warning is raised when it differs from the structure's mean `B_iso` by
more than a factor 2, because the diffuse and the Bragg weights then disagree
about how much the atoms move. Limits: acoustic branches only, first order,
classical equipartition (overestimates at low temperature), a spherical cutoff
that overestimates near the zone boundary, no optic modes, and the Bragg weight
is not reduced by the diffuse intensity (the structure's `B_iso` already sets
it). The normalisation was checked against a direct numerical integral, not
against a measured frame. TDS needs a material with atoms.

### Not modelled

Other dynamical effects (anomalous transmission, multiple diffraction), fault
streaks, optic-mode and higher-order diffuse scattering, powder rings from mounts or substrates, scattering of the incident
beam by optics, charge sharing and afterglow, spatially varying PSF. Sensor
efficiency uses the total attenuation coefficient, so deposited energy is
overestimated where Compton scattering matters. Ions without tabulated form
factors use the neutral atom (`midas-hkls` warns). Absorption treats all
material above a crystal as that crystal's own material. The
anomalous-scattering table is coarse (about 2 % energy spacing), so structure
within a few percent of an absorption edge is smoothed.

## Output file

```
/entry1/data/data                  recorded frame [row, column]
/entry1/axis_order                 "YX"
/entry1/truth/expected_adu         noise-free signal (without offset)
/entry1/truth/bragg_adu            diffraction spots only
/entry1/truth/background_adu
/entry1/truth/per_crystal_bragg_adu   (only with output.per_crystal_images)
/entry1/truth/mask                 True in gaps / beamstop
/entry1/truth/orientation_matrices one per crystal
/entry1/truth/peaks/*              one row per spot (harmonics merged)
/entry1/truth/spots/*              one row per (crystal, hkl)
/entry1/config, /entry1/info       resolved config (YAML), run record (JSON)
```

The saved config reproduces the frame with the saved seed: it holds the crystals
used for that frame, the fluorescence material, and (for `--no-noise` /
`noise=False`) noise settings set to zero. `info["materials"]` lists the phases
used in the frame.

| `peaks` column | Meaning |
|---|---|
| `crystal`, `h0 k0 l0` | crystal index and primitive indices |
| `x_px`, `y_px` | signal-weighted centre of the **whole** spot (may lie off the panel) |
| `counts_adu`, `photons` | integrated signal and photons of the whole spot |
| `recorded_counts_adu`, `recorded_fraction` | the part whose sub-ray centres fall on unmasked pixels (the PSF is not included in this split: use `truncated` for edges) |
| `truncated` | the footprint crosses a panel edge or a masked pixel; per axis, 3 σ of the spot combined with the half-width holding 99.73 % of the PSF (halo included) |
| `masked` | the centre is on a masked pixel |
| `on_panel` | the centre is on the panel |
| `snr_estimate` | rough integrated signal-to-noise of the recorded part over a 2σ ellipse; for ranking, not detection limits |
| `n_harmonics`, `main_order`, `main_energy_keV` | harmonic content |
| `major_px`, `minor_px`, `angle_deg` | RMS size from spread, beam and depth, **without** the PSF; angle from +x towards +y |

`spots` has the same flags per reflection plus `h k l`, energy and its spread,
`two_theta_deg`, `F2`, `extinction_factor`, the unbroadened position `nominal_x_px / nominal_y_px /
nominal_energy_keV`, and `n_eff` (effective number of sub-rays behind the spot).

The tables include spots centred off the panel whose edge or PSF tail reaches
it. Rays landing more than 100 panel widths away (nearly parallel to the detector
plane) are ignored. For training or scoring, filter on `on_panel`, `truncated` /
`recorded_fraction` and `snr_estimate`. A frame without spots has the same columns with no rows.
`expected_adu`, `bragg_adu` and the per-crystal images are **not** masked.
Hot pixels and zingers are not listed in the truth.

## Making datasets

Materials, spectrum, geometry, sensor, PSF, sample, attenuation and
`oversample` are fixed when the `Simulator` is built; changing them afterwards
raises an error. Crystals can be replaced per frame (`sim.run(crystals=[...])`,
`[]` for background only), and background, exposure, noise, beam size and
divergence, detector noise settings, gaps and masks may be changed on `sim.cfg`
between runs. See
[`examples/tutorial_simulate_dataset.py`](../packages/laue_torch/examples/tutorial_simulate_dataset.py).

The same seed and config give the same frame on the same machine and library
versions. `--frames N` uses seeds `seed ... seed+N-1` and names each file by its
seed, so two runs share frames if those ranges overlap: separate training and
test sets by distinct ranges. The tutorial script uses all materials of your
config, keeps crystals within a plate sample, and randomises crystals, constant
background and exposure.

### Batch datasets for training (`laue-simulate-batch`)

For thousands of frames use the batch command: one worker process per GPU (or
several per GPU), or many CPU processes. It has two modes:

- **shared** (`--mode shared` or `dataset.mode: shared`): frames share the
  detector, beam, sample and materials, so reflection lists, structure factors,
  attenuation, PSF and background are computed once and kept on the device, and
  `batch_frames` frames are rendered together. Use this on a GPU. The physics is
  the reference engine's; the sub-rays differ (each reflection gets as many as
  its spot size needs; spots cut by the band, and every spot of a spectrum that
  is not flat, are first probed with a few rays to find how many count), so a
  frame agrees statistically with `Simulator.run`, not bit for bit. It warns like
  the engine when a strong spot stays under-sampled. `bend` and
  `orientation_list` are not available, and `info["tds"]["photons"]` counts the
  diffuse photons landing on or next to the panel in both modes.
- **independent** (default): every frame is a `Simulator.run`, the reference.

```bash
laue-simulate-batch batch.yaml -o data/train --devices cuda:0,cuda:1 --mode shared --batch-frames 16
laue-simulate-batch batch.yaml -o data/train --devices cpu --workers-per-device 16
laue-simulate-batch batch.yaml -o data/val --seed 1000000 --frames 2000   # separate seed range
```

`batch.yaml` is an ordinary simulator config (its geometry, beam, sample, materials,
PSF, sampling; its own `crystals` are ignored) plus a `dataset:` block that says
what varies per frame. Every value is a distribution: a number, `{uniform: [a, b]}`,
`{log_uniform: [a, b]}`, `{normal: [m, s]}`, `{int: [a, b]}` (inclusive) or
`{choice: [...], p: [...]}`.

```yaml
dataset:
  frames: 100000
  seed: 0                    # frame i uses simulator seed seed + i
  shard_size: 256            # frames per shard_NNNNN.h5
  mode: shared               # or independent
  batch_frames: 16           # shared mode: frames rendered together (GPU memory grows with it)
  store:
    noisy: true              # which images
    bragg: true
    tds: true
    background: false
    dtype: float16           # of the noise-free images; left out, float32 is used when
                             # binning or an exposure above 60000 could exceed float16
    format: dense            # or sparse: only pixels above sparse_min_adu
    sparse_min_adu: {image: 200, bragg_adu: 0.5, tds_adu: 0.5}   # image needs a value when sparse
    compression: none        # none (default in shared mode), lzf, gzip
    bin: 1                   # sum b x b pixels (spot positions and sizes follow)
    roi: null                # [x0, y0, width, height] crop, before binning
  grains:
    count: {int: [1, 4]}                      # grains per frame, random orientations (uniform on SO(3))
    materials: [Ni]                           # or {Ni: 0.7, Cu: 0.3} as weights
    spread_sigma_deg: {log_uniform: [0.01, 0.2]}
    strain_sigma: {log_uniform: [1.0e-5, 5.0e-4]}
    weight: {uniform: [0.3, 1.0]}
    depth_um: {start: {uniform: [0, 30]}, length: {uniform: [10, 60]}}   # clipped to the plate
    extinction: {probability: 0.5, block_um: {log_uniform: [1, 20]},
                 mosaic_sigma_deg: {log_uniform: [0.01, 0.1]}, path_um: {uniform: [10, 50]}}
    tds: {probability: 0.7, temperature_K: {uniform: [100, 500]}, rays: 2048,
          elastic_GPa: {Ni: {C11: 246.5, C12: 147.3, C44: 124.7}}}   # one entry per material
  background: {constant_adu: {uniform: [0, 50]}}
  exposure: {peak_counts_adu: {log_uniform: [2000, 30000]}}
  noise: {read_noise_adu: {uniform: [1, 6]}}
  variants:                  # spectrum and detector pose cannot change inside one Simulator,
    count: 8                 # so K variants are drawn once (from the seed) and each frame picks one
    spectrum: {e_min_keV: {uniform: [8, 12]}, e_max_keV: {uniform: [26, 32]}}   # keys of your spectrum type
    # pose jitter in the form your detector block uses: distance/centre ...
    detector: {distance_mm_sigma: 2.0, beam_center_px_sigma: 3.0}
    # ... or, for a P_m / R_rodrigues_rad pose (34ide and reflection templates):
    # detector: {P_mm_sigma: 0.5, R_rad_sigma: 0.002}
```

A frame depends only on `(seed, index)`: the dataset is identical for any worker
count, a finished shard is never redone (rerun the same command to resume), and
any frame can be regenerated alone. Changing the config in an existing folder is
refused unless you pass `--overwrite` (which removes the shards only then;
`--batch-frames` may be changed between runs). CPU and GPU runs differ in their noise, and so
may two different GPU models: a noisy frame is reproducible on the same kind of
device only. A folder made with another laue-torch or midas-hkls version counts
as a different config.

Leave the input files (CIF, spectrum table, background, PSF, parameter file)
alone while a dataset is being made: they are checked after every shard, and if
one changed the shard is not written and the run stops. The check compares
content, so a file changed and put back within one shard goes unnoticed, and
data reached through an HDF5 external link or virtual dataset is not checked. In the `dataset:` block
`extinction.mosaic_sigma_deg` is a number or distribution (not `"spread"`).

Output folder: `shard_NNNNN.h5`, `manifest.csv` (one row per frame: seed, shard,
variant, number of grains and spots, drawn settings, intensity scale, warnings),
`variants.json` (the spectrum and detector of every variant: spot pixel
positions refer to the frame's own variant) and `dataset_config.json`. Each shard
holds, frame axis first:

| group | content |
|---|---|
| `images/image` | recorded frame (detector dtype) |
| `images/bragg_adu`, `tds_adu`, `background_adu` | noise-free parts (float16 or float32), as chosen in `store` |
| `orientations` | `(n, max_grains, 3, 3)` crystal-to-lab, NaN padded |
| `spots/<column>`, `spots/offsets` | the spot table of every frame, flat; frame `i` is rows `offsets[i]:offsets[i+1]` (`material` is an index into the shard's `materials` attribute) |
| `peaks/...` | the same for the merged-harmonic table |
| `frames/...` | `seed`, `variant`, `n_grains`, `n_spots`, `intensity_scale`, `saturated_pixels`, drawn `peak_counts_adu`, `background_constant_adu`, `read_noise_adu`, `params_json` (the drawn crystals) |

A sparse channel is `images_sparse/<name>` with `index` (flat pixel index),
`value`, per-frame `offsets` and the image `shape`; pixels at or below
`sparse_min_adu` are lost. The reader returns dense images either way. With
`roi` or `bin`, spot and peak positions and sizes are in the stored image's
pixels; flags such as `on_panel` still refer to the whole detector.

To train without writing anything, generate on the fly (give each GPU's process
its own `start`, or they all make the same frames):

```python
from laue_torch.simulate.batch import iter_batches
for indices, images, results in iter_batches("batch.yaml", device="cuda", batch_frames=16):
    x = images["image"]               # (16, rows, cols) tensor on the GPU
    spots = results[0]["spots"]       # tables=False skips them and is faster
```

Read it with PyTorch:

```python
from laue_torch.simulate.reader import ShardDataset, collate
ds = ShardDataset("data/train", images=("image", "tds_adu"), tables=("spots",))
loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=4, collate_fn=collate)
```

Items hold `(1, rows, cols)` float32 images, the spot tables as dicts of 1-D
tensors (ragged: `collate` keeps them as lists) and `orientations`.
Throughput on one shared GPU host (NVIDIA H200 cards, 64 CPU cores, used with
other users). Config: the 34-ID-E detector pose at 2048 × 2048, flat 5–30 keV
beam, Ni, bulk sample with all grains at zero depth, 1 to 4 grains, extinction
and thermal diffuse scattering each drawn on about half of the grains,
`max_samples: 50000`, `samples_per_resolution_element: 100`, `oversample: 2`
(lighter than the defaults); noisy, Bragg and diffuse images written to
node-local disk. Wall time to process exit, start-up included.

laue-torch 0.3.0, one H200, host load average 33 to 43. The rates depend on how
busy the host is, so read the ranges as indicative:

| run | frames | runs | frames/s to exit (flushed to disk) | MB/frame |
|---|---|---|---|---|
| independent, one worker, uncompressed | 192 | 6 | 1.16–1.43 | 25 |
| independent, three workers on the GPU | 192 | 5 | 1.99–2.70 | 25 |
| independent, four workers on the GPU | 192 (12 shards) | 2 | 2.54–3.13 | 25 |
| shared, batch 16, uncompressed | 768 | 10 | 11.1–14.3 (9.4–12.5) | 25 |
| shared, lzf | 384 | 1 | 6.9 (6.7) | 13 |
| shared, bin 2 (float32 clean images) | 768 | 2 | 14.1–14.9 (12.5–13.3) | 12.6 |
| shared, sparse Bragg and diffuse > 0.5 ADU, no noisy image | 768 | 2 | 8.7–9.8 (8.6–9.6) | 3.4 |
| on the fly (`iter_batches`, warm, nothing written), no tables | 640 | 4 | 20.9–21.7 | 0 |
| on the fly, with spot tables | 640 | 4 | 18.4–21.2 | 0 |

A run never uses more workers than there are shards, so check the `workers:`
line of the log. The two modes choose their sub-rays differently, so their ratio
is not a comparison at equal work. By the middle values above, one shared worker
was about 5 times four independent ones and about 11 times one.

Several GPUs, measured on a build before the 0.3.0 release (single runs, each
reproduced once within 15 %) and not re-measured since; the one-GPU rates of
that build were higher than the released ones above:

| run (2 H200 + 1 RTX PRO 6000) | frames | to exit / flushed to disk, frames/s | MB/frame |
|---|---|---|---|
| shared, uncompressed | 1536 | 45 / 25 | 25 |
| shared, bin 2 | 1536 | 50 / 35 | 8.4 |
| shared, sparse Bragg > 0.5 ADU and diffuse > 5 ADU, no noisy image | 1536 | 52 / 49 | 0.9 |
| shared, sparse with diffuse > 0.5 ADU | 1536 | 48 / 43 | 3.5 |
| on the fly, three processes, sum of their rates | 640 each | 85 to 96 | 0 |

Full dense frames are limited by the disk (about 650 MB/s on that node); small
or no output scales better with the number of GPUs. A sparse threshold is lossy:
at 5 ADU the diffuse images keep about two thirds of the summed intensity, but
half of the frames with diffuse scattering keep under 1 % of theirs. Use 0.5 ADU
or keep the diffuse image dense unless only strong diffuse features matter.

Two shared workers on one GPU did not help (earlier build). Sparse output only
pays for channels that are sparse: in these frames the Bragg image above 0.5 ADU
is 2 % of pixels (0.5 MB), but the noisy image above 200 ADU and the diffuse
image above 0 are about 63 % of pixels. Store the Bragg image sparse, give the
diffuse image a threshold (or leave it out), and keep the noisy image dense, or
generate on the fly. Measure your own config.

Per-frame warnings are not printed; their number is in the manifest and the
distinct messages (numbers replaced by `#`) are counted at the end. Notes:
a 2048 × 2048 frame is about 8 MB as uint16 and 8 MB per float16 clean image,
before compression; each worker holds one `Simulator` per variant it meets;
a Mac should use few workers (about 3 GB each is possible at full size); with
`temperature_K` varying, the implied Debye-Waller B changes with it, so the
structure's `B_iso` agrees with the diffuse amplitude only at one temperature
(that warning is counted, not repeated).

## Matching a real detector

In this order, using frames from your instrument:

1. **Geometry**: take it from your calibration; check spot positions of a known
   crystal (this also reveals image flips).
2. **PSF**: measure from sharp spots of a perfect crystal.
3. **Detector**: offset, read noise and gain from dark and flat frames.
4. **Background**: use a smoothed measured background as `background.image`.
5. **Spectrum**: supply your source spectrum as a `table`.
6. Compare relative spot intensities last; extinction and unknown spectrum
   dominate the differences.

## Performance

On an Apple M1 laptop CPU the example configurations (2048 × 2048) take roughly
5 to 30 s per frame and about 2 to 2.5 GB of memory. For large datasets lower
`samples_per_resolution_element` or `max_samples` (more grain), use
`oversample: 2`, or a smaller detector. Cost grows with sub-rays × reflections
near the detector, so broad spreads, narrow bands and many crystals are slow.
`per_crystal_images` holds one fine grid per crystal (about 1.7 GB for 8 crystals
on 1024 × 1024). The reflection list is built in Python: cells above ~1 nm, or
maximum energies far above 30 keV, take minutes, and very large searches are
refused. On a GPU (`--device cuda`) a single `Simulator.run` frame agrees with
the CPU to rounding (its noise differs); the speed-up of a single frame is small,
use `laue-simulate-batch --mode shared` for many.

## Checks

`packages/laue_torch/tests/test_simulate.py` compares the simulator with:
spot positions and energies from the differentiable `LaueForwardModel`; image
centroids, count conservation and PSF widths from image moments; spread and bend
footprints from an autodiff Jacobian; relative intensities from direct
`midas-hkls` structure factors; sensor, window and sample absorption from
independent numerical integrals; noise mean and variance; exhaustive versus
pre-selected reflection lists; atom counts, densities and crystal settings; and
each source of broadening.

On one measured 34-ID-E silicon frame (geometry of the `34ide` template,
orientation indexed from that frame with the C indexer) 19 of 20 measured spots
lay within 2 px of a simulated one, median 0.35 px; a transposed image and five
random orientations (controls, not re-fitted to the frame) matched none. This
tests geometry and image layout, not intensities. The measured data are not part of the repository.

Requires `midas-hkls` 0.18.0 or later (extinction and thermal-diffuse kernels;
versions before 0.17.1 also had wrong symmetry
operators for space groups 151, 153 and 178 to 181).

For gradient-based fitting use `laue_torch.LaueForwardModel`; this simulator is
not differentiable.
