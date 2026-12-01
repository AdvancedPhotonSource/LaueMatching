"""Commented example configurations, written out by ``laue-simulate --example``."""

REFLECTION = """\
# White-beam reflection Laue, detector above the sample (34-ID-E-like).
# Lab frame: z along the beam, y up, x horizontal (x = y cross z).

detector:
  n_pixels: [2048, 2048]            # [columns (x), rows (y)]
  pixel_size_um: [200, 200]
  P_m: [0.028745, 0.002788, 0.513115]            # LaueMatching P_Array
  R_rodrigues_rad: [-1.20131258, -1.21399082, -1.21881158]   # R_Array
  sensor: {formula: {Gd: 2, O: 2, S: 1}, density_g_cm3: 7.3, thickness_um: 50}
  response: energy                  # integrating detector; 'photon' = counting
  reference_energy_keV: 10          # gain below is quoted at this energy
  parallax: false
  psf: {type: double_gaussian, sigma_px: 0.9, wide_sigma_px: 4.0, wide_fraction: 0.05}
  gain_adu_per_photon: 1.0
  offset_adu: 100
  read_noise_adu: 4
  flatfield_sigma: 0.005
  saturation_adu: 65535
  dtype: uint16
  hot_pixel_fraction: 1.0e-5
  zingers_per_frame: 3
  # gaps: [{x: [1022, 1025]}]
  # mask_circles: [[1024, 1024, 30]]

beam:
  spectrum: {type: flat, e_min_keV: 7, e_max_keV: 30}
  #  {type: pink, center_keV: 15, bandwidth_fwhm_percent: 3, shape: gaussian}
  #  {type: bending_magnet, critical_keV: 19.5, e_min_keV: 5, e_max_keV: 50}
  #  {type: table, file: spectrum.csv, units: photons_per_keV}
  #  {type: peaks, e_min_keV: 7, e_max_keV: 30, pedestal: 0.05,
  #   peaks: [[12.0, 0.4, 1.0], [18.0, 0.6, 0.6]]}     # [centre, sigma, height]
  polarization_horizontal_fraction: 0.99
  size_um: [0.5, 0.5]               # FWHM, x and y
  profile: gaussian
  divergence_mrad: [0.0, 0.0]       # FWHM

sample:
  surface_normal: [0, 1, -1]        # out of the entrance face, lab frame
  # thickness_um: 100               # omit for a bulk (semi-infinite) sample

materials:
  Cu:
    space_group: 225
    lattice_nm: [0.36150, 0.36150, 0.36150, 90, 90, 90]
    atoms: ["Cu 0 0 0 1.0 0.55"]    # element x y z occupancy B_iso(A^2)
  # MyPhase: {cif: structure.cif}

crystals:
  - material: Cu
    orientation: {matrix: [0.867151, 0.494088, 0.062670,
                           -0.052670, 0.216095, -0.974957,
                           -0.495254, 0.842135, 0.213410]}   # crystal -> lab
    # orientation: random
    # orientation: {euler_deg: [10, 40, 25]}
    spread: {sigma_deg: 0.08, frame: lab}      # number, [x,y,z], or 3x3 deg^2
    bend: {axis: [1, 0, 0], angle_deg: 0.4, frame: lab, along: depth}
    depth_um: [0, 20]               # extent along the beam
    weight: 1.0
    # strain: [1.0e-3, -3.0e-4, -3.0e-4, 0, 0, 0]  # crystal frame
  - material: Cu
    orientation: {euler_deg: [75, 33, 190]}
    spread: {sigma_deg: 0.03}
    depth_um: [20, 40]
    weight: 0.5
    # orientation_list: orientations.txt   # rows: 9 (matrix) [weight] [6 strains]

attenuation:
  air_path: true
  windows: []                       # e.g. [{material: Al, thickness_um: 50}]

background:                         # ADU of each component's brightest pixel
  constant_adu: 2
  fluorescence: {level_adu: 25, energy_keV: 8.04}
  scatter_adu: 10
  smooth_random: {amplitude: 0.1, scale_px: 300}
  # image: {file: measured_background.h5, dataset: /entry1/data/data,
  #         subtract: 100, scale: 1.0}

exposure:
  peak_counts_adu: 30000            # brightest diffraction pixel
  # scale: 1.0e6                    # or a fixed factor, comparable across frames

noise:
  poisson: true

sampling:
  n_samples: auto
  max_samples: 500000
  oversample: 3
  seed: 1

output:
  truth_images: true
  per_crystal_images: false
  min_spot_counts_adu: 20
  tiff: false
  spots_csv: true
"""

TRANSMISSION_PINK = """\
# Pink-beam transmission Laue on a flat panel behind a thin sample.

detector:
  n_pixels: [2048, 2048]
  pixel_size_um: [150, 150]
  distance_mm: 200
  beam_center_px: [1023.5, 1023.5]  # [column, row]
  sensor: {formula: {Cs: 1, I: 1}, density_g_cm3: 4.51, thickness_um: 150}
  response: energy
  reference_energy_keV: 30
  psf: {type: pseudo_voigt, fwhm_px: 2.2, eta: 0.4, radius_px: 25}
  offset_adu: 100
  read_noise_adu: 3
  mask_circles: [[1023.5, 1023.5, 40]]   # beamstop

beam:
  spectrum: {type: pink, center_keV: 35, bandwidth_fwhm_percent: 5, shape: gaussian}
  size_um: [20, 20]
  profile: tophat
  divergence_mrad: [0.2, 0.1]

sample:
  surface_normal: [0, 0, -1]
  thickness_um: 100

materials:
  Ni:
    space_group: 225
    lattice_nm: [0.35238, 0.35238, 0.35238, 90, 90, 90]
    atoms: ["Ni 0 0 0 1.0 0.4"]

crystals:
  - material: Ni
    orientation: {euler_deg: [12, 47, 33]}
    spread: {sigma_deg: 0.3}

attenuation: {air_path: true}
background: {constant_adu: 3, scatter_adu: 30}
exposure: {peak_counts_adu: 20000}
sampling: {n_samples: auto, max_samples: 1000000, oversample: 3, seed: 1}
output: {min_spot_counts_adu: 20}
"""

APS_34IDE = """\
# APS 34-ID-E white beam, area detector above the sample (detector 0, Perkin
# Elmer 2048 x 2048). Pose: geoN calibration of 2026-07-07. If your run has a
# newer geoN file, write this template with it:
#   laue-simulate --from-geon geoN_xxx.xml -o config.yaml
#
# Spot width, background and noise levels below were read off ONE Si calibrant
# exposure (1 s, 2026-07-15) on this geometry. Tune them to your own frames.
# The spectrum is flat: the real source is an undulator behind focusing
# mirrors, so supply your spectrum as a table before trusting intensities.

detector:
  n_pixels: [2048, 2048]            # [columns (x), rows (y)]
  pixel_size_um: [200, 200]
  P_m: [0.028834, 0.002715, 0.513399]
  R_rodrigues_rad: [-1.20334591, -1.2137853, -1.21669634]
  response: energy                  # integrating flat panel
  reference_energy_keV: 10
  # sensor efficiency is not applied (scintillator not specified)
  psf: {type: double_gaussian, sigma_px: 1.35, wide_sigma_px: 5.0, wide_fraction: 0.033}
  gain_adu_per_photon: 0.1
  offset_adu: 0
  read_noise_adu: 4
  saturation_adu: 65535
  dtype: uint16
  hot_pixel_fraction: 1.0e-5
  zingers_per_frame: 2

beam:
  spectrum: {type: flat, e_min_keV: 5, e_max_keV: 30}
  # spectrum: {type: table, file: spectrum.txt, units: photons_per_keV}
  polarization_horizontal_fraction: 0.99
  size_um: [0.5, 0.5]               # FWHM
  profile: gaussian

sample:
  surface_normal: [0, 1, -1]        # surface at 45 degrees to the beam
  # thickness_um: 100               # omit for a bulk sample

materials:
  Ni:
    space_group: 225
    lattice_nm: [0.35238, 0.35238, 0.35238, 90, 90, 90]
    atoms: ["Ni 0 0 0 1.0 0.4"]     # element x y z occupancy B_iso(A^2)

crystals:
  - material: Ni
    orientation: {euler_deg: [75, 33, 190]}   # or: random, {matrix: [...]}
    spread: {sigma_deg: 0.05}
    depth_um: [0, 10]

attenuation: {air_path: true}

background: {scatter_adu: 225}

exposure:
  peak_counts_adu: 60000            # brightest diffraction pixel
  # scale: 1.0e6                    # or a fixed factor, comparable across frames

sampling: {n_samples: auto, oversample: 3, seed: 1}
output: {min_spot_counts_adu: 50}
"""

EXAMPLES = {"reflection": REFLECTION, "transmission_pink": TRANSMISSION_PINK,
            "34ide": APS_34IDE}


def from_geon(path, detector: int = 0) -> str:
    """The 34-ID-E template with the pose of ``detector`` from a geoN file."""
    from ..realdata.geometry import parse_geon_xml

    if detector < 0:
        raise ValueError("detector numbers start at 0")
    g = parse_geon_xml(path, detector)
    lines = {
        "n_pixels": f"[{g.npx_x}, {g.npx_y}]            # [columns (x), rows (y)]",
        "pixel_size_um": f"[{g.px_size_mm_x * 1e3:.10g}, {g.px_size_mm_y * 1e3:.10g}]",
        "P_m": "[" + ", ".join(f"{v * 1e-3:.10g}" for v in g.P_mm) + "]",
        "R_rodrigues_rad": "[" + ", ".join(f"{v:.10g}" for v in g.R_rad) + "]",
    }
    out = []
    body = APS_34IDE[APS_34IDE.index("detector:\n"):]
    for line in body.splitlines():
        key = line.strip().split(":", 1)[0]
        if line.startswith("  ") and key in lines:
            line = f"  {key}: {lines[key]}"
        out.append(line)
    name = str(path).rsplit("/", 1)[-1]
    head = (
        f"# APS 34-ID-E white beam. Detector size and pose: detector {detector} "
        f"({g.detector_id}) of\n# {name}.\n"
        "# Everything else (spectrum, spot width, background, noise, exposure) is the\n"
        "# 34ide template: read from one exposure on the central detector of an\n"
        "# earlier calibration. Tune it to your own frames; the spectrum is flat.\n\n")
    return head + "\n".join(out) + "\n"
