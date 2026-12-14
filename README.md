# 3D Scatter Viewer (Qt + PyVista)

A pure-Python rewrite of the Xojo "3D Scatter Viewer" template (originally in
`~/Downloads/files/`) — no Xojo IDE, no Python-via-Shell subprocess hop.

Rendering is **PyVista** (VTK), GPU-accelerated via OpenGL, embedded in a
**Qt** (PySide6) window — not matplotlib's software rasterizer, which was the
original rewrite's bottleneck: redraws on a 50k-point cloud benchmarked
~350x faster under PyVista than under matplotlib on this machine.

Loads **NumPy** (`.npy` / `.npz`) and **FITS** (`.fits` / `.fit` / `.fts`)
files and displays the data as an interactive 3D scatter plot.

## Setup

```
pip install -r requirements.txt
```

## Run

```
python3 app.py                      # then use Open File…
python3 app.py path/to/data.fits     # or pass a file directly
```

## Bundled data (if present, under `data/`)

Two dust_3d cloud-cube archives, each a multi-cube `.npz` with one named
cube per cloud (`Open File…` will prompt you to pick a cloud):

- **`healpix_dustcubes.npz`** — dust_3d's own angular+distance (l, b,
  distance-bin) resampling of the Edenhofer+2023 dust map, one box per
  cloud. This is the one the "Draw cylinder surface" / "Cylinder
  coordinates (dust_3d)" toolbar checkboxes expect; they also need a local
  `dust_3d` checkout with cached spine fits to do anything (see
  `dust3d_overlay.py`'s docstring) -- without one, those two checkboxes
  just report that they can't find a fit, nothing else breaks.
- **`healpix_dustcubes_xyz.npz`** — the same clouds, instead cropped
  directly out of the Edenhofer+2023 release's own Cartesian ("XYZ") cube
  (true, isotropic 2 pc voxels in every direction -- see
  `extract_edenhofer_xyz_cubes.py` in the dust_3d repo). Values are the
  release's native "E" (differential-extinction) units, not converted to
  n_H[cm^-3]. No cylinder fit is associated with this one.

Either opens and displays fine on its own with no extra setup.

## Supported data shapes

- **Point list**: an `(N, 3)` (or `(3, N)`) array, or an `.npz` with `x`, `y`,
  `z` arrays — plotted directly as points.
- **Volumetric cube**: a 3D array (e.g. a FITS data cube) — voxels above the
  cube's own mean value are extracted and plotted as points (so a density
  cube shows its bright structure, not every empty voxel).
- **FITS table**: a binary table HDU — picks `x/y/z`, `ra/dec/dist`, or
  `l/b/d` columns automatically (case-insensitive), or pass
  `columns=("colA","colB","colC")` to `data_io.load_file`.

Files over 10,000 points are randomly downsampled (seeded, so re-loading the
same file gives the same subsample) — change `MAX_POINTS` in `data_io.py` to
adjust.

## Interaction

| Action | Effect |
|---|---|
| Left-drag on the plot | Rotate |
| Right/middle-drag | Pan |
| Scroll wheel | Zoom |
| Elevation / Azimuth / Roll sliders | Set the camera to an exact angle (same idea as matplotlib's `view_init`, reimplemented on VTK's camera) |
| **Reset View** button | Back to the default camera + full data extent |
| **Colormap** dropdown | Recolor points by z-value (or density, for a cube) |
| **Export PNG…** | Save the current view |
| **Zeroth Moment Map…** | Project all points onto the plane perpendicular to the current line of sight and sum their values (or count them) into a 2D image — an integrated-intensity map for whatever angle you're currently looking from |

## Files

| File | Purpose |
|---|---|
| `data_io.py` | Loads npy/npz/FITS into `(x, y, z, DataStats)` |
| `app.py` | Qt (PySide6) UI + embedded PyVista/VTK 3D view |
| `dust3d_overlay.py` | Optional dust_3d-specific cylinder/spine overlay |

## Extending

- **New colormap**: add its name to `COLORMAPS` in `app.py` — any matplotlib
  colormap name works, since PyVista/VTK resolve the name itself.
- **FITS column picker UI**: `data_io.load_fits` already accepts a
  `columns=` override — wire a dialog in `app.py`'s `load_file` to prompt
  for column names when a table has more than 3 numeric columns.
- **Larger datasets**: raise `MAX_POINTS` in `data_io.py`. PyVista's point
  rendering is GPU-backed, so point count matters far less than it did under
  matplotlib — there's no more binned-rendering fallback to worry about.
