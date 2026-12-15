# 3D Scatter Viewer (Qt + PyVista)

Loads **NumPy** (`.npy` / `.npz`) and **FITS** (`.fits` / `.fit` / `.fts`)
files and displays the data as an interactive 3D scatter plot.

Rendering is **PyVista** (VTK), GPU-accelerated via OpenGL, embedded in a
**Qt** (PySide6) window — not matplotlib's software rasterizer: redraws on a
50k-point cloud benchmarked ~350x faster under PyVista than under matplotlib
on this machine.

## How it works

`data_io.py` is the only part that knows about file formats. `load_file`
looks at the array/table it gets back from NumPy or astropy and normalizes
it to plain `x`, `y`, `z` arrays plus a `DataStats` summary (ranges, a
default color value per point):

- A point list (`(N, 3)`/`(3, N)` array, or `x`/`y`/`z` in an `.npz`) is used
  as-is.
- A volumetric cube is turned into points by keeping only the voxels above
  the cube's own mean value, so a density cube shows its bright structure
  instead of every empty voxel.
- A FITS binary table has its `x/y/z`, `ra/dec/dist`, or `l/b/d` columns
  picked out automatically.

Anything over `MAX_POINTS` is randomly (but seeded) downsampled before it
ever reaches the renderer.

`app.py` owns the UI and the render loop. `ScatterViewerApp`
(`QMainWindow`) embeds a PyVista `QtInteractor` as its central widget — that
one `self.plotter` is the live VTK scene. Opening a file calls into
`data_io`, then hands the resulting points to `self.plotter.add_mesh(...)`
as a single point cloud, colored by the chosen scalar and colormap. The
toolbar's sliders and dropdowns (elevation/azimuth/roll, colormap, point
size) don't reload or rebuild that mesh — they just mutate the existing
VTK camera/actors and call `self.plotter.render()`, which is what keeps
interaction fast even on dense clouds. "Export PNG…" and "Zeroth Moment
Map…" both read back from the same `self.plotter.camera`: the moment map
projects every point onto the plane perpendicular to the current line of
sight and bins them into a 2D image, so it's always an integrated view
along whatever direction you're currently looking from.

`dust3d_overlay.py` is a separate, optional layer: if a local `dust_3d`
checkout with cached spine fits is available, it draws an extra
cylinder/spine mesh into the same plotter. Without one, the two toolbar
checkboxes that trigger it just report that they can't find a fit — nothing
else in the app depends on it.

## Setup

Requires Python 3.11+.

```
git clone https://github.com/thummim-mekuria/m3k3n.git
cd m3k3n
pip install -r requirements.txt
```

## Run

```
python3 app.py                      # then use Open File…
python3 app.py path/to/data.fits     # or pass a file directly
```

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

## History

This app was originally prototyped as a "3D Scatter Viewer" template in
Xojo, then rewritten here as pure Python (Qt + PyVista) for GPU-accelerated
rendering and no dependency on the Xojo IDE.
