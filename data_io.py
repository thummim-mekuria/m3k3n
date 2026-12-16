"""Loads NumPy and FITS files into (x, y, z, values) point arrays for the 3D viewer.

`values` is the scalar at each point used for coloring: the voxel's own
density/intensity for a volumetric cube, or None when there's no such
scalar (a bare point list / table), in which case the viewer falls back to
coloring by z.
"""

import numpy as np

MAX_POINTS = 10_000


class DataStats:
    def __init__(self, n_total, x, y, z, color_label="z", cube_shape=None, box_extent=None, voxel_threshold=None,
                 voxel_value_range=None, voxel_percentiles=None):
        self.n_total = n_total
        self.n_shown = len(x)
        self.x_range = (float(np.min(x)), float(np.max(x))) if len(x) else (0.0, 0.0)
        self.y_range = (float(np.min(y)), float(np.max(y))) if len(y) else (0.0, 0.0)
        self.z_range = (float(np.min(z)), float(np.max(z))) if len(z) else (0.0, 0.0)
        self.color_label = color_label
        # Set only for a cube loaded from a dust_3d-style named-cube .npz archive
        # (healpix_dustcubes.npz): the cube's own (nd, nb, nl) shape and l/b
        # extent, needed to overlay the fitted cylinder in the same index space.
        self.cube_shape = cube_shape
        self.box_extent = box_extent
        # The threshold actually used to pick voxels above it for this load
        # (the caller's own value, or the cube's mean when none was given) --
        # None for a point-list/table load, which has no voxel to threshold.
        self.voxel_threshold = voxel_threshold
        # The full cube's own (min, max) intensity, independent of
        # voxel_threshold -- a stable range for a UI slider to map onto,
        # unlike the currently-selected voxels' own min/max (which shifts
        # every time the threshold changes). None for a point-list/table load.
        self.voxel_value_range = voxel_value_range
        # The cube's own value at each of the 1001 percentiles 0.0, 0.1, ...,
        # 100.0 -- lets a UI slider work in percentile units (one slider
        # step per 0.1 percentile) while still driving an absolute
        # voxel_threshold value underneath. None for a point-list/table load.
        self.voxel_percentiles = voxel_percentiles

    def __str__(self):
        return (
            f"{self.n_shown:,} / {self.n_total:,} points shown\n"
            f"x: [{self.x_range[0]:.4g}, {self.x_range[1]:.4g}]\n"
            f"y: [{self.y_range[0]:.4g}, {self.y_range[1]:.4g}]\n"
            f"z: [{self.z_range[0]:.4g}, {self.z_range[1]:.4g}]\n"
            f"color: {self.color_label}"
        )


def _downsample(x, y, z, values, max_points, seed=0):
    n = len(x)
    if max_points is None or n <= max_points:
        return x, y, z, values
    idx = np.random.default_rng(seed).choice(n, size=max_points, replace=False)
    idx.sort()
    v = values[idx] if values is not None else None
    return x[idx], y[idx], z[idx], v


def _finalize(x, y, z, max_points, values=None, color_label=None, cube_shape=None, box_extent=None,
              voxel_threshold=None, voxel_value_range=None, voxel_percentiles=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if values is not None:
        values = np.asarray(values, dtype=float)
        finite &= np.isfinite(values)
    x, y, z = x[finite], y[finite], z[finite]
    if values is not None:
        values = values[finite]
    n_total = len(x)
    xs, ys, zs, vs = _downsample(x, y, z, values, max_points)
    label = color_label or ("density" if vs is not None else "z")
    stats = DataStats(
        n_total, xs, ys, zs, color_label=label, cube_shape=cube_shape, box_extent=box_extent,
        voxel_threshold=voxel_threshold, voxel_value_range=voxel_value_range,
        voxel_percentiles=voxel_percentiles,
    )
    return xs, ys, zs, vs, stats


def _coerce_array_to_xyz(arr, voxel_threshold=None):
    """Turn a bare ndarray into (x, y, z, values, used_threshold,
    value_range, percentiles) point coordinates.

    - (N, 3) or (3, N): treated as a point list; no per-point scalar
      (values=None) and no threshold concept
      (used_threshold=value_range=percentiles=None).
    - 3D cube: treated as a density/intensity volume; returns the voxel
      coordinates of cells above `voxel_threshold` (default: the array's
      own mean) along with the cube's own value at each voxel, so the
      viewer can color by density rather than just position -- the
      threshold actually applied (the caller's own, or that computed
      default), the cube's full (min, max), and its value at each of the
      1001 percentiles 0.0, 0.1, ..., 100.0, all so a caller can show/reuse
      them (e.g. to range a percentile-based threshold-picking UI control).
    """
    arr = np.asarray(arr)
    if arr.ndim == 2 and arr.shape[1] >= 3:
        return arr[:, 0], arr[:, 1], arr[:, 2], None, None, None, None
    if arr.ndim == 2 and arr.shape[0] >= 3 and arr.shape[0] < arr.shape[1]:
        return arr[0], arr[1], arr[2], None, None, None, None
    if arr.ndim == 3:
        finite = np.isfinite(arr)
        finite_vals = arr[finite]
        if finite_vals.size:
            value_range = (float(finite_vals.min()), float(finite_vals.max()))
            percentiles = np.percentile(finite_vals, np.linspace(0, 100, 1001))
        else:
            value_range = (0.0, 0.0)
            percentiles = np.zeros(1001)
        if voxel_threshold is None:
            voxel_threshold = float(finite_vals.mean()) if finite_vals.size else 0.0
        mask = finite & (arr >= voxel_threshold)
        zs, ys, xs = np.nonzero(mask)  # numpy array index order is (axis0, axis1, axis2)
        values = arr[mask]  # same row-major order as np.nonzero(mask), so these line up
        return (xs.astype(float), ys.astype(float), zs.astype(float), values,
                float(voxel_threshold), value_range, percentiles)
    raise ValueError(f"Can't interpret an array of shape {arr.shape} as 3D points")


def load_npy(path, max_points=MAX_POINTS, voxel_threshold=None):
    arr = np.load(path, allow_pickle=True)
    x, y, z, values, threshold, value_range, percentiles = _coerce_array_to_xyz(arr, voxel_threshold)
    return _finalize(x, y, z, max_points, values=values, voxel_threshold=threshold,
                      voxel_value_range=value_range, voxel_percentiles=percentiles)


class MultiCubeArchive(Exception):
    """Raised when a .npz holds several named cubes and none was picked yet."""

    def __init__(self, names):
        self.names = names
        super().__init__(f"This .npz holds {len(names)} named cubes; pass cube_name= to pick one.")


def _is_named_cube_archive(files):
    return "names" in files and any(f[1:].isdigit() for f in files if f[0] == "c")


def list_npz_cubes(path):
    """Return the list of cube names in a multi-cube .npz, or None if it isn't one."""
    data = np.load(path, allow_pickle=True)
    if _is_named_cube_archive(data.files):
        return [str(n) for n in data["names"]]
    return None


def load_npz(path, max_points=MAX_POINTS, keys=None, cube_name=None, voxel_threshold=None):
    data = np.load(path, allow_pickle=True)

    if _is_named_cube_archive(data.files):
        names = [str(n) for n in data["names"]]
        if cube_name is None:
            raise MultiCubeArchive(names)
        if cube_name not in names:
            raise ValueError(f"'{cube_name}' not found in this archive. Available: {names}")
        idx = names.index(cube_name)
        arr = data[f"c{idx}"]
        x, y, z, values, threshold, value_range, percentiles = _coerce_array_to_xyz(arr, voxel_threshold)
        box_extent = tuple(data["boxes"][idx]) if "boxes" in data.files else None
        return _finalize(
            x, y, z, max_points, values=values, cube_shape=arr.shape, box_extent=box_extent,
            voxel_threshold=threshold, voxel_value_range=value_range, voxel_percentiles=percentiles,
        )

    if keys:
        x, y, z = (data[k] for k in keys)
        return _finalize(x, y, z, max_points)
    elif all(k in data for k in ("x", "y", "z")):
        x, y, z = data["x"], data["y"], data["z"]
        values = data["values"] if "values" in data.files else None
        return _finalize(x, y, z, max_points, values=values)
    else:
        arrs = [data[k] for k in data.files]
        arr = np.stack(arrs, axis=-1) if len(arrs) > 1 else arrs[0]
        x, y, z, values, threshold, value_range, percentiles = _coerce_array_to_xyz(arr, voxel_threshold)
        return _finalize(x, y, z, max_points, values=values, voxel_threshold=threshold,
                          voxel_value_range=value_range, voxel_percentiles=percentiles)


_COMMON_COLUMN_TRIPLETS = [
    ("x", "y", "z"),
    ("X", "Y", "Z"),
    ("ra", "dec", "dist"),
    ("RA", "DEC", "DIST"),
    ("RAJ2000", "DEJ2000", "Dist"),
    ("l", "b", "d"),
]


def _pick_table_columns(colnames, columns=None):
    if columns:
        return columns
    lower = {c.lower(): c for c in colnames}
    for trip in _COMMON_COLUMN_TRIPLETS:
        if all(c.lower() in lower for c in trip):
            return tuple(lower[c.lower()] for c in trip)
    # fall back to the first three numeric-looking columns
    return tuple(colnames[:3])


def load_fits(path, max_points=MAX_POINTS, columns=None, voxel_threshold=None, hdu_index=None, value_column=None):
    from astropy.io import fits

    with fits.open(path) as hdul:
        hdus = [hdul[hdu_index]] if hdu_index is not None else hdul
        for hdu in hdus:
            if hdu.data is None:
                continue
            if hasattr(hdu, "columns"):  # BinTableHDU / TableHDU
                names = list(hdu.columns.names)
                cx, cy, cz = _pick_table_columns(names, columns)
                x = np.asarray(hdu.data[cx], dtype=float)
                y = np.asarray(hdu.data[cy], dtype=float)
                z = np.asarray(hdu.data[cz], dtype=float)
                values = np.asarray(hdu.data[value_column], dtype=float) if value_column else None
                return _finalize(x, y, z, max_points, values=values)
            arr = np.asarray(hdu.data)
            if arr.ndim >= 2:
                x, y, z, values, threshold, value_range, percentiles = _coerce_array_to_xyz(arr, voxel_threshold)
                return _finalize(x, y, z, max_points, values=values, voxel_threshold=threshold,
                                  voxel_value_range=value_range, voxel_percentiles=percentiles)
    raise ValueError(f"No usable table or image data found in {path}")


def load_file(path, max_points=MAX_POINTS, **kwargs):
    lower = str(path).lower()
    if lower.endswith(".npz"):
        return load_npz(path, max_points=max_points, **kwargs)
    if lower.endswith(".npy"):
        return load_npy(path, max_points=max_points, **kwargs)
    if lower.endswith((".fits", ".fit", ".fts")):
        return load_fits(path, max_points=max_points, **kwargs)
    raise ValueError(f"Unsupported file type: {path}")
