"""Optional dust_3d-specific overlay: the fitted cylinder's surface for a
cloud cube loaded from dust_3d's healpix_dustcubes.npz.

Needs a local dust_3d checkout (github_repo/code/dust3d_lib.py) plus a run
directory under local_only/updates/ with cached spine fits (_spine_fits/) and a
radial_profile_fits_n<N>.csv (both written by the `cylinder` pipeline step).
Not required for the viewer's generic file types -- this module is only
imported when the user asks to draw a cylinder surface.
"""
import os
import pickle

import numpy as np
import pandas as pd

DUST3D_CODE = os.path.expanduser("~/Documents/research/dust_3d/github_repo/code")
DUST3D_RUNS = os.path.expanduser("~/Documents/research/dust_3d/local_only/updates")

_lib = None


def _load_lib():
    global _lib
    if _lib is None:
        import sys
        sys.path.insert(0, DUST3D_CODE)
        import dust3d_lib as L  # noqa: E402
        _lib = L
    return _lib


def _latest_run_with(rel_path):
    """Newest dated run dir under DUST3D_RUNS containing `rel_path`, or None."""
    hits = []
    if not os.path.isdir(DUST3D_RUNS):
        return None
    for d in sorted(os.listdir(DUST3D_RUNS)):
        if not d[:4].isdigit():
            continue
        p = os.path.join(DUST3D_RUNS, d, rel_path)
        if os.path.exists(p):
            hits.append((d, p))
    return hits[-1][1] if hits else None


def _cached_paths(cloud, n_iso=10.0):
    tag = f"n{n_iso:g}"
    pkl_path = _latest_run_with(os.path.join("_spine_fits", f"{cloud}_spine_fits_{tag}_s40.pkl"))
    csv_path = _latest_run_with(f"radial_profile_fits_{tag}.csv")
    return pkl_path, csv_path


def available(cloud, n_iso=10.0):
    """Whether cached spine-fit + radial-profile-fit data exists for `cloud`."""
    pkl_path, csv_path = _cached_paths(cloud, n_iso)
    return bool(pkl_path and csv_path and os.path.isdir(DUST3D_CODE))


def _lbd_array_to_index(l, b, d, box_extent, cube_shape, L):
    nd, nb, nl = cube_shape
    l0, l1, b0, b1 = box_extent
    # xyz_2_sph returns l on (-180, 180]; for a cloud box near that branch cut
    # (e.g. Taurus, l ~ 170) a wide cylinder's far side can cross it and come
    # back wrapped ~360 deg away, which plot_surface then draws as a spurious
    # streak connecting the wrapped and unwrapped mesh points. Unwrap each l to
    # the representative within 180 deg of the box's own center first.
    l_center = 0.5 * (l0 + l1)
    l = l_center + ((l - l_center + 180.0) % 360.0 - 180.0)
    l_idx = (l - l0) / (l1 - l0) * nl - 0.5
    b_idx = (b - b0) / (b1 - b0) * nb - 0.5
    d_idx = d - float(L.ds[0])
    return l_idx, b_idx, d_idx


def _lbd_to_index(flat_xyz, box_extent, cube_shape, L):
    lbd = np.array([L.xyz_2_sph(p) for p in flat_xyz])
    return _lbd_array_to_index(lbd[:, 0], lbd[:, 1], lbd[:, 2], box_extent, cube_shape, L)


def _index_array_to_lbd(l_idx, b_idx, d_idx, box_extent, cube_shape, L):
    """Inverse of _lbd_array_to_index: the viewer's pixel-index space back
    to physical (l, b, d). Exact except for the longitude unwrap, which
    doesn't matter here since sph_2_xyz's sin/cos are 360-periodic in l."""
    nd, nb, nl = cube_shape
    l0, l1, b0, b1 = box_extent
    l = l0 + (l_idx + 0.5) / nl * (l1 - l0)
    b = b0 + (b_idx + 0.5) / nb * (b1 - b0)
    d = d_idx + float(L.ds[0])
    return l, b, d


def index_to_xyz(l_idx, b_idx, d_idx, box_extent, cube_shape):
    """Index-space (x=l_idx, y=b_idx, z=d_idx) -- the same coordinates the
    viewer plots voxels in -- to dust3d_lib's true physical xyz.

    Needed because index space isn't physically isotropic: its l/b axes
    are independent pixel scales (degrees per box-pixel, generally
    different from each other) and its "z" is a raw distance-bin offset,
    not a comparable unit -- so angles and radii measured in index space
    (e.g. a naive perpendicular basis for the cylinder) don't match the
    real ones, even though the fitted cylinder is a true circular cylinder
    in this xyz space.
    """
    L = _load_lib()
    l, b, d = _index_array_to_lbd(l_idx, b_idx, d_idx, box_extent, cube_shape, L)
    return L.sph_2_xyz((l, b, d))


def _load_fits(cloud, n_iso=10.0):
    pkl_path, csv_path = _cached_paths(cloud, n_iso)
    if not (pkl_path and csv_path):
        raise FileNotFoundError(
            f"No cached spine fit / radial profile fit found for {cloud!r} "
            f"under {DUST3D_RUNS} -- run the dust_3d pipeline's `cylinder` step first."
        )
    with open(pkl_path, "rb") as f:
        fits_ = pickle.load(f)
    return fits_, csv_path


def spine_lines_index_space(cloud, box_extent, cube_shape, n_iso=10.0):
    """The fitted spine curves for `cloud`, in the same pixel-index space as
    the voxels/cylinder: the mean-map spine (thick) and each posterior-sample
    spine (thin), matching the paper figure's deepskyblue/cyan convention.

    Returns {'mean': (x, y, z), 'samples': [(x, y, z), ...]}, or raises
    FileNotFoundError if no cached fit is available for this cloud.
    """
    fits_, _ = _load_fits(cloud, n_iso)
    L = _load_lib()

    def curve_to_index(curve):
        l, b, d = curve[:, 0], curve[:, 1], curve[:, 2]
        return _lbd_array_to_index(l, b, d, box_extent, cube_shape, L)

    return {
        "mean": curve_to_index(np.asarray(fits_["mean"]["curve"], float)),
        "samples": [curve_to_index(np.asarray(rec["curve"], float)) for rec in fits_["samples"]],
    }


def _cylinder_geometry(cloud, n_iso=10.0):
    """(p1, u, e1, e2, R_T, slab_lo, slab_hi) for `cloud`'s fitted cylinder,
    in dust3d_lib's true physical xyz: p1 is one spine endpoint, u is the
    unit vector along the cylinder's height, e1/e2 span its actual circular
    cross-section, R_T is its fitted radius, and slab_lo/slab_hi are the
    along-u offsets (from p1) where it starts/ends."""
    fits_, csv_path = _load_fits(cloud, n_iso)

    mean_rec = fits_["mean"]
    p1 = np.asarray(mean_rec["p1"], float)
    p2 = np.asarray(mean_rec["p2"], float)
    start = np.asarray(mean_rec["start"], float)
    t_neg, t_pos = float(mean_rec["t_neg"]), float(mean_rec["t_pos"])

    fits_all = pd.read_csv(csv_path).set_index("cloud")
    R_T = float(fits_all.loc[cloud, "r_dip"])

    u = (p2 - p1) / np.linalg.norm(p2 - p1)
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = ref - np.dot(ref, u) * u
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(u, e1)

    s0 = float(np.dot(start - p1, u))      # same along-spine origin cloud_overview_figure uses
    slab_lo, slab_hi = s0 - t_neg, s0 + t_pos
    return p1, u, e1, e2, R_T, slab_lo, slab_hi


def cylinder_frame_xyz(cloud, n_iso=10.0):
    """(origin, basis, R_T) for `cloud`'s fitted cylinder, in dust3d_lib's
    true physical xyz: basis columns are (e1, e2, u) -- the two directions
    spanning its actual circular cross-section, and u along its actual
    height -- centered on the slab's own midpoint. Project physical xyz
    points (see index_to_xyz) onto this with `(pts - origin) @ basis` to
    get the cylinder's own coordinates, with the cross-section rendering
    as a true circle (unlike the same projection done in index space).
    """
    p1, u, e1, e2, R_T, slab_lo, slab_hi = _cylinder_geometry(cloud, n_iso)
    origin = p1 + 0.5 * (slab_lo + slab_hi) * u
    return origin, np.column_stack([e1, e2, u]), R_T


def cylinder_mesh_index_space(cloud, box_extent, cube_shape, n_iso=10.0, n_t=2, n_theta=60, n_r=8):
    """The fitted cylinder's surface for `cloud` -- the lateral wall plus a flat
    disk capping each end -- in the same pixel-index space the viewer plots
    voxels in (x = l index, y = b index, z = d index), for a cube of shape
    `cube_shape` = (nd, nb, nl) cropped to l/b extent `box_extent` =
    (l0, l1, b0, b1) (matplotlib-extent convention: pixel index 0 sits at the
    l0/b0 edge of the box, index nl-1/nb-1 at the l1/b1 edge).

    Note this mesh's own cross-section, in this index space, is NOT a true
    circle (see index_to_xyz) -- only in cylinder_frame_xyz's physical
    frame is it one.

    Returns a list of (X, Y, Z) meshes ready for Axes3D.plot_surface (one for
    the lateral wall, one per end cap), or raises FileNotFoundError if no
    cached fit is available for this cloud.
    """
    L = _load_lib()
    p1, u, e1, e2, R_T, slab_lo, slab_hi = _cylinder_geometry(cloud, n_iso)

    thetas = np.linspace(0, 2 * np.pi, n_theta)
    meshes = []

    # lateral wall: a ring at each t from slab_lo to slab_hi
    ts = np.linspace(slab_lo, slab_hi, max(2, n_t))
    T, TH = np.meshgrid(ts, thetas, indexing="ij")
    pts = (p1[None, None, :] + T[..., None] * u[None, None, :]
           + R_T * np.cos(TH)[..., None] * e1[None, None, :]
           + R_T * np.sin(TH)[..., None] * e2[None, None, :])
    shp = pts.shape[:2]
    l_idx, b_idx, d_idx = _lbd_to_index(pts.reshape(-1, 3), box_extent, cube_shape, L)
    meshes.append((l_idx.reshape(shp), b_idx.reshape(shp), d_idx.reshape(shp)))

    # end caps: a filled disk (radius 0 -> R_T) at each end
    rs = np.linspace(0.0, R_T, max(2, n_r))
    R, TH2 = np.meshgrid(rs, thetas, indexing="ij")
    for t_end in (slab_lo, slab_hi):
        pts = (p1[None, None, :] + t_end * u[None, None, :]
               + R[..., None] * np.cos(TH2)[..., None] * e1[None, None, :]
               + R[..., None] * np.sin(TH2)[..., None] * e2[None, None, :])
        shp = pts.shape[:2]
        l_idx, b_idx, d_idx = _lbd_to_index(pts.reshape(-1, 3), box_extent, cube_shape, L)
        meshes.append((l_idx.reshape(shp), b_idx.reshape(shp), d_idx.reshape(shp)))

    return meshes
