import numpy as np
import contourpy
from matplotlib.colors import to_rgba
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from scipy.ndimage import gaussian_filter, map_coordinates


def _unit(lon, lat):
    return np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], axis=-1)


def _laea(n, m, e1, e2):
    """Lambert azimuthal equal-area projection of unit vectors about the direction m: area-preserving,
    so counts in equal plane cells are proportional to probability on the sky."""
    c = np.clip(n @ m, -1. + 1e-9, 1.)
    k = np.sqrt(2./(1. + c))
    return np.column_stack([k*(n @ e1), k*(n @ e2)])


def _smoothed_hist(P, h):
    dx = h/3.
    lo = np.maximum(P.min(0) - 5*h, -2.); hi = np.minimum(P.max(0) + 5*h, 2.)
    nb = np.maximum(np.ceil((hi - lo)/dx).astype(int), 8)
    H, xe, ye = np.histogram2d(P[:, 0], P[:, 1], bins=nb, range=[[lo[0], hi[0]], [lo[1], hi[1]]])
    return gaussian_filter(H, sigma=h/dx, mode='constant'), xe, ye


def _hpd_thresholds(S, levels):
    s = np.sort(S.ravel())[::-1]; cum = np.cumsum(s)/s.sum()
    return [s[min(np.searchsorted(cum, p), len(s) - 1)] for p in levels]


def axis_contours(ax, lon, lat, color, levels=(0.68, 0.95), sigma_deg=None, min_count=30, axial=False,
                  nlon=721, nlat=361, alphas=(0.45, 0.25), linewidths=(1.0, 0.6), return_info=False):
    """Filled credible-region contours for a cloud of directions on a Mollweide (or any lon/lat) axis.

    lon, lat  : sample directions in the axes' own coordinates, in radians -- exactly what you would pass
                to ax.scatter (e.g. -theta_long, phi_long)
    levels    : fractions of the samples to enclose, e.g. (0.68, 0.95)
    sigma_deg : smoothing scale in degrees.  If None (default), it starts from a small fraction of the
                cloud's narrow width and is increased until every point on the OUTERMOST contour is
                supported by at least `min_count` samples within one smoothing area -- so the contours
                are as sharp as the number of samples allows, and no sharper.
    min_count : samples per smoothing area required at the outermost contour (larger -> smoother)
    axial     : treat directions as headless (n = -n) and fold the minority onto the majority's hemisphere

    The samples are binned in a Lambert equal-area projection centred on the cloud and smoothed; each
    p-contour is the highest-density region holding a fraction p of the samples.  The density is mapped back
    onto a lon/lat grid, and every contour piece is drawn as its own path: matplotlib's map projections
    re-sample drawn paths and join the separate pieces of a compound path with straight lines, which is
    what produced spurious lines across the map when a region straddles the l = 180 deg edge."""
    lon = (np.asarray(lon, dtype=float) + np.pi) % (2*np.pi) - np.pi
    n = _unit(lon, np.asarray(lat, dtype=float))
    n = n[np.all(np.isfinite(n), axis=1)]
    if axial:
        ref = np.linalg.eigh(n.T @ n)[1][:, -1]
        if np.mean(n @ ref > 0) < 0.5:
            ref = -ref
        n = n*np.where(n @ ref < 0, -1., 1.)[:, None]
    m = n.mean(0); m /= np.linalg.norm(m)                     # centre on the cloud's core
    m = n[n @ m >= np.median(n @ m)].mean(0); m /= np.linalg.norm(m)
    a = np.array([0., 0., 1.]) if abs(m[2]) < 0.9 else np.array([1., 0., 0.])
    e1 = np.cross(a, m); e1 /= np.linalg.norm(e1); e2 = np.cross(m, e1)
    P = _laea(n, m, e1, e2)
    order = list(np.argsort(levels)[::-1])                    # widest region first
    lev_sorted = [levels[i] for i in order]
    if sigma_deg is not None:
        h = np.radians(sigma_deg)
        S, xe, ye = _smoothed_hist(P, h)
    else:
        r = np.hypot(*(P - np.median(P, axis=0)).T)          # robust width of the narrow axis
        core = P[r <= np.quantile(r, 0.8)]
        evec = np.linalg.eigh(np.cov(core.T))[1]
        narrow = min(1.4826*np.median(np.abs(core @ v - np.median(core @ v))) for v in evec.T)
        h = max(0.15*narrow, np.radians(0.2))
        for _ in range(25):
            S, xe, ye = _smoothed_hist(P, h)
            thr_out = _hpd_thresholds(S, [lev_sorted[0]])[0]
            if thr_out*2*np.pi*9. >= min_count:              # samples per smoothing area at the outer contour
                break                                         # (cells are h/3 wide, so area 2 pi h^2 = 18 pi cells)
            h *= 1.2
    thr = _hpd_thresholds(S, lev_sorted)
    LON, LAT = np.meshgrid(np.linspace(-np.pi, np.pi, nlon), np.linspace(-np.pi/2, np.pi/2, nlat))
    G = _unit(LON.ravel(), LAT.ravel())
    Q = _laea(G, m, e1, e2)
    ix = (Q[:, 0] - xe[0])/(xe[1] - xe[0]) - 0.5; iy = (Q[:, 1] - ye[0])/(ye[1] - ye[0]) - 0.5
    D = map_coordinates(S, [ix, iy], order=1, mode='constant', cval=0.).reshape(LON.shape)
    D[(G @ m).reshape(LON.shape) < -0.9] = 0.                  # far side of the sphere: not covered
    gen = contourpy.contour_generator(LON, LAT, D, fill_type=contourpy.FillType.OuterOffset,
                                      line_type=contourpy.LineType.Separate)
    geo = hasattr(ax, 'transProjection') and hasattr(ax, 'transAffine')
    for k, t in enumerate(thr):                               # widest first, so darker fills go on top
        pts_list, off_list = gen.filled(t, np.inf)
        for pts, offs in zip(pts_list, off_list):
            rings = [pts[offs[j]:offs[j+1]] for j in range(len(offs) - 1)]   # outer boundary, then any holes
            if geo:                                           # project ourselves, then draw with affine
                verts = [ax.transProjection.transform(rg) for rg in rings]   # transforms only: no re-sampling
                tr = ax.transAffine + ax.transAxes
            else:
                verts, tr = rings, ax.transData
            v = np.concatenate(verts)
            codes = np.concatenate([[Path.MOVETO] + [Path.LINETO]*(len(rg) - 2) + [Path.CLOSEPOLY] for rg in verts])
            ax.add_patch(PathPatch(Path(v, codes), facecolor=to_rgba(color, alphas[::-1][k]), edgecolor='none',
                                   transform=tr))
        for line in gen.lines(t):                             # each contour line is its own single path
            ax.plot(line[:, 0], line[:, 1], color=color, lw=linewidths[::-1][k])
    if return_info:
        return dict(sigma_deg=np.degrees(h), thresholds=dict(zip(lev_sorted, thr)))
