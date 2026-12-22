import os
import astropy.table as atpy
import numpy as np
import scipy.interpolate

track_spline_smooth = 0.07
pm_spline_smooth = 0.02
dm_spline_smooth = 0.05

# the K23 knot tables: next to the scripts here, in ../data in the
# public release (measurement_code/ + data/)
KNOT_DIR = 'koposov23_fitses'
if not os.path.isdir(KNOT_DIR):
    KNOT_DIR = '../data/' + KNOT_DIR

# use bestfit splines
xtmp = atpy.Table().read(KNOT_DIR + '/orphan_pm1_bins.fits')
# xtmp.add_row({'phi1': -86, 'pmphi1': 1.08})
xtmp.add_row({'phi1': -90, 'pmphi1': 0.9})
xtmp = xtmp[np.argsort(xtmp['phi1'])]
PM1T = np.array([xtmp['phi1'], xtmp['pmphi1']]).T
xtmp = atpy.Table().read(KNOT_DIR + '/orphan_pm2_bins.fits')
xtmp = xtmp[1:]
xtmp.add_row({'phi1': -80, 'pmphi2': .65})
# xtmp.add_row({'phi1': -86, 'pmphi2': .25})
xtmp.add_row({'phi1': -90, 'pmphi2': .25})
xtmp = xtmp[np.argsort(xtmp['phi1'])]
PM2T = np.array([xtmp['phi1'], xtmp['pmphi2']]).T

xtmp = atpy.Table().read(KNOT_DIR + '/orphan_dmrr_bins.fits')
xtmp = xtmp[1:]
# xtmp.add_row({'phi1': -86, 'dm': 19.27})  # replace left pt
# OLD
xtmp.add_row({'phi1': -84, 'dm': 19.5})  # replace left pt
xtmp.add_row({'phi1': 140, 'dm': 19.5})  # add rhs
xtmp = xtmp[np.argsort(xtmp['phi1'])]
DISTT = np.array([xtmp['phi1'], xtmp['dm']]).T

xtmp = atpy.Table().read(KNOT_DIR + '/orphan_M_track_bins.fits')
xtmp = xtmp[3:]  # remove three leftmost bins
for a, b in [
    (-90, -7.),
    (-88, -6.5),
    (-84, -5),
    (-82, -3),
    (-80, 0.6),
    (-79.3, 1),
    (-72.9, 1.4),
]:
    xtmp.add_row({'phi1': a, 'phi2': b})
xtmp = xtmp[np.argsort(xtmp['phi1'])]
TRACKT = np.array([xtmp['phi1'], xtmp['phi2']]).T

xtmp = atpy.Table().read(KNOT_DIR + '/orphan_rv_bins.fits')
xtmp = xtmp[1:]
xtmp.add_row({'phi1': -77, 'rv_gsr': -137})
xtmp.add_row({'phi1': -80, 'rv_gsr': -103})
xtmp.add_row({'phi1': -85, 'rv_gsr': -72})
xtmp.add_row({'phi1': -90, 'rv_gsr': -71})
xtmp = xtmp[np.argsort(xtmp['phi1'])]
RVT = np.array([xtmp['phi1'], xtmp['rv_gsr']]).T
RV_I = scipy.interpolate.CubicSpline(RVT[:, 0], RVT[:, 1], bc_type='natural')

TRACK_I = scipy.interpolate.UnivariateSpline(TRACKT[:, 0],
                                             TRACKT[:, 1],
                                             s=track_spline_smooth)

PM1_I = scipy.interpolate.UnivariateSpline(PM1T[:, 0],
                                           PM1T[:, 1],
                                           s=pm_spline_smooth)
PM2_I = scipy.interpolate.UnivariateSpline(PM2T[:, 0],
                                           PM2T[:, 1],
                                           s=pm_spline_smooth)

DM_I0 = scipy.interpolate.UnivariateSpline(
    DISTT[:, 0],
    DISTT[:, 1],
    s=dm_spline_smooth,
)


def DM_I(x):
    return DM_I0(np.clip(x, DISTT[:, 0].min(), DISTT[:, 0].max()))


def export_knots():
    """
    Write the spline knots actually used in this analysis (the K23
    tables patched above) into the release, together with the spline
    construction metadata. Because the exported arrays are the very
    ones the splines are built from, the release cannot desynchronise
    from the analysis.
    """
    import release_io
    # (name, knots, quantity description, interpolation, smoothing)
    specs = [
        ('pm1', PM1T, 'pm_phi1 [mas/yr]', 'UnivariateSpline',
         pm_spline_smooth),
        ('pm2', PM2T, 'pm_phi2 [mas/yr]', 'UnivariateSpline',
         pm_spline_smooth),
        ('dist_mod', DISTT, 'distance modulus [mag]', 'UnivariateSpline',
         dm_spline_smooth),
        ('track', TRACKT, 'phi2 [deg]', 'UnivariateSpline',
         track_spline_smooth),
        ('rv', RVT, 'v_gsr [km/s]', 'CubicSpline bc_type=natural', None),
    ]
    rows = []
    for name, arr, desc, kind, s in specs:
        for phi1, val in arr:
            rows.append((name, phi1, val))
    T = atpy.Table(rows=rows, names=['spline', 'phi1', 'value'])
    for name, arr, desc, kind, s in specs:
        T.meta[f'{name.upper()}'] = (f'{desc}; {kind}' +
                                     (f', s={s}' if s is not None else ''))
    T.meta['CLIPRNG'] = ('constant outside phi1 in [-90,120]; '
                         'dist_mod also outside [-84,140]')
    release_io.save_catalog(
        'oc_kink_spline_knots', T,
        'Updated spline knots (K23 tables B1/B5 patched at phi1<-70) '
        'used for the RRL/DELVE/S5 selections in this paper', {
            'spline': (None, 'spline name: track, pm1, pm2, dist_mod, rv'),
            'phi1': ('deg', 'knot position'),
            'value': (None, 'knot value, unit in the header keyword '
                      'of the spline')
        })


if __name__ == '__main__':
    export_knots()
