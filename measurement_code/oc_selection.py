"""
Single source of truth for the OC-kink star selections used in the paper.

All the cuts that define the DELVE RGB sample, the S5 spectroscopic
members and the auxiliary masks live here so that the figure code
(paper_figs.py, rrl_map.py) and the data release (release_io.py)
cannot drift apart.

The main entry point is compute(D) which takes the DELVE x Gaia
dictionary of arrays (optionally with the S5 columns vgsr/feh50/feh_std
attached) and returns the derived per-star arrays and boolean masks.
"""
import numpy as np
import scipy.interpolate
from astrolibpy import sphere_rotate
from astrolibpy import rotate_pm
from stream_globals import rapol, decpol, ra_ref
from hook_splines import PM1_I, PM2_I, TRACK_I, DM_I, RV_I

# DECam/DELVE extinction coefficients for g, r, i
EXT_G, EXT_R, EXT_I = 3.237, 2.176, 1.595

# splines are interpreted as constant outside this phi1 range
CLIP_RANGE = [-90, 120]

# selection pads (see Section 2 of the paper)
PM_PAD = 0.4  # mas/yr on |dpm1| and |dpm2|
DM_PAD1, DM_PAD2 = -0.3, 0.3  # mag on ddm
TRACK_PAD = 1.5  # deg on |phi2 - track|
RV_PAD = 30.  # km/s on |vgsr - RV spline|
FEH_MAX = -1.5  # [Fe/H] < FEH_MAX + feh_std
PLX_SYS = 0.  # parallax systematic

# CMD ridge lines in (g-i)_0 vs M_i
BHB_X, BHB_Y = np.array([(-0.42082590150380783, 1.0884026908406153),
                         (-0.20906017710497982, 0.7754167008501085),
                         (0.0410044413161641, 0.44997922561115367)]).T
RGB_X, RGB_Y = np.array([(.24, 3.73), (.33, 3.24), (.57, 2.46),
                         (0.6294889293359891, 1.7387112932781794),
                         (0.7454027374802893, 0.3263574551910353),
                         (0.8726179917867967, -0.7441040701217245),
                         (0.9752836839912473, -1.4847424390220478),
                         (1.100920992373602, -2.2100631379248554),
                         (1.357072612654535, -3.126832798697116)]).T

RGB_ABS_M = scipy.interpolate.CubicSpline(RGB_X, RGB_Y)
BHB_ABS_M = scipy.interpolate.CubicSpline(BHB_X, BHB_Y)


def betw(x, x1, x2):
    return (x >= x1) & (x < x2)


def clip_phi1(phi1):
    return np.clip(phi1, CLIP_RANGE[0], CLIP_RANGE[1])


def get_phi1_phi2(ra, dec):
    return sphere_rotate.sphere_rotate(ra, dec, rapol, decpol, ra_ref)


def compute(D):
    """
    Compute derived arrays and selection masks for the DELVE DR3 x Gaia
    dictionary D. Returns a dict with per-star arrays
    (orfi1, orfi2, pmfi1, pmfi2, dpm1, dpm2, dfi2, dm_pred, dm_cmd, ddm)
    and masks (bhb_sel, bhb_subset, rgb_subset, rgb_sel, dm_sel, pm_sel,
    plx_sel, delve_sel, track_sel). If D carries the S5 columns
    (vgsr, feh50, feh_std) the spectroscopic arrays/masks
    (drv, rv_sel, feh_sel) are included as well.
    """
    S = {}
    g, i = D['g'], D['i']
    eg, ei = EXT_G * D['ebv'], EXT_I * D['ebv']
    gi0 = g - i - eg + ei

    S['orfi1'], S['orfi2'] = get_phi1_phi2(D['ra'], D['dec'])
    S['pmfi1'], S['pmfi2'] = rotate_pm.rotate_pm(D['ra'], D['dec'], D['pmra'],
                                                 D['pmdec'], rapol, decpol,
                                                 ra_ref)

    phi1c = clip_phi1(S['orfi1'])
    S['dpm1'] = S['pmfi1'] - PM1_I(phi1c)
    S['dpm2'] = S['pmfi2'] - PM2_I(phi1c)
    S['dfi2'] = S['orfi2'] - TRACK_I(phi1c)
    S['dm_pred'] = DM_I(phi1c)
    del phi1c

    S['bhb_sel'] = betw(gi0, -0.42, 0.05)
    S['bhb_subset'] = betw(gi0, -.43, 0.04)
    S['rgb_subset'] = betw(gi0, .24, 1.35)

    dm_cmd = np.zeros(len(i)) + np.nan
    dm_cmd[S['bhb_subset']] = (i - ei - BHB_ABS_M(gi0))[S['bhb_subset']]
    dm_cmd[S['rgb_subset']] = (i - ei - RGB_ABS_M(gi0))[S['rgb_subset']]
    S['dm_cmd'] = dm_cmd
    S['ddm'] = dm_cmd - S['dm_pred']

    S['rgb_sel'] = betw(gi0, 0.7, 1.25) & (g < 22) & (i < 22)
    del gi0, eg, ei
    S['dm_sel'] = betw(S['ddm'], DM_PAD1, DM_PAD2)
    S['pm_sel'] = (betw(S['dpm1'], -PM_PAD, PM_PAD)
                   & betw(S['dpm2'], -PM_PAD, PM_PAD))
    S['plx_sel'] = (D['parallax'] < (1. / 10**(S['dm_pred'] / 5. - 2) +
                                     PLX_SYS + 2 * D['parallax_error']))
    S['delve_rgb_sel'] = (S['plx_sel'] & S['dm_sel'] & S['pm_sel']
                          & S['rgb_sel'])
    S['delve_bhb_sel'] = (S['plx_sel'] & S['dm_sel'] & S['pm_sel']
                          & S['bhb_sel'])
    S['track_sel'] = betw(S['dfi2'], -TRACK_PAD, TRACK_PAD)

    if 'vgsr' in D:
        S['drv'] = D['vgsr'] - RV_I(clip_phi1(S['orfi1']))
        S['rv_sel'] = betw(S['drv'], -RV_PAD, RV_PAD)
        S['feh_sel'] = D['feh50'] < FEH_MAX + D['feh_std']
    return S
