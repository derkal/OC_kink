import os
import sys
sys.path.append('../plotting_config')
import astropy.table as atpy
from astrolibpy import sphere_rotate
from astrolibpy import rotate_pm
from astrolibpy import correct_pm
import numpy as np
from astrolibpy.idlplotInd import plot, oplot
from stream_globals import rapol, decpol, ra_ref
import matplotlib.pyplot as plt
from hook_splines import PM1_I, PM2_I, DM_I, TRACK_I
import release_io

import plot_preamb  # noqa

plot_preamb.run()

os.makedirs('plots', exist_ok=True)


def betw(x, x1, x2):
    return (x >= x1) & (x < x2)


def rotate_err(ra, dec, pmra, pmdec, pmra_error, pmdec_error, pmra_pmdec_corr):
    dx = 1e-3
    pm1_0, pm2_0 = rotate_pm.rotate_pm(ra, dec, pmra, pmdec, rapol, decpol,
                                       ra_ref)
    pm1_1, pm2_1 = rotate_pm.rotate_pm(ra, dec, pmra + dx, pmdec, rapol,
                                       decpol, ra_ref)
    pm1_2, pm2_2 = rotate_pm.rotate_pm(ra, dec, pmra, pmdec + dx, rapol,
                                       decpol, ra_ref)
    mat = np.array([[(pm1_1 - pm1_0) / dx, (pm1_2 - pm1_0) / dx],
                    [(pm2_1 - pm2_0) / dx, (pm2_2 - pm2_0) / dx]])

    C = np.array([[pmra_error**2, pmra_error * pmdec_error * pmra_pmdec_corr],
                  [
                      pmra_error * pmdec_error * pmra_pmdec_corr,
                      pmdec_error * pmdec_error
                  ]])
    N = len(ra)
    Cret = np.zeros((2, 2, N))
    for i in range(N):
        Cret[:, :, i] = mat[:, :, i] @ C[:, :, i] @ mat[:, :, i].T
    return Cret[0, 0, :]**.5, Cret[1, 1, :]**.5


dm_pad = 0.5
# RRL parent catalogue (with SFD ebv attached); in live mode this also
# writes the public parquet cache
tab = release_io.get_rrl_parent()
pm_err = np.sqrt(tab['pmra_error'] * tab['pmdec_error'])
ebv = np.asarray(tab['ebv'])
dm = tab['phot_g_mean_mag'] - 0.03 - 2.27 * ebv - (.32 * (-2) + 1.11)

ra, dec, pmra, pmdec = tab['ra'], tab['dec'], tab['pmra'], tab['pmdec']
origin = tab['origin']
orfi1, orfi2 = sphere_rotate.sphere_rotate(ra, dec, rapol, decpol, ra_ref)
dfi2 = orfi2 - TRACK_I(orfi1)
pmfi1, pmfi2 = rotate_pm.rotate_pm(ra, dec, pmra, pmdec, rapol, decpol, ra_ref)
# epmfi1, epmfi2 = rotate_err(ra, dec, pmra, pmdec, tab['pmra_error'],
#                            tab['pmdec_error'], tab['pmra_pmdec_corr'])
xpmra, xpmdec = correct_pm.correct_pm(ra, dec, pmra, pmdec, 10**(dm / 5. - 2))
xpmfi1_ref, xpmfi2_ref = rotate_pm.rotate_pm(ra, dec, xpmra, xpmdec, rapol,
                                             decpol, ra_ref)

dpm1 = pmfi1 - PM1_I(np.clip(orfi1, -90, 120))
dpm2 = pmfi2 - PM2_I(np.clip(orfi1, -90, 120))
ddm = dm - DM_I(orfi1)

xgrid = np.linspace(-100, 130)
pm1g = PM1_I(xgrid)
pm2g = PM2_I(xgrid)
fi2g = TRACK_I(xgrid)
pmrag, pmdecg = rotate_pm.rotate_pm(xgrid,
                                    fi2g,
                                    pm1g,
                                    pm2g,
                                    rapol,
                                    decpol,
                                    ra_ref,
                                    revert=True)
rag, decg = sphere_rotate.sphere_rotate(xgrid,
                                        fi2g,
                                        rapol,
                                        decpol,
                                        ra_ref,
                                        revert=True)
distg = 10**(DM_I(xgrid) / 5. - 2)
xpmrag, xpmdecg = correct_pm.correct_pm(rag, decg, pmrag, pmdecg, distg)
pmfi1_ref, pmfi2_ref = rotate_pm.rotate_pm(rag, decg, xpmrag, xpmdecg, rapol,
                                           decpol, ra_ref)
pmpad = .7
pm_sel = (dpm1**2 + dpm2**2) < pmpad**2
# pm_sel = (np.abs(dpm1) < pmpad) & (np.abs(dpm2) < pmpad)
ms = .7
plot(orfi1,
     orfi2,
     ps=3,
     ind=pm_sel & betw(ddm, -dm_pad, dm_pad),
     markersize=ms,
     xr=[-120, 140],
     yr=[-40, 40],
     ytitle=r'$\phi_2$ [deg]',
     xtitle=r'$\phi_1$ [deg]')
# released catalogue: Gaia RRL only, over the phi1 range of fig 1
xind = (pm_sel & betw(ddm, -dm_pad, dm_pad) & (origin == '1GAIA')
        & betw(orfi1, -105, 140))
print('NRRL', xind.sum())
release_io.save_catalog(
    'oc_kink_rrl',
    atpy.Table({
        'source_id': tab['source_id'][xind],
        'ra': ra[xind],
        'dec': dec[xind],
        'phi1': orfi1[xind],
        'phi2': orfi2[xind],
        'dm': dm[xind]
    }), 'Gaia DR3 RR Lyrae candidate members of the OC stream selected by '
    'proper motion and distance modulus around the K23 spline '
    'extrapolation, -105<phi1<140 (bottom panel of fig 1)')
plt.gcf().set_size_inches(3.37, 3.37 * .5)
plt.tight_layout()
plt.savefig('plots/rrl.pdf')

track_pad = 1.5
pm_pad = .8
plot(orfi1,
     dm,
     ind=betw(dfi2, -track_pad, track_pad)
     & betw(dpm2, -pm_pad, pm_pad)
     & betw(dpm1, -pm_pad, pm_pad),
     ps=3,
     yr=[15.5, 20],
     xr=[-100, 130],
     markersize=2,
     xtitle=r'$\phi_1$ [deg]',
     ytitle='dm')
plt.gcf().set_size_inches(3.37, 3.37 * .7)
plt.tight_layout()
plt.savefig('plots/rrl_dm.pdf')

plot(orfi1,
     dm,
     ind=betw(dfi2, -track_pad, track_pad)
     & betw(dpm2, -pm_pad, pm_pad)
     & betw(dpm1, -pm_pad, pm_pad),
     ps=3,
     yr=[14, 20],
     markersize=1,
     xtitle=r'$\phi_1$ [deg]',
     ytitle='dm')

oplot(xgrid, DM_I(np.clip(xgrid, -90, 120)) - dm_pad, color='grey')
oplot(xgrid,
      DM_I(np.clip(xgrid, -90, 120)),
      color='grey',
      thick=0.3,
      linestyle='--')
oplot(xgrid, DM_I(np.clip(xgrid, -90, 120)) + dm_pad, color='grey')
plt.gcf().set_size_inches(3.37, 3.37 * .7)
plt.tight_layout()
plt.savefig('plots/rrl_dm_mod.pdf')
