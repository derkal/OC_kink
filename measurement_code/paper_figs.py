import os
import sys
sys.path.append('../plotting_config/')
import astropy.table as atpy  # noqa
import matplotlib.pyplot as plt  # noqa
from astrolibpy import sphere_rotate  # noqa
from stream_globals import rapol, decpol, ra_ref  # noqa
from astrolibpy.idlplotInd import tvhist2d, oplot, plot  # noqa
import numpy as np  # noqa
from hook_splines import TRACK_I, RV_I  # noqa
from astrolibpy import correct_pm  # noqa
import xplotter  # noqa
import matplotlib.patches as mapa  # noqa
import matplotlib.gridspec as gridspec  # noqa
import release_io  # noqa
import oc_selection  # noqa
from oc_selection import betw  # noqa

import plot_preamb as pp  # noqa

pp.run()

os.makedirs('plots', exist_ok=True)

# RR Lyrae catalogue written by rrl_map.py (run it before this script)
RRL_T = atpy.Table().read(
    os.path.join(release_io.DATA_DIR, 'oc_kink_rrl.fits'))

# DELVE x Gaia around the kink with S5 spectroscopy attached;
# in live mode this also writes the public parquet cache
D = release_io.get_delve()

# all selections come from the shared module (see oc_selection.py).
# Everything in the paper (the DELVE figure, the released catalogues
# and the spectroscopic member sample used in the dynamical fits) is
# selected on the DELVE DR3 photometry.
SEL = oc_selection.compute(D)
orfi1, orfi2 = SEL['orfi1'], SEL['orfi2']
bhb_sel = SEL['bhb_sel']
delve_rgb_sel = SEL['delve_rgb_sel']
track_sel = SEL['track_sel']
rv_sel, feh_sel = SEL['rv_sel'], SEL['feh_sel']

# BHB analogue of delve_sel: the same parallax/DM/PM cuts, but on the
# BHB ridge line. delve_sel itself contains the RGB colour cut, so
# (delve_sel & bhb_sel) is empty by construction and must not be used.
delve_bhb_sel = SEL['delve_bhb_sel']
clip_range = oc_selection.CLIP_RANGE
track_pad = oc_selection.TRACK_PAD
rv_pad = oc_selection.RV_PAD

# ---- released catalogues ----
memb_ind = (feh_sel & delve_rgb_sel) | (delve_bhb_sel & np.isfinite(D['vgsr']))
memb_T = atpy.Table(D)[memb_ind]
memb_T['phi1'] = orfi1[memb_ind]
memb_T['phi2'] = orfi2[memb_ind]
memb_T['rv_sel'] = rv_sel[memb_ind]
memb_T['track_sel'] = track_sel[memb_ind]
memb_T['bhb_sel'] = bhb_sel[memb_ind]
memb_T['rgb_sel'] = ~bhb_sel[memb_ind]
print('NMEMB', len(memb_T))
release_io.save_catalog(
    'oc_kink_s5_members', memb_T,
    'S5 spectroscopic members of the OC stream used in the dynamical '
    'fits: CMD/PM/DM/parallax selection on DELVE DR3 photometry plus '
    '[Fe/H]<-1.5+err. The rv_sel column flags |vgsr-RV(phi1)|<30 km/s '
    'and track_sel flags |phi2-track(phi1)|<1.5 deg; neither is applied')

rgb_T = atpy.Table(D)[delve_rgb_sel]
rgb_T['phi1'] = orfi1[delve_rgb_sel]
rgb_T['phi2'] = orfi2[delve_rgb_sel]
print('NDELVERGB', len(rgb_T))
release_io.save_catalog(
    'oc_kink_delve_rgb', rgb_T,
    'DELVE DR3 x Gaia DR3 RGB candidate members of the OC stream: CMD, '
    'proper motion, distance modulus and parallax selection in the kink '
    'region -102<phi1<-48, |phi2|<21 deg')

# K23 best-fit model; construct the derived columns
# (phi1, phi2, vgsr, r_min_LMC) required by the plotting below
fp = release_io.get_oc_model()
fp['phi1'], fp['phi2'] = sphere_rotate.sphere_rotate(fp['ra'], fp['dec'],
                                                     rapol, decpol, ra_ref)
fp['vgsr'] = correct_pm.correct_vel(fp['ra'], fp['dec'], fp['vlos'])
fp['r_min_LMC'] = fp['rmin_LMC']

radecs, epochs, names = release_io.get_field_centres()
# the same K23 model is used for the top panel of fig 1
bf1, bf2 = fp['phi1'], fp['phi2']

phi1_tit = r'$\phi_1$ [deg]'
phi2_tit = r'$\phi_2$ [deg]'
xlim1_1 = -105
xlim1_2 = 140
xlim2_1 = -100
xlim2_2 = -50
ylim1 = -19.99
ylim2 = 19.99
# Figure 1: Top two panels (Koposov+2023 model and RR Lyrae)
# Height (3.0 in) chosen to preserve original panel aspect ratio
plt.close(1)
plt.figure(1, figsize=(7, 3.0))
plt.clf()
gs1 = gridspec.GridSpec(2, 1, hspace=0)

# Top Panel 1: Koposov+2023 model
plt.subplot(gs1[0, 0])
tvhist2d(bf1, bf2, xlim1_1, xlim1_2, ylim1, ylim2, noerase=True)
plt.gca().xaxis.set_major_formatter(plt.NullFormatter())
plt.ylabel(phi2_tit)
plt.text(0, 14, 'Koposov+2023 model')

# Top Panel 2: RR Lyrae
plt.subplot(gs1[1, 0])
plt.plot(RRL_T['phi1'], RRL_T['phi2'], 'k.', markersize=3)
plt.text(0, 14, 'RR Lyrae')
plt.xlim(xlim1_1, xlim1_2)
plt.ylim(ylim1, ylim2)
plt.ylabel(phi2_tit)
plt.axvline(xlim2_1, linestyle='--')
plt.axvline(xlim2_2, linestyle='--')
plt.xlabel(phi1_tit)

plt.tight_layout()
plt.savefig('plots/oc_obs_rrl.pdf')

# Figure: DELVE RGB stars sky plot on the left panel
# and the same DELVE RGB stars sky plot on the right panel with pointing
# field circles overplotted.
plt.close(3)

plt.clf()
fig = plt.figure(3, figsize=(7, 2.5))
gs3 = fig.add_gridspec(1,
                       2,
                       wspace=0.05,
                       bottom=0.12,
                       left=0.07,
                       right=.99,
                       top=.99)

# Left Panel: DELVE RGB stars sky distribution without pointing circles
ax1 = fig.add_subplot(gs3[0, 0])
tvhist2d(
    orfi1,
    orfi2,
    xlim2_1,  # + 0.001,
    xlim2_2,
    ylim1,
    ylim2,
    ind=delve_rgb_sel,
    vmaxfrac=.99,
    xtitle=r'$\phi_1$ [deg]',
    ytitle=r'$\phi_2$ [deg]',
    bins=[int(220 // 5 * .7), 40],
    noerase=True)
# plt.text(-80, 16, 'DELVE RGB stars', color='red')
plt.xlabel(phi1_tit)

# Right Panel: DELVE RGB stars sky distribution with overplotted pointing
# field circles
ax2 = fig.add_subplot(gs3[0, 1], sharey=ax1)
tvhist2d(
    orfi1,
    orfi2,
    xlim2_1,  # + 0.001,
    xlim2_2,
    ylim1,
    ylim2,
    ind=delve_rgb_sel,
    vmaxfrac=.99,
    xtitle=r'$\phi_1$ [deg]',
    bins=[int(220 // 5 * .7), 40],
    noerase=True)
print('NBHB', delve_bhb_sel.sum())
ax2.tick_params(labelleft=False)

# plt.text(-80, 16, 'DELVE RGB stars', color='red')
for ii, (rr, dd) in enumerate(radecs):
    rr, dd = sphere_rotate.sphere_rotate(rr, dd, rapol, decpol, ra_ref)
    if ii == 0:
        lab_it = dict(blue=0, red=0)
    if betw(rr, -90, -75) & betw(dd, -10, 2):
        col = 'blue'
        new_field = True
        label = 'extra $S^5$ OC pointings'
        color = 'blue'
    else:
        col = 'red'
        new_field = False
        label = '$S^5$ pointings'
        color = 'red'

    if lab_it[color] == 0:
        lab_it[color] += 1
    else:
        label = None
    ax2.add_artist(
        mapa.Ellipse((rr, dd),
                     2. / np.cos(dd / 57),
                     2,
                     facecolor='none',
                     edgecolor=color,
                     alpha=1,
                     linewidth=1,
                     label=label))
plt.legend()
# plt.xlabel(phi1_tit)
ax2.set_xticks(ax2.get_xticks(),
               ['' if t == -100 else f'{t:g}' for t in ax2.get_xticks()])
ax1.set_xticks(ax1.get_xticks(),
               ['' if t == -50 else f'{t:g}' for t in ax1.get_xticks()])

plt.tight_layout()
plt.savefig('plots/oc_obs_delve.pdf')

# Figure: S5 spectroscopy
# (Best-fit model sky & Best-fit model vgsr kinematics),
# with pointing field circles overplotted on the left panel
# (Best-fit model sky panel).
# Figure size (7, 2.5) matches the 1x2 panel layout while preserving
# individual panel dimensions (3.5x2.5 inches) and aspect ratios.

plt.close(4)
plt.clf()
fig = plt.figure(4, figsize=(7, 2.5))
gs4 = fig.add_gridspec(1, 2)

# left Panel: Best-fit model phi1 vs Vgsr kinematics plot
# (bottom right panel of bigplot2.pdf)
xgrid = np.linspace(-90, -50, 1000)

ax1 = fig.add_subplot(gs4[0, 0])
xplotter.plot_hist2d_color_alpha(plt.gca(),
                                 x=fp['phi1'][:],
                                 y=fp['vgsr'][:],
                                 z=fp['r_min_LMC'][:],
                                 xmin=xlim2_1,
                                 xmax=xlim2_2,
                                 ymin=-350,
                                 ymax=450,
                                 cmap='turbo',
                                 bins=[100, 100])
plt.xlabel(phi1_tit)
if False:
    oplot(orfi1,
          D['vgsr'],
          ind=track_sel & delve_rgb_sel,
          ps=3,
          markersize=4,
          xtitle=phi1_tit,
          color='lightgrey',
          ytitle='V$_{gsr}$ [km/s]',
          label=r'S$^5$ $\phi_2$/CMD selected RGB')
oplot(orfi1,
      D['vgsr'],
      ind=track_sel & ((delve_rgb_sel & feh_sel) | delve_bhb_sel),
      ps=3,
      markersize=4,
      xtitle=phi1_tit,
      color='black',
      ytitle='V$_{gsr}$ [km/s]',
      label=r'$\phi_2$/CMD/PM/[Fe/H] selected RGB')
oplot(orfi1,
      D['vgsr'],
      ind=track_sel & (delve_bhb_sel),
      ps=3,
      markersize=4,
      xtitle=phi1_tit,
      color='blue',
      ytitle='V$_{gsr}$ [km/s]',
      label=r'$\phi_2$/CMD/PM selected BHB')
oplot(xgrid,
      RV_I(np.clip(xgrid, clip_range[0], clip_range[1])) - rv_pad,
      linestyle='--',
      color='lightgrey',
      label='RV selection',
      zorder=0)
oplot(xgrid,
      RV_I(np.clip(xgrid, clip_range[0], clip_range[1])) + rv_pad,
      linestyle='--',
      color='lightgrey',
      zorder=0)

from matplotlib.legend_handler import HandlerTuple

# empty plots, no labels, so the legend won't pick them up individually
swatches = tuple(
    plt.plot([], [],
             's',
             markerfacecolor=plt.cm.turbo(v),
             alpha=.4,
             markeredgecolor='none')[0] for v in (0.0, 0.25, 0.5, 0.75, 1.0))

h, l = plt.gca().get_legend_handles_labels()
plt.legend(h + [swatches],
           l + ["Koposov23 prediction"],
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
           handlelength=3)

#plt.legend()

# right Panel: Best-fit model sky distribution with S5 RGB members and
# overplotted pointing field circles
ax2 = fig.add_subplot(gs4[0, 1])
xim = xplotter.plot_hist2d_color_alpha(ax2,
                                       x=fp['phi1'][:],
                                       y=fp['phi2'][:],
                                       z=fp['r_min_LMC'][:],
                                       xmin=xlim2_1,
                                       xmax=xlim2_2,
                                       ymin=ylim1,
                                       ymax=ylim2,
                                       cmap='turbo',
                                       bins=[100, 100])[0]

plot(orfi1,
     orfi2,
     ind=(feh_sel
          & delve_rgb_sel & rv_sel),
     ps=3,
     color='black',
     markersize=4,
     xr=[xlim2_1, xlim2_2],
     yr=[ylim1, ylim2],
     noerase=True,
     zorder=10,
     label='RV/CMD/PM selected RGB')

oplot(orfi1,
      orfi2,
      ind=delve_bhb_sel & rv_sel,
      ps=3,
      color='blue',
      markersize=4,
      xr=[xlim2_1, xlim2_2],
      yr=[ylim1, ylim2],
      zorder=10,
      label='RV/CMD/PM selected BHB')

for ii, (rr, dd) in enumerate(radecs):
    rr, dd = sphere_rotate.sphere_rotate(rr, dd, rapol, decpol, ra_ref)
    ax2.add_artist(
        mapa.Ellipse((rr, dd),
                     2. / np.cos(dd / 57),
                     2,
                     facecolor='none',
                     edgecolor='black',
                     alpha=0.5,
                     linewidth=.5))
plt.xlabel(phi1_tit)
plt.ylabel(phi2_tit)
oplot(xgrid,
      TRACK_I(np.clip(xgrid, clip_range[0], clip_range[1])) - track_pad,
      linestyle='--',
      color='lightgrey',
      zorder=0)
oplot(xgrid,
      TRACK_I(np.clip(xgrid, clip_range[0], clip_range[1])) + track_pad,
      linestyle='--',
      color='lightgrey',
      zorder=0,
      label='track selection')
plt.legend(loc='upper left')
# plt.text(-80, 16, 'Best-fit model')
print('BHB', (track_sel & rv_sel & delve_bhb_sel).sum())
print('RGB', (track_sel & rv_sel & feh_sel & delve_rgb_sel).sum())
if True:
    ax_pos = ax2.get_position()
    cax = fig.add_axes([
        ax_pos.x0 + ax_pos.width * .74, ax_pos.y0 + ax_pos.height * .25,
        ax_pos.width * .35, ax_pos.height * .05
    ])
    bar = fig.colorbar(
        xim,
        #   ax=ax1,
        cax=cax,
        orientation='horizontal',
        label='closest LMC distance')

plt.tight_layout()
plt.savefig('plots/oc_obs_s5.pdf')
