"""Snapshot history of the best-fit Orphan-Chenab stream model, with LMC diagnostics.

Re-runs the stream model of lhood_local_tango_MLMC_KDE_C_all.py (same potential, same
progenitor orbit, same Chen+25 seeds with rng seed 0, same moving progenitor potential)
but integrates all particles in lock-step on a fine time grid (default 1 Myr) and writes
a snapshot every dt_snap (default 10 Myr) to an HDF5 file.

Per snapshot and per particle it stores
  pos, vel        position / velocity in the MW-centred frame (Galactocentric x,y,z aligned
                  with the disk, i.e. the frame the model is integrated in)
  dv_LMC          cumulative velocity kick from the LMC = int a_LMC dt, with a_LMC the direct
                  force of the (moving) LMC only; the MW reflex (frame) acceleration is NOT
                  included
  d_min, t_min    closest distance to the LMC centre up to this snapshot and when it happened
  id              particle ID (column index, identical in every snapshot; also particles/id)
  psi             unwrapped in-plane angle relative to the progenitor (as unwrap_stream_angle)
  Phi_MW, E_MW    MW potential and specific energy 0.5 v^2 + Phi_MW(x) (MW potential only,
                  no LMC / progenitor / reflex terms)
Before release a star "rides" with the progenitor: kicks and closest approach are
accumulated along the progenitor orbit (at the progenitor-trajectory resolution, ~0.2 Myr)
and inherited by the star at its stripping time, then accumulated along the star's own orbit
on the fine grid (trapezoidal rule for kicks, sampled minimum for d_min).
Particles not yet released at a snapshot are NaN.

The group OC_members stores the membership probability p_mem of each OC kink star
(oc_stars_18092026/oc_kink_s5_members.fits) computed with L.logL_calculator for the present-day
stream, exactly as in L.eval_logL, plus all catalogue columns of the stars with p_mem > P_CUT.

All orbits are integrated and returned in double precision (agama's default trajectory
output is float32) and stored as float64 by default.

Units: kpc, km/s, Msun; time in kpc/(km/s) (= 0.9778 Gyr), t=0 is the present day.

Usage (from the Triaxial_MW directory, so that the data files of the likelihood module load):
    python stream_snapshots_LMC.py [--out stream_snapshots_LMC.h5] [--dt-snap 10] [--dt-fine 1]
"""
import argparse
import os
import time as _time

import numpy as np
import h5py
import agama
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_trapezoid

import lhood_local_tango_MLMC_KDE_C_all as L

GYR = 1.0227          # time units per Gyr
MYR = GYR / 1000.
P_CUT = 0.9           # OC kink stars with a membership probability above this go into OC_members/high_p

PARAM_NAMES = ['phi2_prog', 'dist_prog', 'pm1_prog', 'pm2_prog', 'vhel_prog', 'vc_30', 'rs_NFW',
               'gamma_NFW', 'beta_NFW', 'alpha_NFW', 'q_in', 'q_NFW', 'p_NFW', 'rs_shape', 'x_NFW',
               'y_NFW', 'z_NFW', 'psi_NFW', 'M_LMC', 'rs_LMC', 'rmax_LMC', 'pmra_lmc', 'pmdec_lmc',
               'vhel_lmc', 'dist_lmc', 'lambda_df', 'f_bg', 'sigma_track', 'sigma_dm', 'sigma_pm1',
               'sigma_pm2', 'sigma_vr']

BEST_FIT = np.array([
-1.20644592e+00,  1.84767882e+01,  4.21768879e+00,  1.92190363e+00,
        6.74472909e+01,  1.77882100e+02,  3.56736606e+01,  1.34633482e+00,
        2.02540428e+00,  5.31715062e-01,  1.92982348e+00,  4.73385232e-01,
        1.27534906e+00,  1.18954799e+00,  6.65700798e-01,  1.54976082e-01,
        6.93039444e-01,  3.64503160e-01,  6.81629846e+10,  3.29261083e+00,
        9.24810443e+01,  1.90627863e+00,  2.28164483e-01,  2.64396902e+02,
        4.94360420e+01,  2.87468996e+00,  2.41363246e-01,  4.36947708e-02,
        3.00081490e-02,  6.02692838e-02,  2.27848393e-02,  3.98837422e+00])


def build_model(params, time_total=4.*GYR, M_prog=2e7):
    """Potentials and progenitor/LMC set-up exactly as in L.eval_logL."""
    p = dict(zip(PARAM_NAMES, params))
    alpha_e, beta_e, gamma_e = L.short_axis_to_euler([p['x_NFW'], p['y_NFW'], p['z_NFW']], p['psi_NFW'])
    potMW = L.makemw(p['vc_30'], p['rs_NFW'], p['gamma_NFW'], p['beta_NFW'], p['alpha_NFW'],
                     p['q_in'], p['q_NFW'], p['p_NFW'], alpha_e, beta_e, gamma_e, p['rs_shape'])

    pos_dwarf, vel_dwarf = L.pos6d_from_obs(0., p['phi2_prog'], p['dist_prog'], p['pm1_prog'],
                                            p['pm2_prog'], p['vhel_prog'], R_phi12_radec=L.R_phi12_radec)
    pos_LMC, vel_LMC = L.pos6d_from_obs(78.76, -69.19, p['dist_lmc'], p['pmra_lmc'], p['pmdec_lmc'],
                                        p['vhel_lmc'], R_phi12_radec=np.diag([1, 1, 1]))
    pos6d_dwarf = np.hstack([pos_dwarf, vel_dwarf])
    pos6d_LMC = np.hstack([pos_LMC, vel_LMC])

    potMWLMC, trajLMC = L.create_potTotal(potMW, time_total, p['M_LMC'], p['rs_LMC'],
                                          p['rmax_LMC'], p['lambda_df'], pos6d_LMC)
    # agama flattens nested composites: [MW components..., moving LMC, uniform acceleration]
    potLMCm, potacc = potMWLMC[len(potMWLMC) - 2], potMWLMC[len(potMWLMC) - 1]
    assert len(potMWLMC) == len(potMW) + 2

    pot_sat_initial = agama.Potential(type='Plummer', mass=M_prog, scaleRadius=0.5)
    pot_sat_final = agama.Potential(type='Plummer', mass=0, scaleRadius=0.5)
    prog_pot = agama.Potential(agama.Potential(potential=pot_sat_initial, scale=[[-time_total, 1, 1], [0, 0, 1]]),
                               agama.Potential(potential=pot_sat_final, scale=[[-time_total, 0, 1], [0, 1, 1]]))

    # LMC centre exactly as agama interpolates it (Hermite cubic spline through t, x, v)
    lmc_spl = [agama.Spline(trajLMC[:, 0], trajLMC[:, 1+i], der=trajLMC[:, 4+i]) for i in range(3)]

    return dict(potMW=potMW, potMWLMC=potMWLMC, potLMCm=potLMCm, potacc=potacc, prog_pot=prog_pot,
                trajLMC=trajLMC, lmc_spl=lmc_spl, pos6d_dwarf=pos6d_dwarf, pos6d_LMC=pos6d_LMC,
                time_total=time_total, M_prog=M_prog)


def lmc_posvel(model, t):
    t = np.atleast_1d(t)
    pos = np.column_stack([s(t) for s in model['lmc_spl']])
    vel = np.column_stack([s(t, 1) for s in model['lmc_spl']])
    return pos, vel


def lmc_acc(model, x, t):
    """Direct LMC acceleration (no MW reflex term) at points x, times t."""
    return model['potLMCm'].force(x, t=t)


def lmc_dist(model, x, t):
    return np.linalg.norm(x - lmc_posvel(model, t)[0], axis=1)


def running_min(d, t):
    """Running minimum of d along axis 0 and the t at which it was attained."""
    dmin = np.minimum.accumulate(d)
    idx = np.maximum.accumulate(np.where(d <= dmin, np.arange(len(d)), 0))
    return dmin, t[idx]


def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def prog_angle(R, x):
    """In-plane angle of x in the progenitor triad R (same convention as L.unwrap_stream_angle)."""
    return np.arctan2(np.einsum('...j,...j->...', x, R[..., 1, :]),
                      np.einsum('...j,...j->...', x, R[..., 0, :]))


def orbit_traj(pot, ic, timestart, duration, trajsize):
    """agama.orbit wrapper returning a list of (n_i, 6) trajectories."""
    out = agama.orbit(potential=pot, ic=ic, timestart=timestart, time=duration, trajsize=trajsize,
                       verbose=False, separateTime=False, dtype='float64')
    out = np.asarray(out, dtype=object).reshape(-1, 2)
    return [np.asarray(o, float).reshape(-1, 6) for o in out[:, 1]]


def write_high_p(goc, p_mem, p_cut=None):
    """(Re)write OC_members/high_p in the group goc: every catalogue column of the stars with p_mem > p_cut
    (default P_CUT). Returns the selection."""
    p_cut = P_CUT if p_cut is None else p_cut
    if 'high_p' in goc:
        del goc['high_p']
    goc.attrs['p_cut'] = p_cut
    hi = p_mem > p_cut
    for name in L.oc_arr.dtype.names:
        goc.create_dataset('high_p/' + name, data=np.asarray(L.oc_arr[name])[hi])
    for name, arr in dict(phi1_rot=L.phi1_oc, phi2_rot=L.phi2_oc, pm1=L.pm1_oc, pm2=L.pm2_oc, p_mem=p_mem).items():
        goc.create_dataset('high_p/' + name, data=np.asarray(arr)[hi])
    return hi


def run(params, fileout, dt_snap_myr=10., dt_fine_myr=1., num_particles=np.int64(4e4+2),
        dtype='f8', seed=0, verbose=True, final_only=False, attrs=None, members=True):
    """Integrate the stream and write fileout. final_only=True stores only the present-day
    particle state (group final/, indexed [particle]) instead of every snapshot; the progenitor
    and LMC orbits are still stored at the snapshot cadence. attrs: extra root attributes.
    members=False (fits without the kink stars): skip OC_members and record only the track
    (spline) likelihood terms as root attributes logL_track..logL_vr and their sum logL_spline."""
    tic = _time.time()
    model = build_model(params)
    T = model['time_total']
    potMWLMC, potMW = model['potMWLMC'], model['potMW']

    # ---- fine and snapshot time grids ------------------------------------------------------
    n_fine = int(round(T / (dt_fine_myr*MYR)))
    n_sub = int(round(dt_snap_myr / dt_fine_myr))
    if n_fine % n_sub:
        raise ValueError('time_total must be an integer number of snapshot intervals')
    n_snap = n_fine // n_sub + 1
    dt = T / n_fine
    t_fine = -T + dt*np.arange(n_fine + 1)
    t_fine[-1] = 0.
    t_snap = t_fine[::n_sub]

    # ---- progenitor orbit and stream seeds (identical to create_stream_with_history) --------
    time_sat, orbit_sat = agama.orbit(potential=potMWLMC, ic=model['pos6d_dwarf'], time=-T, verbose=False, dtype='float64',
                                      trajsize=num_particles//2)
    time_sat, orbit_sat = time_sat[::-1], orbit_sat[::-1]
    ic_stream = L.create_ic_chen25(np.random.default_rng(seed), potMWLMC, orbit_sat[:-1],
                                   model['M_prog'], time_sat[:-1], -T)
    time_seed = np.repeat(time_sat[:-1], 2)
    Np = len(ic_stream)
    pot_tot = agama.Potential(potMWLMC, agama.Potential(potential=model['prog_pot'],
                                                        center=np.column_stack([time_sat, orbit_sat])))

    # ---- LMC history of the progenitor on its own trajectory grid ---------------------------
    dvp = cumulative_trapezoid(lmc_acc(model, orbit_sat[:, :3], time_sat), time_sat, axis=0, initial=0)
    dminp, tminp = running_min(lmc_dist(model, orbit_sat[:, :3], time_sat), time_sat)
    iseed = np.repeat(np.arange(len(time_sat) - 1), 2)     # progenitor index at each release

    # progenitor triad on the fine grid (for psi)
    prog_spl = CubicSpline(time_sat, orbit_sat, axis=0)
    R_fine = L.get_rot_mat(*prog_spl(t_fine).T)[0]
    R_seed = L.get_rot_mat(*orbit_sat[:-1].T)[0][iseed]

    # ---- release: move each seed from t_strip to the next fine-grid time t_g -----------------
    g = np.ceil((time_seed - t_fine[0]) / dt - 1e-6).astype(int)
    g = np.clip(g, 0, n_fine)
    gap = t_fine[g] - time_seed
    xv = ic_stream.copy()
    off = gap > 1e-6*dt
    if off.any():
        xv[off] = np.vstack([w[-1] for w in orbit_traj(pot_tot, ic_stream[off], time_seed[off], gap[off], 2)])

    a_s = lmc_acc(model, ic_stream[:, :3], time_seed)
    a_g = lmc_acc(model, xv[:, :3], t_fine[g])
    dv = dvp[iseed] + 0.5*(a_s + a_g)*gap[:, None]
    dv_strip = dvp[iseed].copy()

    dmin, tmin = dminp[iseed].copy(), tminp[iseed].copy()
    for x_, t_ in ((ic_stream[:, :3], time_seed), (xv[:, :3], t_fine[g])):
        d_ = lmc_dist(model, x_, t_)
        better = d_ < dmin
        dmin[better], tmin[better] = d_[better], t_[better]
    dmin_strip, tmin_strip = dminp[iseed].copy(), tminp[iseed].copy()

    ang_s = prog_angle(R_seed, ic_stream[:, :3])
    ang = prog_angle(R_fine[g], xv[:, :3])
    psi = ang_s + wrap(ang - ang_s)

    # ---- output file -----------------------------------------------------------------------
    # written under a temporary name and renamed when complete, so that an existing file is only
    # replaced by a finished one (and a file that is open elsewhere, e.g. in a notebook, can be replaced)
    h5 = h5py.File(fileout + '.tmp', 'w')
    h5.attrs['description'] = __doc__
    h5.attrs['units'] = 'kpc, km/s, Msun, time in kpc/(km/s) = 0.9778 Gyr; t=0 is today'
    h5.attrs['frame'] = 'MW-centred (non-inertial) Galactocentric Cartesian x,y,z aligned with the disk'
    for k, v in dict(time_total=T, M_prog=model['M_prog'], num_particles=Np, seed=seed,
                     dt_snap=dt_snap_myr*MYR, dt_fine=dt, dt_snap_Myr=dt_snap_myr,
                     dt_fine_Myr=dt_fine_myr, Gyr_in_time_units=GYR).items():
        h5.attrs[k] = v
    h5.attrs['final_only'] = final_only
    for k, v in (attrs or {}).items():
        h5.attrs[k] = v
    h5.create_dataset('params', data=np.asarray(params, float))
    h5['params'].attrs['names'] = PARAM_NAMES
    h5.create_dataset('time', data=t_snap)
    h5.create_dataset('time_Gyr', data=t_snap/GYR)

    gp = h5.create_group('particles')
    gp.create_dataset('id', data=np.arange(Np, dtype=np.int32))
    gp['id'].attrs['description'] = ('particle ID = column index in every snapshots/* array; same particle '
                                     'in all snapshots. Pairs 2i (trailing) and 2i+1 (leading) share a release time')
    gp.create_dataset('t_strip', data=time_seed)
    gp.create_dataset('arm', data=np.tile(np.array([0, 1], np.int8), Np//2))
    gp['arm'].attrs['description'] = '0 = trailing (outer Lagrange point), 1 = leading (inner)'
    gp.create_dataset('xv_strip', data=ic_stream)
    gp.create_dataset('dv_LMC_strip', data=dv_strip)
    gp.create_dataset('d_min_strip', data=dmin_strip)
    gp.create_dataset('t_min_strip', data=tmin_strip)
    gp.attrs['description'] = 'per-particle constants; *_strip = values inherited from the progenitor at t_strip'

    if final_only:
        gs = h5.create_group('final')
        gs.attrs['description'] = 'present-day (t=0) state, arrays indexed [particle(, xyz)]; particle ID = index'
    else:
        gs = h5.create_group('snapshots')
        gs.attrs['description'] = ('arrays indexed [snapshot, particle(, xyz)]; the particle axis is the same in '
                                   'every snapshot (particle ID = column index); NaN = not yet stripped')
    gs.create_dataset('id', data=np.arange(Np, dtype=np.int32))
    gs['id'].attrs['description'] = 'particle ID of each column (identical to particles/id)'
    kw = dict(dtype=dtype, compression='gzip', compression_opts=4, shuffle=True, fillvalue=np.nan)
    shapes = dict(pos=3, vel=3, dv_LMC=3, d_min=0, t_min=0, psi=0, Phi_MW=0, E_MW=0)
    dsets = {}
    for name, nc in shapes.items():
        shp = (Np, nc) if nc else (Np,)
        if final_only:
            dsets[name] = gs.create_dataset(name, shape=shp, **kw)
        else:
            dsets[name] = gs.create_dataset(name, shape=(n_snap,) + shp, chunks=(1,) + shp, **kw)
    descr = dict(pos='kpc', vel='km/s', dv_LMC='km/s, cumulative kick from the direct LMC force (no MW reflex)',
                 d_min='kpc, closest distance to the LMC centre up to this snapshot',
                 t_min='time of closest approach to the LMC', psi='rad, unwrapped angle relative to progenitor',
                 Phi_MW='(km/s)^2, MW potential at pos', E_MW='(km/s)^2, 0.5 |vel|^2 + Phi_MW')
    for name, d in descr.items():
        dsets[name].attrs['description'] = d

    # closest stripped particle to the LMC centre at every snapshot (stored in all modes)
    xL_snap = lmc_posvel(model, t_snap)[0]
    d_stream_snap = np.full(n_snap, np.nan)
    id_stream_snap = np.full(n_snap, -1, dtype=np.int32)

    def write_snapshot(isnap, alive):
        idx = np.where(alive)[0]
        if len(idx):
            d_ = np.linalg.norm(xv[idx, :3] - xL_snap[isnap], axis=1)
            d_stream_snap[isnap], id_stream_snap[isnap] = d_.min(), idx[np.argmin(d_)]
        if final_only and isnap != n_snap - 1:
            return
        Phi = potMW.potential(xv[idx, :3])
        out = dict(pos=xv[idx, :3], vel=xv[idx, 3:], dv_LMC=dv[idx],
                   d_min=dmin[idx], t_min=tmin[idx], psi=psi[idx], Phi_MW=Phi,
                   E_MW=0.5*np.sum(xv[idx, 3:]**2, axis=1) + Phi)
        for name, arr in out.items():
            full = np.full(dsets[name].shape if final_only else dsets[name].shape[1:], np.nan, dtype=dtype)
            full[idx] = arr
            if final_only:
                dsets[name][...] = full
            else:
                dsets[name][isnap] = full

    # ---- lock-step integration ---------------------------------------------------------------
    alive = g == 0
    write_snapshot(0, alive)
    for k in range(n_snap - 1):
        j0, j1 = k*n_sub, (k+1)*n_sub
        new = (g > j0) & (g < j1)
        sel = np.where(alive | new)[0]
        jstart = np.where(alive[sel], j0, g[sel])
        trajs = orbit_traj(pot_tot, xv[sel], t_fine[jstart], t_fine[j1] - t_fine[jstart], j1 - jstart + 1)

        # (n_sel, n_sub+1, 6) on fine indices j0..j1, NaN before release
        W = np.full((len(sel), n_sub + 1, 6), np.nan)
        for i, w in enumerate(trajs):
            W[i, n_sub + 1 - len(w):] = w
        valid = np.isfinite(W[:, :, 0])
        vi, vm = np.nonzero(valid)
        tv = t_fine[j0 + vm]
        X = W[vi, vm, :3]
        A = np.full((len(sel), n_sub + 1, 3), np.nan)
        A[vi, vm] = lmc_acc(model, X, tv)
        D = np.full((len(sel), n_sub + 1), np.inf)
        D[vi, vm] = lmc_dist(model, X, tv)
        ANG = np.full((len(sel), n_sub + 1), np.nan)
        ANG[vi, vm] = prog_angle(R_fine[j0 + vm], X)

        # trapezoidal kicks over consecutive valid samples
        pair = valid[:, 1:] & valid[:, :-1]
        dv[sel] += np.sum(np.where(pair[:, :, None], 0.5*(A[:, 1:] + A[:, :-1]), 0.), axis=1)*dt
        # closest approach
        m = np.argmin(D, axis=1)
        dm = D[np.arange(len(sel)), m]
        better = dm < dmin[sel]
        dmin[sel[better]] = dm[better]
        tmin[sel[better]] = t_fine[j0 + m[better]]
        # unwrapped angle
        psi[sel] += np.sum(np.where(pair, wrap(ANG[:, 1:] - ANG[:, :-1]), 0.), axis=1)

        xv[sel] = W[:, -1]
        alive |= new | (g == j1)
        write_snapshot(k + 1, alive)
        if verbose and (k % 20 == 0 or k == n_snap - 2):
            print('snapshot %d/%d  t=%.3f Gyr  N_alive=%d  [%.0f s]' %
                  (k + 1, n_snap - 1, t_fine[j1]/GYR, alive.sum(), _time.time() - tic), flush=True)

    # ---- progenitor and LMC at the snapshot cadence -------------------------------------------
    gprog = h5.create_group('progenitor')
    gprog.attrs['description'] = ('progenitor orbit (no self-gravity, in MW+LMC) and its LMC history; '
                                  'the full-resolution trajectory is in full_*')
    xp = prog_spl(t_snap)
    ip = np.clip(np.searchsorted(time_sat, t_snap - 1e-9*dt), 0, len(time_sat) - 1)
    Phip = potMW.potential(xp[:, :3])
    for name, arr in dict(time=t_snap, pos=xp[:, :3], vel=xp[:, 3:], Phi_MW=Phip,
                          E_MW=0.5*np.sum(xp[:, 3:]**2, axis=1) + Phip,
                          dv_LMC=CubicSpline(time_sat, dvp)(t_snap),
                          d_min=dminp[ip], t_min=tminp[ip],
                          full_time=time_sat, full_xv=orbit_sat, full_dv_LMC=dvp,
                          full_d_min=dminp, full_t_min=tminp).items():
        gprog.create_dataset(name, data=arr)

    glmc = h5.create_group('LMC')
    glmc.attrs['description'] = 'LMC centre relative to the MW centre (the moving-LMC trajectory used by the potential)'
    posL, velL = lmc_posvel(model, t_snap)
    glmc.create_dataset('time', data=t_snap)
    glmc.create_dataset('pos', data=posL)
    glmc.create_dataset('vel', data=velL)
    glmc.create_dataset('d_stream', data=d_stream_snap)
    glmc['d_stream'].attrs['description'] = ('kpc, distance from the LMC centre to the closest stripped stream '
                                             'particle at each snapshot time')
    glmc.create_dataset('id_stream', data=id_stream_snap)
    glmc['id_stream'].attrs['description'] = 'particle ID of that closest particle (-1 = none stripped yet)'
    glmc.create_dataset('traj_ode', data=model['trajLMC'])
    glmc['traj_ode'].attrs['description'] = 'native ODE output (t, x, y, z, vx, vy, vz) that the spline interpolates'
    p = dict(zip(PARAM_NAMES, params))
    glmc.attrs['M_LMC_within_20kpc'] = p['M_LMC']
    glmc.attrs['rs_LMC'] = p['rs_LMC']
    glmc.attrs['rmax_LMC'] = p['rmax_LMC']

    # ---- OC member probabilities from the likelihood, exactly as in L.eval_logL ----------------
    xs = xv[np.abs(psi) < np.pi]
    phi1, phi2, dist, pm1, pm2, vgsr = L.obs_from_pos6d(xs[:, :3], xs[:, 3:6], R_phi12_radec=L.R_phi12_radec,
                                                        reflex_correction=True)
    phi1, phi2, dist, pm1, pm2, vhel = L.obs_from_pos6d(xs[:, :3], xs[:, 3:6], R_phi12_radec=L.R_phi12_radec)
    make_plots, L.make_plots = L.make_plots, False
    logL_parts = L.logL_calculator(phi1, phi2, dist, pm1, pm2, vgsr, p['sigma_track'], p['sigma_dm'],
                                   p['sigma_pm1'], p['sigma_pm2'], p['sigma_vr'], p['f_bg'], 0)
    L.make_plots = make_plots
    p_mem = logL_parts[-1]

    if not members:
        # track/spline terms only: ignore the kink-star term and do not record member stars
        names = ['logL_track', 'logL_pm1', 'logL_pm2', 'logL_dist', 'logL_vr']
        for name, val in zip(names, logL_parts[:5]):
            h5.attrs[name] = val
        h5.attrs['logL_spline'] = sum(logL_parts[:5])
        if verbose:
            print('logL (track terms only) = %.3f' % h5.attrs['logL_spline'])
        h5.close()
        os.replace(fileout + '.tmp', fileout)
        if verbose:
            print('wrote %s  (%d snapshots x %d particles) in %.0f s' % (fileout, n_snap, Np, _time.time() - tic))
        return fileout

    p_cut = P_CUT
    goc = h5.create_group('OC_members')
    goc.attrs['description'] = ('membership probabilities of the OC kink stars (oc_stars_18092026/oc_kink_s5_members.fits, '
                                'phi1 < -75 as in the likelihood) from L.logL_calculator for the present-day stream; '
                                'high_p/ holds every catalogue column for stars with p_mem > p_cut')
    goc.attrs['catalogue'] = 'oc_stars_18092026/oc_kink_s5_members.fits'
    for name, val in zip(['logL_track', 'logL_pm1', 'logL_pm2', 'logL_dist', 'logL_vr', 'logL_stars', 'logL'],
                         logL_parts[:-1]):
        goc.attrs[name] = val
    for name, arr in dict(source_id=L.oc_arr['source_id'], ra=L.oc_arr['ra'], dec=L.oc_arr['dec'],
                          phi1=L.phi1_oc, phi2=L.phi2_oc, pm1=L.pm1_oc, pm2=L.pm2_oc,
                          vgsr=L.oc_arr['vgsr'], vel_std=L.oc_arr['vel_std'], p_mem=p_mem).items():
        goc.create_dataset('all/' + name, data=np.asarray(arr))
    hi = write_high_p(goc, p_mem, p_cut)
    if verbose:
        print('logL = %.3f; %d of %d OC stars with p_mem > %g' % (logL_parts[-2], hi.sum(), len(p_mem), p_cut))
    h5.close()
    os.replace(fileout + '.tmp', fileout)
    if verbose:
        print('wrote %s  (%d snapshots x %d particles) in %.0f s' % (fileout, n_snap, Np, _time.time() - tic))
    return fileout


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='stream_snapshots_LMC.h5')
    ap.add_argument('--dt-snap', type=float, default=10., help='snapshot interval [Myr]')
    ap.add_argument('--dt-fine', type=float, default=1., help='kick / closest-approach time step [Myr]')
    ap.add_argument('--nparticles', type=int, default=int(4e4+2))
    ap.add_argument('--dtype', default='f8', help='storage dtype of snapshot arrays (f8 or f4)')
    ap.add_argument('--threads', type=int, default=0, help='agama threads (0 = all cores)')
    args = ap.parse_args()
    agama.setNumThreads(args.threads)   # the likelihood module sets 1 thread for MPI runs
    run(BEST_FIT, args.out, dt_snap_myr=args.dt_snap, dt_fine_myr=args.dt_fine,
        num_particles=args.nparticles, dtype=args.dtype)
