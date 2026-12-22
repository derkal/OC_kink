"""Snapshot history of the restricted N-body (RN) model of the Orphan-Chenab stream, with LMC diagnostics.

Runs the stream model of lhood_local_tango_MLMC_KDE_C_RN.py (RN_MODULE below; it is imported from
that path and not modified): a Plummer progenitor (M_prog = 2e7 Msun, scale radius rs_plum) sampled
with num_particles particles, evolved from -time_total to today in the MW + LMC potential, with the
progenitor potential (spherical multipole of all particles) updated at every step of the progenitor
orbit integrator, exactly as in create_stream_restricted_nbody_rewind. The steps and potential
updates are left as they are; within the final (corrector) pass of each step the particle orbits
are integrated in pieces that end on the snapshot times falling inside the step, so the snapshots
are the particles' actual trajectories and the model itself is not changed by the output cadence.

The file has the layout of stream_snapshots_LMC.h5 (see stream_snapshots_LMC.py), with a snapshot
every dt_snap (default 5 Myr) and per snapshot and particle
  pos, vel        MW-centred frame
  dv_LMC          cumulative kick from the direct LMC force (no MW reflex), trapezoidal rule on
                  samples <= dt_fine (default 1 Myr) apart along the particle's own orbit from -time_total
  d_min, t_min    closest distance to the LMC centre so far (sampled <= dt_fine apart) and its time
  psi             unwrapped in-plane angle relative to the progenitor centre
  bound           1 if bound to the progenitor (E < 0 in the progenitor potential at that time)
  Phi_MW, E_MW    MW potential and specific energy in the MW potential only
All particles exist in every snapshot (bound ones sit in the progenitor), so there are no NaNs;
particles/t_strip is the last step time at which a particle was bound (as stripping_time in the
likelihood). progenitor/ holds the orbit of the progenitor centre and its bound mass, LMC/ the LMC
orbit. OC_members is computed for the present-day particles as in the RN eval_logL (all particles,
f_bg = F_BG_RN).

Units: kpc, km/s, Msun; time in kpc/(km/s) (= 0.9778 Gyr), t=0 is the present day.

Usage (from the Triaxial_MW directory, so that the data files of the likelihood module load):
    python stream_snapshots_LMC_RN.py [--out stream_snapshots_LMC_RN.h5] [--dt-snap 5] [--dt-fine 1]
"""
import argparse
import os
import importlib.util
import time as _time

import numpy as np
import h5py
import agama
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_trapezoid

from stream_snapshots_LMC import GYR, MYR, P_CUT, PARAM_NAMES, lmc_posvel, lmc_acc, lmc_dist, running_min, wrap

RN_MODULE = '/Users/de0012/Documents/Surrey/Gadget-3/Real_Streams/OC/Chen/lhood_local_tango_MLMC_KDE_C_RN.py'
_spec = importlib.util.spec_from_file_location('lhood_RN', RN_MODULE)
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

# eval_logL arguments of the RN module: no f_bg, rs_plum at the end
PARAM_NAMES_RN = [n for n in PARAM_NAMES if n != 'f_bg'] + ['rs_plum']

# the best-fit parameters (BEST_FIT in stream_snapshots_LMC.py, the highest-logL sample of the kink fit) in the
# order of PARAM_NAMES_RN: the same values without f_bg, followed by rs_plum
RN_PARAMS = np.array([
 -1.20644592e+00,  1.84767882e+01,  4.21768879e+00,  1.92190363e+00,
        6.74472909e+01,  1.77882100e+02,  3.56736606e+01,  1.34633482e+00,
        2.02540428e+00,  5.31715062e-01,  1.92982348e+00,  4.73385232e-01,
        1.27534906e+00,  1.18954799e+00,  6.65700798e-01,  1.54976082e-01,
        6.93039444e-01,  3.64503160e-01,  6.81629846e+10,  3.29261083e+00,
        9.24810443e+01,  1.90627863e+00,  2.28164483e-01,  2.64396902e+02,
        4.94360420e+01,  2.87468996e+00,  4.36947708e-02,  3.00081490e-02,
        6.02692838e-02,  2.27848393e-02,  3.98837422e+00,  0.5])
assert len(RN_PARAMS) == len(PARAM_NAMES_RN), \
    'RN_PARAMS has %d values but the RN model takes %d: %s' % (len(RN_PARAMS), len(PARAM_NAMES_RN), ', '.join(PARAM_NAMES_RN))

F_BG_RN = 0.241      # f_bg used for the likelihood and OC membership here (the RN eval_logL itself has 0.03 hard-wired)


def build_model(params, num_particles=int(1e5), seed=0, time_total=4.*GYR, M_prog=2e7):
    """Potentials, progenitor particles and progenitor/LMC set-up exactly as in the RN L.eval_logL
    (the particle sampling is seeded here so that a run can be repeated)."""
    p = dict(zip(PARAM_NAMES_RN, params))
    rs_plum = p['rs_plum']
    rho_plum = 3.*M_prog/(4.*np.pi*rs_plum**3.)
    params_stars = dict(type='Spheroid', densityNorm=rho_plum, gamma=0., beta=5., alpha=2, scaleRadius=rs_plum,
                        outerCutoffRadius=10*rs_plum, cutoffStrength=2.)
    pot_plum = agama.Potential(params_stars)
    df_plum = agama.DistributionFunction(type='quasispherical', potential=pot_plum, density=agama.Density(params_stars))
    agama.setRandomSeed(seed)
    xv_parts, mass_parts = agama.GalaxyModel(potential=pot_plum, df=df_plum).sample(int(num_particles))

    alpha_e, beta_e, gamma_e = L.short_axis_to_euler([p['x_NFW'], p['y_NFW'], p['z_NFW']], p['psi_NFW'])
    potMW = L.makemw(p['vc_30'], p['rs_NFW'], p['gamma_NFW'], p['beta_NFW'], p['alpha_NFW'],
                     p['q_in'], p['q_NFW'], p['p_NFW'], alpha_e, beta_e, gamma_e, p['rs_shape'])
    pos_dwarf, vel_dwarf = L.pos6d_from_obs(0., p['phi2_prog'], p['dist_prog'], p['pm1_prog'],
                                            p['pm2_prog'], p['vhel_prog'], R_phi12_radec=L.R_phi12_radec)
    pos_LMC, vel_LMC = L.pos6d_from_obs(78.76, -69.19, p['dist_lmc'], p['pmra_lmc'], p['pmdec_lmc'],
                                        p['vhel_lmc'], R_phi12_radec=np.diag([1, 1, 1]))
    pos6d_dwarf = np.hstack([pos_dwarf, vel_dwarf])
    pos6d_LMC = np.hstack([pos_LMC, vel_LMC])

    potMWLMC, trajLMC = L.create_potTotal(potMW, time_total, p['M_LMC'], p['rs_LMC'], p['rmax_LMC'],
                                          p['lambda_df'], pos6d_LMC)
    # agama flattens nested composites: [MW components..., moving LMC, uniform acceleration]
    potLMCm = potMWLMC[len(potMWLMC) - 2]
    assert len(potMWLMC) == len(potMW) + 2
    lmc_spl = [agama.Spline(trajLMC[:, 0], trajLMC[:, 1+i], der=trajLMC[:, 4+i]) for i in range(3)]

    return dict(potMW=potMW, potMWLMC=potMWLMC, potLMCm=potLMCm, trajLMC=trajLMC, lmc_spl=lmc_spl,
                pos6d_dwarf=pos6d_dwarf, pos6d_LMC=pos6d_LMC, xv_parts=xv_parts, mass_parts=mass_parts,
                time_total=time_total, M_prog=M_prog)


def write_oc_members(h5, xv, p):
    """OC member probabilities of the present-day particles xv from the likelihood, exactly as in the RN
    L.eval_logL (proper motions without the reflex correction, v_gsr with it; all particles; f_bg = F_BG_RN)."""
    vgsr = L.obs_from_pos6d(xv[:, :3], xv[:, 3:6], R_phi12_radec=L.R_phi12_radec, reflex_correction=True)[5]
    phi1, phi2, dist, pm1, pm2, vhel = L.obs_from_pos6d(xv[:, :3], xv[:, 3:6], R_phi12_radec=L.R_phi12_radec)
    make_plots, L.make_plots = L.make_plots, False
    logL_parts = L.logL_calculator(phi1, phi2, dist, pm1, pm2, vgsr, p['sigma_track'], p['sigma_dm'],
                                   p['sigma_pm1'], p['sigma_pm2'], p['sigma_vr'], F_BG_RN, 0)
    L.make_plots = make_plots
    p_mem = logL_parts[-1]
    p_cut = P_CUT
    goc = h5.create_group('OC_members')
    goc.attrs['description'] = ('membership probabilities of the OC kink stars (oc_stars_18092026/oc_kink_s5_members.fits, '
                                'phi1 < -75 as in the likelihood) from L.logL_calculator for the present-day particles '
                                '(f_bg = %g); high_p/ holds every catalogue column for stars ' % F_BG_RN +
                                'with p_mem > p_cut')
    goc.attrs['catalogue'] = 'oc_stars_18092026/oc_kink_s5_members.fits'
    goc.attrs['p_cut'] = p_cut
    goc.attrs['f_bg'] = F_BG_RN
    for name, val in zip(['logL_track', 'logL_pm1', 'logL_pm2', 'logL_dist', 'logL_vr', 'logL_stars', 'logL'],
                         logL_parts[:-1]):
        goc.attrs[name] = val
    for name, arr in dict(source_id=L.oc_arr['source_id'], ra=L.oc_arr['ra'], dec=L.oc_arr['dec'],
                          phi1=L.phi1_oc, phi2=L.phi2_oc, pm1=L.pm1_oc, pm2=L.pm2_oc,
                          vgsr=L.oc_arr['vgsr'], vel_std=L.oc_arr['vel_std'], p_mem=p_mem).items():
        goc.create_dataset('all/' + name, data=np.asarray(arr))
    hi = p_mem > p_cut
    for name in L.oc_arr.dtype.names:
        goc.create_dataset('high_p/' + name, data=np.asarray(L.oc_arr[name])[hi])
    for name, arr in dict(phi1_rot=L.phi1_oc, phi2_rot=L.phi2_oc, pm1=L.pm1_oc, pm2=L.pm2_oc, p_mem=p_mem).items():
        goc.create_dataset('high_p/' + name, data=np.asarray(arr)[hi])
    return logL_parts[-2], int(hi.sum()), len(p_mem), p_cut


def run(params, fileout, dt_snap_myr=5., dt_fine_myr=1., num_particles=int(1e5), dtype='f4', seed=0,
        verbose=True, model=None):
    """Run the restricted N-body model and write every snapshot to fileout.
    fileout=None: no snapshots and no LMC bookkeeping, i.e. create_stream_restricted_nbody_rewind itself
    (for checking this loop against the likelihood module). Returns (xv, stripping_time) at t=0."""
    tic = _time.time()
    if model is None:
        model = build_model(params, num_particles, seed)
    T, potMWLMC, potMW = model['time_total'], model['potMWLMC'], model['potMW']
    xv_parts, mass_parts = model['xv_parts'], model['mass_parts']
    Np = len(xv_parts)
    snapshots = fileout is not None

    # ---- progenitor orbit and initial state, as in create_stream_restricted_nbody_rewind --------
    pot_sat = agama.Potential(type='multipole', particles=(xv_parts[:, 0:3], mass_parts), symmetry='r', lmax=2)
    time_sat, orbit_sat = agama.orbit(potential=potMWLMC, ic=model['pos6d_dwarf'], time=-T, trajsize=0,
                                      dtype=float, verbose=False)
    time_sat, orbit_sat = time_sat[::-1], orbit_sat[::-1]
    xv = xv_parts*1. + orbit_sat[0]
    prog_spl = CubicSpline(time_sat, orbit_sat, axis=0)

    # ---- snapshot grid ---------------------------------------------------------------------------
    n_sub = int(round(dt_snap_myr / dt_fine_myr))
    n_snap = int(round(T / (dt_snap_myr*MYR))) + 1
    t_snap = -T + (T/(n_snap - 1))*np.arange(n_snap)
    t_snap[-1] = 0.
    dt_fine = T/(n_snap - 1)/n_sub

    def bound_to(pot, t, w):
        """E < 0 in the progenitor potential pot (at time t) for phase-space points w."""
        rel = w - prog_spl(t)
        return pot.potential(rel[:, 0:3], t=t) + 0.5*np.sum(rel[:, 3:6]**2, axis=1) < 0

    def prog_ang(t, x):
        """In-plane angle of x(N, n, 3) in the progenitor triad at times t(n) (as L.unwrap_stream_angle)."""
        R = L.get_rot_mat(*prog_spl(t).T)[0]
        return np.arctan2(np.einsum('pnj,nj->pn', x, R[:, 1, :]), np.einsum('pnj,nj->pn', x, R[:, 0, :]))

    if snapshots:
        # LMC history of every particle, accumulated along its own orbit
        t0 = np.array([-T])
        st = dict(dv=np.zeros((Np, 3)), A=lmc_acc(model, xv[:, :3], -T),
                  dmin=lmc_dist(model, xv[:, :3], t0), tmin=np.full(Np, -T),
                  ang=prog_ang(t0, xv[:, None, :3])[:, 0])
        st['psi'] = wrap(st['ang'])

        def accumulate(ts, W):
            """Update kicks, closest approach and psi with the trajectory samples W(N, n+1, 6) at times ts."""
            n = len(ts) - 1
            X = W[:, 1:, :3]
            A = lmc_acc(model, X.reshape(-1, 3), np.tile(ts[1:], Np)).reshape(Np, n, 3)
            A_all = np.concatenate([st['A'][:, None], A], axis=1)
            st['dv'] += np.sum(0.5*(A_all[:, 1:] + A_all[:, :-1])*np.diff(ts)[None, :, None], axis=1)
            st['A'] = A[:, -1]
            D = np.linalg.norm(X - lmc_posvel(model, ts[1:])[0][None], axis=2)
            m = np.argmin(D, axis=1)
            dm = D[np.arange(Np), m]
            better = dm < st['dmin']
            st['dmin'][better], st['tmin'][better] = dm[better], ts[1:][m[better]]
            ANG = np.concatenate([st['ang'][:, None], prog_ang(ts[1:], X)], axis=1)
            st['psi'] += np.sum(wrap(np.diff(ANG, axis=1)), axis=1)
            st['ang'] = ANG[:, -1]

        # ---- output file -----------------------------------------------------------------------
        # written under a temporary name and renamed when complete, so that an existing file is only
        # replaced by a finished one (and a file that is open elsewhere, e.g. in a notebook, can be replaced)
        h5 = h5py.File(fileout + '.tmp', 'w')
        h5.attrs['description'] = __doc__
        h5.attrs['units'] = 'kpc, km/s, Msun, time in kpc/(km/s) = 0.9778 Gyr; t=0 is today'
        h5.attrs['frame'] = 'MW-centred (non-inertial) Galactocentric Cartesian x,y,z aligned with the disk'
        h5.attrs['model'] = 'restricted N-body'
        h5.attrs['likelihood_module'] = RN_MODULE
        for k, v in dict(time_total=T, M_prog=model['M_prog'], num_particles=Np, seed=seed,
                         dt_snap=dt_snap_myr*MYR, dt_fine=dt_fine, dt_snap_Myr=dt_snap_myr,
                         dt_fine_Myr=dt_fine_myr, Gyr_in_time_units=GYR).items():
            h5.attrs[k] = v
        h5.create_dataset('params', data=np.asarray(params, float))
        h5['params'].attrs['names'] = PARAM_NAMES_RN
        h5.create_dataset('time', data=t_snap)
        h5.create_dataset('time_Gyr', data=t_snap/GYR)

        gs = h5.create_group('snapshots')
        gs.attrs['description'] = ('arrays indexed [snapshot, particle(, xyz)]; the particle axis is the same in '
                                   'every snapshot (particle ID = column index); all particles are present in '
                                   'every snapshot, bound = 1 while in the progenitor')
        gs.create_dataset('id', data=np.arange(Np, dtype=np.int32))
        gs['id'].attrs['description'] = 'particle ID of each column (identical to particles/id)'
        kw = dict(compression='gzip', compression_opts=4, shuffle=True)
        shapes = dict(pos=3, vel=3, dv_LMC=3, d_min=0, t_min=0, psi=0, Phi_MW=0, E_MW=0)
        dsets = {}
        for name, nc in shapes.items():
            shp = (Np, nc) if nc else (Np,)
            dsets[name] = gs.create_dataset(name, shape=(n_snap,) + shp, chunks=(1,) + shp, dtype=dtype, **kw)
        dsets['bound'] = gs.create_dataset('bound', shape=(n_snap, Np), chunks=(1, Np), dtype='i1', **kw)
        descr = dict(pos='kpc', vel='km/s', dv_LMC='km/s, cumulative kick from the direct LMC force (no MW reflex)',
                     d_min='kpc, closest distance to the LMC centre up to this snapshot',
                     t_min='time of closest approach to the LMC', psi='rad, unwrapped angle relative to progenitor',
                     Phi_MW='(km/s)^2, MW potential at pos', E_MW='(km/s)^2, 0.5 |vel|^2 + Phi_MW',
                     bound='1 = bound to the progenitor (E < 0 in its potential at this time)')
        for name, d in descr.items():
            dsets[name].attrs['description'] = d

        xL_snap = lmc_posvel(model, t_snap)[0]
        d_stream_snap = np.full(n_snap, np.nan)
        id_stream_snap = np.full(n_snap, -1, dtype=np.int32)
        mbound_snap = np.zeros(n_snap)

        def write_snapshot(isnap, w, bound):
            d_ = np.linalg.norm(w[:, :3] - xL_snap[isnap], axis=1)
            d_stream_snap[isnap], id_stream_snap[isnap] = d_.min(), np.argmin(d_)
            mbound_snap[isnap] = np.sum(mass_parts[bound])
            Phi = potMW.potential(w[:, :3])
            out = dict(pos=w[:, :3], vel=w[:, 3:], dv_LMC=st['dv'], d_min=st['dmin'], t_min=st['tmin'],
                       psi=st['psi'], Phi_MW=Phi, E_MW=0.5*np.sum(w[:, 3:]**2, axis=1) + Phi, bound=bound)
            for name, arr in out.items():
                dsets[name][isnap] = arr

        write_snapshot(0, xv, bound_to(pot_sat, -T, xv))
    isnap = 1          # next snapshot to write

    # ---- restricted N-body loop (create_stream_restricted_nbody_rewind) ----------------------------
    time_begin, time_end, time_index = -T, 0.0, 0
    stripping_time = -T*np.ones(Np)
    step_time, step_mbound, step_phi0 = [], [], []
    kw_orbit = dict(dtype=float, accuracy=1e-8, maxNumSteps=int(1e5), separateTime=True, verbose=False)

    while time_begin < time_end:
        time_index = min(time_index+1, len(time_sat)-1)
        t_next = time_sat[time_index]

        for counter in range(2):
            if counter == 0:
                pot_sat_for_step = pot_sat
            else:
                pot_sat_for_step = agama.Potential(
                    agama.Potential(potential=pot_sat, scale=[[time_begin, 1, 1], [t_next, 0, 1]]),
                    agama.Potential(potential=pot_sat_guess, scale=[[time_begin, 0, 1], [t_next, 1, 1]]))
            pot_sat_moving = agama.Potential(potential=pot_sat_for_step, center=np.column_stack([time_sat, orbit_sat]))
            pot_total = agama.Potential(potMWLMC, pot_sat_moving)

            if counter == 0 or not snapshots:
                xv_guess = agama.orbit(ic=xv, potential=pot_total, trajsize=1, time=t_next-time_begin,
                                       timestart=time_begin, **kw_orbit)[1][:, -1]
            else:
                # final pass of this step: integrate in pieces ending on the snapshot times inside the step
                # (and on the end of the step), sampled <= dt_fine apart for the LMC bookkeeping
                t_cur, xv_cur = time_begin, xv
                while t_cur < t_next:
                    is_snap = isnap < n_snap and t_snap[isnap] <= t_next + 1e-9*dt_fine
                    t_ev = min(t_snap[isnap], t_next) if is_snap else t_next
                    n = max(1, int(np.ceil((t_ev - t_cur)/dt_fine - 1e-6)))
                    ts, W = agama.orbit(ic=xv_cur, potential=pot_total, trajsize=n+1, time=t_ev-t_cur,
                                        timestart=t_cur, **kw_orbit)
                    accumulate(ts[0], W)
                    t_cur, xv_cur = t_ev, W[:, -1]
                    if is_snap:
                        write_snapshot(isnap, xv_cur, bound_to(pot_sat_for_step, t_ev, xv_cur))
                        isnap += 1
                xv_guess = xv_cur

            # update the potential of the satellite (using a spherical monopole approximation),
            # subtracting the position of the satellite centre at the current time from particle coords
            xv_rel = xv_guess - orbit_sat[time_index]
            pot_sat_guess = agama.Potential(type='multipole', particles=(xv_rel[:, 0:3], mass_parts),
                                            symmetry='r', lmax=2)

        xv = xv_guess*1.
        pot_sat = pot_sat_guess
        time_begin = t_next
        xv_rel = xv - orbit_sat[time_index]
        bound = pot_sat.potential(xv_rel[:, 0:3]) + 0.5 * np.sum(xv_rel[:, 3:6]**2, axis=1) < 0
        stripping_time[bound] = time_begin
        step_time.append(time_begin)
        step_mbound.append(np.sum(mass_parts[bound]))
        step_phi0.append(pot_sat.potential(0, 0, 0))
        if verbose and (time_index % 10 == 0 or time_begin >= time_end):
            print('step %d/%d  t=%6.3f Gyr  Phi(0)=%7.2f  bound mass=%9.0f  snapshots %d/%d  [%.0f s]' %
                  (time_index, len(time_sat) - 1, time_begin/GYR, step_phi0[-1], step_mbound[-1],
                   isnap if snapshots else 0, n_snap if snapshots else 0, _time.time() - tic), flush=True)

    if not snapshots:
        return xv, stripping_time
    assert isnap == n_snap, 'not all snapshots were written'

    # ---- per-particle constants ----------------------------------------------------------------
    gp = h5.create_group('particles')
    gp.attrs['description'] = 'per-particle constants'
    gp.create_dataset('id', data=np.arange(Np, dtype=np.int32))
    gp['id'].attrs['description'] = 'particle ID = column index in every snapshots/* array; same particle in all snapshots'
    gp.create_dataset('mass', data=mass_parts)
    gp.create_dataset('t_strip', data=stripping_time)
    gp['t_strip'].attrs['description'] = ('last step time at which the particle was bound to the progenitor '
                                          '(stripping_time of the likelihood module; 0 = still bound today)')
    gp.create_dataset('xv_initial', data=xv_parts)
    gp['xv_initial'].attrs['description'] = 'initial position/velocity relative to the progenitor centre (at -time_total)'

    # ---- progenitor and LMC at the snapshot cadence -------------------------------------------
    gprog = h5.create_group('progenitor')
    gprog.attrs['description'] = ('orbit of the progenitor centre (a point in MW+LMC, as in the likelihood) and its '
                                  'LMC history; full_* = the native ODE steps of the orbit, at which the progenitor '
                                  'potential is updated; step_* = bound mass and central potential after each update')
    xp = prog_spl(t_snap)
    Phip = potMW.potential(xp[:, :3])
    tg = np.linspace(-T, 0., (n_snap - 1)*n_sub + 1)
    xg = prog_spl(tg)[:, :3]
    dvp = cumulative_trapezoid(lmc_acc(model, xg, tg), tg, axis=0, initial=0)
    dminp, tminp = running_min(lmc_dist(model, xg, tg), tg)
    for name, arr in dict(time=t_snap, pos=xp[:, :3], vel=xp[:, 3:], Phi_MW=Phip,
                          E_MW=0.5*np.sum(xp[:, 3:]**2, axis=1) + Phip,
                          dv_LMC=dvp[::n_sub], d_min=dminp[::n_sub], t_min=tminp[::n_sub],
                          bound_mass=mbound_snap, full_time=time_sat, full_xv=orbit_sat,
                          step_time=np.array(step_time), step_bound_mass=np.array(step_mbound),
                          step_Phi0=np.array(step_phi0)).items():
        gprog.create_dataset(name, data=arr)

    glmc = h5.create_group('LMC')
    glmc.attrs['description'] = 'LMC centre relative to the MW centre (the moving-LMC trajectory used by the potential)'
    posL, velL = lmc_posvel(model, t_snap)
    glmc.create_dataset('time', data=t_snap)
    glmc.create_dataset('pos', data=posL)
    glmc.create_dataset('vel', data=velL)
    glmc.create_dataset('d_stream', data=d_stream_snap)
    glmc['d_stream'].attrs['description'] = 'kpc, distance from the LMC centre to the closest particle at each snapshot time'
    glmc.create_dataset('id_stream', data=id_stream_snap)
    glmc['id_stream'].attrs['description'] = 'particle ID of that closest particle'
    glmc.create_dataset('traj_ode', data=model['trajLMC'])
    glmc['traj_ode'].attrs['description'] = 'native ODE output (t, x, y, z, vx, vy, vz) that the spline interpolates'
    p = dict(zip(PARAM_NAMES_RN, params))
    glmc.attrs['M_LMC_within_20kpc'] = p['M_LMC']
    glmc.attrs['rs_LMC'] = p['rs_LMC']
    glmc.attrs['rmax_LMC'] = p['rmax_LMC']

    logL, n_hi, n_oc, p_cut = write_oc_members(h5, xv, p)
    h5.close()
    os.replace(fileout + '.tmp', fileout)
    if verbose:
        print('logL = %.3f; %d of %d OC stars with p_mem > %g' % (logL, n_hi, n_oc, p_cut))
        print('wrote %s  (%d snapshots x %d particles) in %.0f s' % (fileout, n_snap, Np, _time.time() - tic))
    return xv, stripping_time


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='stream_snapshots_LMC_RN.h5')
    ap.add_argument('--dt-snap', type=float, default=5., help='snapshot interval [Myr]')
    ap.add_argument('--dt-fine', type=float, default=1., help='kick / closest-approach sampling [Myr]')
    ap.add_argument('--nparticles', type=int, default=int(1e5))
    ap.add_argument('--seed', type=int, default=0, help='seed of the progenitor particle sampling')
    ap.add_argument('--dtype', default='f4', help='storage dtype of snapshot arrays (f4 or f8)')
    ap.add_argument('--threads', type=int, default=0, help='agama threads (0 = all cores)')
    args = ap.parse_args()
    agama.setNumThreads(args.threads)
    run(RN_PARAMS, args.out, dt_snap_myr=args.dt_snap, dt_fine_myr=args.dt_fine,
        num_particles=args.nparticles, dtype=args.dtype, seed=args.seed)
