"""Snapshot history of the best-fit Orphan-Chenab stream model, extended into the future.

Version of stream_snapshots_LMC.py that also follows the stream for t_future (default 1 Gyr)
beyond the present day:
  1. the MW+LMC two-body orbit (the same equations as L.create_potTotal) is rewound from today
     to -time_total with the fitted dynamical friction, exactly as in the likelihood, and
     integrated forward from today to +t_future with NO dynamical friction on the LMC (unless
     --df-future); the potential (moving LMC + MW reflex acceleration) is built from this
     -time_total..+t_future trajectory (see create_potTotal_future);
  2. the OC progenitor is integrated forward from its present-day phase-space coordinates to
     t = +t_future in this potential and then rewound to t = -time_total (5 Gyr);
  3. the stream is disrupted on the way forward from -time_total as in stream_snapshots_LMC.py:
     the same Chen+25 seeds (rng seed 0) at the same release times (the rewound progenitor orbit
     is sampled on the same grid for t <= 0) and the same progenitor mass, declining linearly
     from M_prog at -time_total to zero at t = 0. No stars are stripped after t = 0, and the
     progenitor potential is dropped there (it has zero mass at t = 0; agama would extrapolate
     the linear mass ramp to negative masses). Released stars and the massless progenitor (used
     for psi and its own LMC history) are followed to +t_future.

The output has the layout of stream_snapshots_LMC.py (see its docstring for the per-particle
quantities) with snapshots covering -time_total..+t_future; the t = 0 snapshot has index
attrs['i_today'] (it is no longer the last one). OC_members is computed for the t = 0 stream.
d_min / t_min keep accumulating after t = 0, so in the future they include later LMC passages.
The root attribute roundtrip_dx_prog gives how far the rewound progenitor orbit lands from its
present-day position at t = 0 (integration error of the forward + rewind; kpc).

Usage (from the Triaxial_MW directory, so that the data files of the likelihood module load):
    python stream_snapshots_LMC_future.py [--out stream_snapshots_LMC_future.h5] [--t-future 1]
                                          [--dt-snap 10] [--dt-fine 1]
"""
import argparse
import os
import time as _time

import numpy as np
import h5py
import agama
import scipy.integrate
import scipy.special
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_trapezoid

import lhood_local_tango_MLMC_KDE_C_all as L
from stream_snapshots_LMC import (GYR, MYR, P_CUT, PARAM_NAMES, BEST_FIT, lmc_posvel, lmc_acc, lmc_dist,
                                  running_min, wrap, prog_angle, orbit_traj)


def create_potTotal_future(potMW, time_total, time_future, massLMC, radiusLMC, radiusLMC_max, lambda_df,
                           posvelLMC, df_future=False):
    """L.create_potTotal extended to the future: the MW+LMC orbit is rewound from today to -time_total
    (exactly as L.create_potTotal) and integrated forward from today to +time_future, without dynamical
    friction on the LMC unless df_future. Returns (potTotal, trajLMC)."""
    if radiusLMC >= 8:
        bminCouLog = 2.2*radiusLMC-14
    else:
        bminCouLog = 0.45*radiusLMC

    potLMC = agama.Potential(type='spheroid', mass=1., scaleradius=radiusLMC,
                             outercutoffradius=radiusLMC_max, gamma=1, beta=3)
    massLMC_total = massLMC/potLMC.enclosedMass(20.)
    potLMC = agama.Potential(type='spheroid', mass=massLMC_total, scaleradius=radiusLMC,
                             outercutoffradius=radiusLMC_max, gamma=1, beta=3)

    def difeq(vars, t, lam):
        x0    = vars[0:3]          # MW position
        v0    = vars[3:6]          # MW velocity
        x1    = vars[6:9]          # LMC position
        v1    = vars[9:12]         # LMC velocity
        dx    = x1-x0              # relative offset
        dv    = v1-v0              # relative velocity
        dist  = sum(dx**2)**0.5    # distance between the galaxies
        vmag  = sum(dv**2)**0.5    # magnitude of relative velocity
        f0    = potLMC.force(-dx)  # force from LMC acting on the MW center
        f1    = potMW .force( dx)  # force from MW acting on the LMC
        rho   = potMW.density(dx)  # actual MW density at this point
        sigma = 120.               # approximate MW velocity dispersion at this point
        couLog= max(0, np.log(dist / bminCouLog))
        X     = vmag / (sigma * 2**.5)
        drag  = -lam*(4*np.pi * rho * dv / vmag *
                  (scipy.special.erf(X) - 2/np.pi**.5 * X * np.exp(-X*X)) *
                  massLMC_total * agama.G**2 / vmag**2 * couLog)   # dynamical friction force
        return np.hstack((v0, f0, v1, f1 + drag))

    # same 1/64 step as L.create_potTotal; the past grid points are identical to it and t=0 is on the grid
    Tstep = 1./64
    t_past = np.linspace(-time_total, 0., round(time_total/Tstep)+1)
    t_fut = np.linspace(0., time_future, round(time_future/Tstep)+1)
    tgrid = np.concatenate([t_past, t_fut[1:]])

    # Both legs start from today's state. The past leg has the fitted dynamical friction (lambda_df), the
    # future leg none unless df_future. (A forward + rewind with friction in the future would not work:
    # rewinding a dissipative orbit runs it as anti-friction and amplifies the integration error
    # exponentially; with friction the best-fit LMC sinks to ~30 kpc by +1 Gyr and the rewound orbit
    # missed today's LMC position by >100 kpc.)
    ic = np.hstack((np.zeros(6), posvelLMC))
    sol_past = scipy.integrate.odeint(difeq, ic, t_past[::-1], args=(lambda_df,))[::-1]   # today -> -time_total, as L.create_potTotal
    sol_fut = scipy.integrate.odeint(difeq, ic, t_fut, args=(lambda_df if df_future else 0.,))   # today -> +time_future
    sol = np.vstack([sol_past, sol_fut[1:]])

    trajLMC = np.column_stack([tgrid, sol[:,6:12] - sol[:,0:6]])
    trajMWx = agama.Spline(tgrid, sol[:,0], der=sol[:,3])
    trajMWy = agama.Spline(tgrid, sol[:,1], der=sol[:,4])
    trajMWz = agama.Spline(tgrid, sol[:,2], der=sol[:,5])
    accMW   = np.column_stack([tgrid, -trajMWx(tgrid, 2), -trajMWy(tgrid, 2), -trajMWz(tgrid, 2)])
    potacc  = agama.Potential(type='UniformAcceleration', file=accMW)
    potLMCm = agama.Potential(potential=potLMC, center=trajLMC)
    return agama.Potential(potMW, potLMCm, potacc), trajLMC


def build_model(params, time_total=4.*GYR, time_future=1.*GYR, M_prog=2e7, df_future=False):
    """As stream_snapshots_LMC.build_model, with the MW+LMC orbit covering -time_total..+time_future."""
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

    potMWLMC, trajLMC = create_potTotal_future(potMW, time_total, time_future, p['M_LMC'], p['rs_LMC'],
                                               p['rmax_LMC'], p['lambda_df'], pos6d_LMC, df_future=df_future)
    potLMCm, potacc = potMWLMC[len(potMWLMC) - 2], potMWLMC[len(potMWLMC) - 1]
    assert len(potMWLMC) == len(potMW) + 2

    # mass M_prog at -time_total, linearly to 0 at t=0; only used for t <= 0 (see run())
    pot_sat_initial = agama.Potential(type='Plummer', mass=M_prog, scaleRadius=0.5)
    pot_sat_final = agama.Potential(type='Plummer', mass=0, scaleRadius=0.5)
    prog_pot = agama.Potential(agama.Potential(potential=pot_sat_initial, scale=[[-time_total, 1, 1], [0, 0, 1]]),
                               agama.Potential(potential=pot_sat_final, scale=[[-time_total, 0, 1], [0, 1, 1]]))

    lmc_spl = [agama.Spline(trajLMC[:, 0], trajLMC[:, 1+i], der=trajLMC[:, 4+i]) for i in range(3)]

    return dict(potMW=potMW, potMWLMC=potMWLMC, potLMCm=potLMCm, potacc=potacc, prog_pot=prog_pot,
                trajLMC=trajLMC, lmc_spl=lmc_spl, pos6d_dwarf=pos6d_dwarf, pos6d_LMC=pos6d_LMC,
                time_total=time_total, time_future=time_future, M_prog=M_prog)


def run(params, fileout, t_future_gyr=1., dt_snap_myr=10., dt_fine_myr=1., num_particles=np.int64(4e4+2),
        dtype='f8', seed=0, verbose=True, attrs=None, members=True, df_future=False):
    """Integrate the stream from -time_total to +t_future and write every snapshot to fileout.
    df_future: keep the LMC's dynamical friction after t=0 (default: none after t=0).
    attrs: extra root attributes. members=False: skip OC_members and record only the track (spline)
    likelihood terms of the t=0 stream as root attributes (as in stream_snapshots_LMC.run)."""
    tic = _time.time()
    model = build_model(params, time_future=t_future_gyr*GYR, df_future=df_future)
    T, Tf = model['time_total'], model['time_future']
    potMWLMC, potMW = model['potMWLMC'], model['potMW']

    # ---- fine and snapshot time grids: -T .. +Tf, with t=0 on both ------------------------------
    n_past = int(round(T / (dt_fine_myr*MYR)))
    n_fut = int(round(Tf / (dt_fine_myr*MYR)))
    n_sub = int(round(dt_snap_myr / dt_fine_myr))
    if n_past % n_sub or n_fut % n_sub:
        raise ValueError('time_total and t_future must be integer numbers of snapshot intervals')
    dt = T / n_past
    if abs(n_fut*dt - Tf) > 1e-9*Tf:
        raise ValueError('t_future must be an integer number of fine time steps')
    n_fine = n_past + n_fut
    t_fine = -T + dt*np.arange(n_fine + 1)
    t_fine[n_past] = 0.
    t_snap = t_fine[::n_sub]
    n_snap = len(t_snap)
    i_today = n_past // n_sub

    # ---- progenitor orbit: forward to +Tf, then rewind to -T --------------------------------------
    # sampled every T/(n_traj-1) as in stream_snapshots_LMC.py, so the samples at t <= 0 (the release
    # times) are the same as there
    n_traj = int(num_particles // 2)
    dt_traj = T / (n_traj - 1)
    n_traj_fut = int(round(Tf / dt_traj))
    if abs(n_traj_fut*dt_traj - Tf) > 1e-9*Tf:
        raise ValueError('t_future must be an integer number of progenitor-trajectory steps')
    w_fut = agama.orbit(potential=potMWLMC, ic=model['pos6d_dwarf'], timestart=0., time=Tf, trajsize=2,
                        verbose=False, dtype='float64')[1][-1]
    time_sat, orbit_sat = agama.orbit(potential=potMWLMC, ic=w_fut, timestart=Tf, time=-(T + Tf),
                                      trajsize=n_traj + n_traj_fut, verbose=False, dtype='float64')
    time_sat, orbit_sat = time_sat[::-1].copy(), orbit_sat[::-1].copy()
    i0 = n_traj - 1                                    # progenitor sample at t=0
    time_sat[0], time_sat[i0] = -T, 0.
    roundtrip_dx_prog = np.linalg.norm(orbit_sat[i0, :3] - model['pos6d_dwarf'][:3])

    ic_stream = L.create_ic_chen25(np.random.default_rng(seed), potMWLMC, orbit_sat[:i0],
                                   model['M_prog'], time_sat[:i0], -T)
    time_seed = np.repeat(time_sat[:i0], 2)
    Np = len(ic_stream)
    # t <= 0: MW + LMC + progenitor (mass -> 0 at t=0); t > 0: MW + LMC only
    pot_tot = agama.Potential(potMWLMC, agama.Potential(potential=model['prog_pot'],
                                                        center=np.column_stack([time_sat, orbit_sat])))

    # ---- LMC history of the progenitor on its own trajectory grid ---------------------------
    dvp = cumulative_trapezoid(lmc_acc(model, orbit_sat[:, :3], time_sat), time_sat, axis=0, initial=0)
    dminp, tminp = running_min(lmc_dist(model, orbit_sat[:, :3], time_sat), time_sat)
    iseed = np.repeat(np.arange(i0), 2)                # progenitor index at each release

    prog_spl = CubicSpline(time_sat, orbit_sat, axis=0)
    R_fine = L.get_rot_mat(*prog_spl(t_fine).T)[0]
    R_seed = L.get_rot_mat(*orbit_sat[:i0].T)[0][iseed]

    # ---- release: move each seed from t_strip to the next fine-grid time t_g (all t_g <= 0) ------
    g = np.ceil((time_seed - t_fine[0]) / dt - 1e-6).astype(int)
    g = np.clip(g, 0, n_past)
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
    for k, v in dict(time_total=T, time_future=Tf, t_future_Gyr=t_future_gyr, i_today=i_today, df_future=df_future,
                     M_prog=model['M_prog'], num_particles=Np, seed=seed,
                     dt_snap=dt_snap_myr*MYR, dt_fine=dt, dt_snap_Myr=dt_snap_myr,
                     dt_fine_Myr=dt_fine_myr, Gyr_in_time_units=GYR,
                     roundtrip_dx_prog=roundtrip_dx_prog).items():
        h5.attrs[k] = v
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

    gs = h5.create_group('snapshots')
    gs.attrs['description'] = ('arrays indexed [snapshot, particle(, xyz)]; the particle axis is the same in '
                               'every snapshot (particle ID = column index); NaN = not yet stripped; '
                               'the t=0 snapshot has index attrs["i_today"] of the root group')
    gs.create_dataset('id', data=np.arange(Np, dtype=np.int32))
    gs['id'].attrs['description'] = 'particle ID of each column (identical to particles/id)'
    kw = dict(dtype=dtype, compression='gzip', compression_opts=4, shuffle=True, fillvalue=np.nan)
    shapes = dict(pos=3, vel=3, dv_LMC=3, d_min=0, t_min=0, psi=0, Phi_MW=0, E_MW=0)
    dsets = {}
    for name, nc in shapes.items():
        shp = (Np, nc) if nc else (Np,)
        dsets[name] = gs.create_dataset(name, shape=(n_snap,) + shp, chunks=(1,) + shp, **kw)
    descr = dict(pos='kpc', vel='km/s', dv_LMC='km/s, cumulative kick from the direct LMC force (no MW reflex)',
                 d_min='kpc, closest distance to the LMC centre up to this snapshot',
                 t_min='time of closest approach to the LMC', psi='rad, unwrapped angle relative to progenitor',
                 Phi_MW='(km/s)^2, MW potential at pos', E_MW='(km/s)^2, 0.5 |vel|^2 + Phi_MW')
    for name, d in descr.items():
        dsets[name].attrs['description'] = d

    xL_snap = lmc_posvel(model, t_snap)[0]
    d_stream_snap = np.full(n_snap, np.nan)
    id_stream_snap = np.full(n_snap, -1, dtype=np.int32)

    def write_snapshot(isnap, alive):
        idx = np.where(alive)[0]
        if len(idx):
            d_ = np.linalg.norm(xv[idx, :3] - xL_snap[isnap], axis=1)
            d_stream_snap[isnap], id_stream_snap[isnap] = d_.min(), idx[np.argmin(d_)]
        Phi = potMW.potential(xv[idx, :3])
        out = dict(pos=xv[idx, :3], vel=xv[idx, 3:], dv_LMC=dv[idx],
                   d_min=dmin[idx], t_min=tmin[idx], psi=psi[idx], Phi_MW=Phi,
                   E_MW=0.5*np.sum(xv[idx, 3:]**2, axis=1) + Phi)
        for name, arr in out.items():
            full = np.full(dsets[name].shape[1:], np.nan, dtype=dtype)
            full[idx] = arr
            dsets[name][isnap] = full

    # ---- lock-step integration ---------------------------------------------------------------
    alive = g == 0
    write_snapshot(0, alive)
    for k in range(n_snap - 1):
        j0, j1 = k*n_sub, (k+1)*n_sub
        pot_k = pot_tot if j1 <= n_past else potMWLMC      # t=0 is a snapshot boundary
        new = (g > j0) & (g < j1)
        sel = np.where(alive | new)[0]
        jstart = np.where(alive[sel], j0, g[sel])
        trajs = orbit_traj(pot_k, xv[sel], t_fine[jstart], t_fine[j1] - t_fine[jstart], j1 - jstart + 1)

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

        pair = valid[:, 1:] & valid[:, :-1]
        dv[sel] += np.sum(np.where(pair[:, :, None], 0.5*(A[:, 1:] + A[:, :-1]), 0.), axis=1)*dt
        m = np.argmin(D, axis=1)
        dm = D[np.arange(len(sel)), m]
        better = dm < dmin[sel]
        dmin[sel[better]] = dm[better]
        tmin[sel[better]] = t_fine[j0 + m[better]]
        psi[sel] += np.sum(np.where(pair, wrap(ANG[:, 1:] - ANG[:, :-1]), 0.), axis=1)

        xv[sel] = W[:, -1]
        alive |= new | (g == j1)
        write_snapshot(k + 1, alive)
        if k + 1 == i_today:
            xv_today, psi_today = xv.copy(), psi.copy()
        if verbose and (k % 20 == 0 or k == n_snap - 2):
            print('snapshot %d/%d  t=%.3f Gyr  N_alive=%d  [%.0f s]' %
                  (k + 1, n_snap - 1, t_fine[j1]/GYR, alive.sum(), _time.time() - tic), flush=True)

    # ---- progenitor and LMC at the snapshot cadence -------------------------------------------
    gprog = h5.create_group('progenitor')
    gprog.attrs['description'] = ('progenitor orbit (no self-gravity, in MW+LMC; massless after t=0) and its '
                                  'LMC history; the full-resolution trajectory is in full_*')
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

    # ---- OC member probabilities for the t=0 stream, exactly as in L.eval_logL ----------------
    xs = xv_today[np.abs(psi_today) < np.pi]
    phi1, phi2, dist, pm1, pm2, vgsr = L.obs_from_pos6d(xs[:, :3], xs[:, 3:6], R_phi12_radec=L.R_phi12_radec,
                                                        reflex_correction=True)
    phi1, phi2, dist, pm1, pm2, vhel = L.obs_from_pos6d(xs[:, :3], xs[:, 3:6], R_phi12_radec=L.R_phi12_radec)
    make_plots, L.make_plots = L.make_plots, False
    logL_parts = L.logL_calculator(phi1, phi2, dist, pm1, pm2, vgsr, p['sigma_track'], p['sigma_dm'],
                                   p['sigma_pm1'], p['sigma_pm2'], p['sigma_vr'], p['f_bg'], 0)
    L.make_plots = make_plots
    p_mem = logL_parts[-1]

    if not members:
        names = ['logL_track', 'logL_pm1', 'logL_pm2', 'logL_dist', 'logL_vr']
        for name, val in zip(names, logL_parts[:5]):
            h5.attrs[name] = val
        h5.attrs['logL_spline'] = sum(logL_parts[:5])
        if verbose:
            print('logL (track terms only) = %.3f' % h5.attrs['logL_spline'])
    else:
        p_cut = P_CUT
        goc = h5.create_group('OC_members')
        goc.attrs['description'] = ('membership probabilities of the OC kink stars (oc_stars_18092026/oc_kink_s5_members.fits, '
                                    'phi1 < -75 as in the likelihood) from L.logL_calculator for the t=0 stream; '
                                    'high_p/ holds every catalogue column for stars with p_mem > p_cut')
        goc.attrs['catalogue'] = 'oc_stars_18092026/oc_kink_s5_members.fits'
        goc.attrs['p_cut'] = p_cut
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
        if verbose:
            print('logL = %.3f; %d of %d OC stars with p_mem > %g' % (logL_parts[-2], hi.sum(), len(p_mem), p_cut))
    h5.close()
    os.replace(fileout + '.tmp', fileout)
    if verbose:
        print('progenitor forward + rewind lands %.2e kpc from its present-day position' % roundtrip_dx_prog)
        print('wrote %s  (%d snapshots x %d particles, t = %.2f..%.2f Gyr, today = snapshot %d) in %.0f s'
              % (fileout, n_snap, Np, -T/GYR, Tf/GYR, i_today, _time.time() - tic))
    return fileout


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='stream_snapshots_LMC_future.h5')
    ap.add_argument('--t-future', type=float, default=1., help='how far to follow the stream past today [Gyr]')
    ap.add_argument('--df-future', action='store_true', help='keep the LMC dynamical friction after today (default: off)')
    ap.add_argument('--dt-snap', type=float, default=10., help='snapshot interval [Myr]')
    ap.add_argument('--dt-fine', type=float, default=1., help='kick / closest-approach time step [Myr]')
    ap.add_argument('--nparticles', type=int, default=int(4e4+2))
    ap.add_argument('--dtype', default='f8', help='storage dtype of snapshot arrays (f8 or f4)')
    ap.add_argument('--threads', type=int, default=0, help='agama threads (0 = all cores)')
    args = ap.parse_args()
    agama.setNumThreads(args.threads)   # the likelihood module sets 1 thread for MPI runs
    run(BEST_FIT, args.out, t_future_gyr=args.t_future, dt_snap_myr=args.dt_snap, dt_fine_myr=args.dt_fine,
        num_particles=args.nparticles, dtype=args.dtype, df_future=args.df_future)
