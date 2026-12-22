import numpy as np
import os

import agama

from rotation_matrix import Mrot, phi12_rotmat, pmphi12, pos6d_from_obs, obs_from_pos6d

from astropy.io import fits

import matplotlib.pyplot as plt

import scipy

from scipy.interpolate import CubicSpline

from mpi4py import MPI

import time

from scipy.special import log_ndtr, ndtr

R_phi12_radec = Mrot(72, -14,23.48788614)

agama.setUnits(length=1, velocity=1, mass=1)
agama.setNumThreads(10)

make_plots=True

_SPLINE_DIR = 'splines_11022022'

def _load_bins(name, phi1_min=-80.):
    with fits.open(os.path.join(_SPLINE_DIR, name), memmap=False) as hdul:
        arr = np.array(hdul[1].data)          # force an in-memory copy
    return arr[arr['phi1'] > phi1_min]

rv_arr    = _load_bins('orphan_rv_bins.fits')
track_arr = _load_bins('orphan_M_track_bins.fits')
pm2_arr   = _load_bins('orphan_pm2_bins.fits')
pm1_arr   = _load_bins('orphan_pm1_bins.fits')
dm_arr    = _load_bins('orphan_dmrr_bins.fits')

_OC_DIR = 'oc_stars_18092026'

def _load_fits(path):
    with fits.open(path, memmap=False) as hdul:
        return np.array(hdul[1].data)          # in-memory copy, safe to cache

fields_file = _load_fits(os.path.join(_OC_DIR, 'fields.fits'))
_f1, _f2 = phi12_rotmat(fields_file['ra'], fields_file['dec'], R_phi12_radec)
mask_fields  = (_f1 > -100) & (_f1 < -75) & (np.fabs(_f2) < 10)
fields_file  = fields_file[mask_fields]
phi1_fields, phi2_fields = _f1[mask_fields], _f2[mask_fields]

fields = np.array([phi1_fields, phi2_fields, 1.05*np.ones(len(phi1_fields))]).T

oc_arr = _load_fits(os.path.join(_OC_DIR, 'oc_kink_s5_members.fits'))
_o1, _o2 = phi12_rotmat(oc_arr['ra'], oc_arr['dec'], R_phi12_radec)
mask_oc  = _o1 < -75
oc_arr   = oc_arr[mask_oc]
phi1_oc, phi2_oc = _o1[mask_oc], _o2[mask_oc]
pm1_oc, pm2_oc   = pmphi12(oc_arr['ra'], oc_arr['dec'],
                           oc_arr['pmra'], oc_arr['pmdec'], R_phi12_radec)

# Useful utility functions

def get_rot_mat(x, y, z, vx, vy, vz):
    Lx = y * vz - z * vy
    Ly = z * vx - x * vz
    Lz = x * vy - y * vx
    r = (x*x + y*y + z*z)**0.5
    L = (Lx*Lx + Ly*Ly + Lz*Lz)**0.5
    # rotation matrices transforming from the host to the satellite frame for each point on the trajectory
    R = np.zeros((len(x), 3, 3))
    R[:,0,0] = x/r
    R[:,0,1] = y/r
    R[:,0,2] = z/r
    R[:,2,0] = Lx/L
    R[:,2,1] = Ly/L
    R[:,2,2] = Lz/L
    R[:,1,0] = R[:,0,2] * R[:,2,1] - R[:,0,1] * R[:,2,2]
    R[:,1,1] = R[:,0,0] * R[:,2,2] - R[:,0,2] * R[:,2,0]
    R[:,1,2] = R[:,0,1] * R[:,2,0] - R[:,0,0] * R[:,2,1]
    return R, L, r

def get_d2Phi_dr2(pot_host, x, y, z, t):
    # compute  the second derivative of potential by spherical radius
    r = (x*x + y*y + z*z)**0.5
    der = pot_host.eval(np.column_stack([x,y,z]),der=True, t=t)
    #der = pot_host.forceDeriv(np.column_stack([x,y,z]))[1]
    d2Phi_dr2 = -(x**2  * der[:,0] + y**2  * der[:,1] + z**2  * der[:,2] +
                  2*x*y * der[:,3] + 2*y*z * der[:,4] + 2*z*x * der[:,5]) / r**2
    return d2Phi_dr2

def create_ic_chen25(rng, pot_host, orb_sat, mass_sat,time_strip, time_total):
    N = len(orb_sat)
    x, y, z, vx, vy, vz = orb_sat.T

    mass_sat_t = mass_sat*time_strip/time_total
    
    R, L, r = get_rot_mat(x, y, z, vx, vy, vz)
    d2Phi_dr2 = get_d2Phi_dr2(pot_host, x, y, z, time_strip)
    
    # compute the tidal radius at this radius for each point on the trajectory
    Omega = L / r**2
    r_tidal = (agama.G * mass_sat_t / (Omega**2 - d2Phi_dr2))**(1./3)
    
    # assign positions and velocities (in the satellite reference frame) of particles
    r_tidal = np.repeat(r_tidal, 2)

    mean = np.array([1.6, -30, 0, 1, 20, 0])

    cov = np.array([
        [0.1225,   0,   0, 0, -4.9,   0],
        [     0, 529,   0, 0,    0,   0],
        [     0,   0, 144, 0,    0,   0],
        [     0,   0,   0, 0,    0,   0],
        [  -4.9,   0,   0, 0,  400,   0],
        [     0,   0,   0, 0,    0, 484],
    ])
    
    posvel = rng.multivariate_normal(mean, cov, size=2*N)

    Dr = posvel[:, 0] * r_tidal
    v_esc = np.sqrt(2 * agama.G * np.repeat(mass_sat_t,2) / Dr)
    Dv = posvel[:, 3] * v_esc

    # convert degrees to radians
    phi = posvel[:, 1] * np.pi / 180
    theta = posvel[:, 2] * np.pi / 180
    alpha = posvel[:, 4] * np.pi / 180
    beta = posvel[:, 5] * np.pi / 180

    dx = Dr * np.cos(theta) * np.cos(phi)
    dy = Dr * np.cos(theta) * np.sin(phi)
    dz = Dr * np.sin(theta)
    dvx = Dv * np.cos(beta) * np.cos(alpha)
    dvy = Dv * np.cos(beta) * np.sin(alpha)
    dvz = Dv * np.sin(beta)

    dq = np.column_stack([dx, dy, dz])
    dp = np.column_stack([dvx, dvy, dvz])
    
    ic_stream = np.tile(orb_sat, 2).reshape(2*N, 6)
    
    # trailing arm
    ic_stream[::2,0:3] += np.einsum('ni,nij->nj', dq[::2], R)
    ic_stream[::2,3:6] += np.einsum('ni,nij->nj', dp[::2], R)
    
    # leading arm
    ic_stream[1::2,0:3] += np.einsum('ni,nij->nj', -dq[1::2], R)
    ic_stream[1::2,3:6] += np.einsum('ni,nij->nj', -dp[1::2], R)

    return ic_stream
    
# For comparison Fardal+15 method
# Originally implemented by Eugene
def create_ic_fardal15(rng, pot_host, orb_sat, mass_sat, time_strip,time_total, gala_modified=False):
    N = len(orb_sat)
    x, y, z, vx, vy, vz = orb_sat.T
    R, L, r = get_rot_mat(x, y, z, vx, vy, vz)
    d2Phi_dr2 = get_d2Phi_dr2(pot_host, x, y, z, time_strip)
    
    # compute the Jacobi radius and the relative velocity at this radius for each point on the trajectory
    Omega = L / r**2
    rj = (agama.G * mass_sat / (Omega**2 - d2Phi_dr2))**(1./3)
    vj = Omega * rj
    
    # assign positions and velocities (in the satellite reference frame) of particles
    # leaving the satellite at both lagrange points.
    rj = np.repeat(rj, 2) * np.tile([1, -1], N)
    vj = np.repeat(vj, 2) * np.tile([1, -1], N)
    mean_x  = 2.0
    disp_x  = 0.5 if gala_modified else 0.4
    disp_z  = 0.5
    mean_vy = 0.3
    disp_vy = 0.5 if gala_modified else 0.4
    disp_vz = 0.5
    rx  = rng.normal(size=2*N) * disp_x + mean_x
    rz  = rng.normal(size=2*N) * disp_z * rj
    rvy =(rng.normal(size=2*N) * disp_vy + mean_vy) * vj * (rx if gala_modified else 1)
    rvz = rng.normal(size=2*N) * disp_vz * vj
    rx *= rj
    ic_stream = np.tile(orb_sat, 2).reshape(2*N, 6)
    ic_stream[:,0:3] += np.einsum('ni,nij->nj',
        np.column_stack([rx,  rx*0, rz ]), np.repeat(R, 2, axis=0))
    ic_stream[:,3:6] += np.einsum('ni,nij->nj',
        np.column_stack([rx*0, rvy, rvz]), np.repeat(R, 2, axis=0))
    return ic_stream

def create_stream(create_ic_method, rng, time_total, num_particles, pot_host, posvel_sat, mass_sat, pot_sat=None, **kwargs):
    
    # integrate the orbit of the progenitor from its present-day posvel (at time t=0)
    # back in time for an interval time_total, storing the trajectory at num_steps points
    time_sat, orbit_sat = agama.orbit(potential=pot_host, ic=posvel_sat,
        time=time_total, trajsize=num_particles//2)
    if time_total < 0:
        # reverse the arrays to make them increasing in time
        time_sat  = time_sat [::-1]
        orbit_sat = orbit_sat[::-1]

    # at each point on the trajectory, create a pair of seed initial conditions
    # for particles released at Lagrange points
    
    ic_stream = create_ic_method(rng, pot_host, orbit_sat[:-1], mass_sat, time_sat[:-1],time_total,**kwargs)
    time_seed = np.repeat(time_sat[:-1], 2)
    
    if pot_sat is None:
        pot_tot = pot_host
    else:
        # include the progenitor's potential
        traj = np.column_stack([time_sat, orbit_sat])
        pot_traj = agama.Potential(potential=pot_sat, center=traj)
        pot_tot = agama.Potential(pot_host, pot_traj)
        
    xv_stream = np.vstack(agama.orbit(potential=pot_tot,
        ic=ic_stream, time=-time_seed if time_total<0 else time_total-time_seed, timestart=time_seed, trajsize=1)[:,1])
    return time_sat, orbit_sat, xv_stream

def create_stream_with_history(create_ic_method, rng, time_total, num_particles,
                               pot_host, posvel_sat, mass_sat, pot_sat=None,
                               dt_traj=0.01, **kwargs):
    """Chen-style stream generation, additionally returning every particle's trajectory.

    Returns
    -------
    time_sat, orbit_sat : progenitor trajectory (increasing time; same array that
                          centres the moving satellite potential)
    time_seed : (Np,) release times
    orbs      : agama.orbit output, orbs[i] = (t_i, w_i) trajectory of particle i
    pot_tot   : the total potential used (host [+ moving satellite])
    """
    time_sat, orbit_sat = agama.orbit(potential=pot_host, ic=posvel_sat,
        time=time_total, trajsize=num_particles//2)
    if time_total < 0:
        time_sat  = time_sat [::-1]
        orbit_sat = orbit_sat[::-1]

    ic_stream = create_ic_method(rng, pot_host, orbit_sat[:-1], mass_sat,time_sat[:-1],time_total, **kwargs)
    time_seed = np.repeat(time_sat[:-1], 2)

    if pot_sat is None:
        pot_tot = pot_host
    else:
        traj = np.column_stack([time_sat, orbit_sat])
        pot_tot = agama.Potential(pot_host, agama.Potential(potential=pot_sat, center=traj))

    t_end    = 0.0 if time_total < 0 else time_total
    duration = t_end - time_seed                       # >= 0 by construction
    nsamp    = np.maximum(2, np.ceil(duration/dt_traj).astype(int) + 1)

    orbs = agama.orbit(potential=pot_tot, ic=ic_stream, time=duration,
                       timestart=time_seed, trajsize=nsamp)
    return time_sat, orbit_sat, time_seed, orbs, pot_tot


def unwrap_stream_angle(time_sat, orbit_sat, time_seed, orbs, jump_tol=2.5):
    """Unwrapped in-plane angle of each particle relative to the progenitor.

    Uses the same triad as get_rot_mat: e1 = r_hat(prog), e3 = L_hat(prog),
    e2 = e3 x e1 (points along the direction of orbital motion, so the leading
    arm acquires psi > 0 and the trailing arm psi < 0).

    Returns
    -------
    psi      : (Np,) unwrapped final angle [rad]; continuous across +-pi
    k        : (Np,) wrap index, floor((psi+pi)/2pi); progenitor wrap is k = 0
    psi0     : (Np,) angle at release (should be << 1 rad -- diagnostic)
    max_jump : (Np,) largest |Delta psi| between consecutive samples [rad]
    ok       : (Np,) True where max_jump < jump_tol (< pi required for validity)
    """
    prog = CubicSpline(time_sat, orbit_sat, axis=0)
    tmin, tmax = time_sat[0], time_sat[-1]

    # gather all sample times in one array -> single spline + triad evaluation
    tlist  = [np.asarray(o[0], float) for o in orbs]
    lens   = np.array([len(t) for t in tlist])
    t_all  = np.concatenate(tlist)

    # empirical check of the time convention: absolute vs relative to timestart
    t0     = np.array([t[0] for t in tlist])
    abs_ok = np.max(np.abs(t0 - time_seed))
    rel_ok = np.max(np.abs(t0))
    if abs_ok > 1e-6 and rel_ok < 1e-6:      # times are relative to timestart
        t_all = t_all + np.repeat(time_seed, lens)
        print('note: agama.orbit returned times relative to timestart; shifted to absolute.')
    pw = prog(np.clip(t_all, tmin, tmax))
    R, _, _ = get_rot_mat(*pw.T)

    x_all = np.concatenate([np.asarray(o[1])[:, :3] for o in orbs], axis=0)
    s1 = np.einsum('nj,nj->n', x_all, R[:, 0, :])
    s2 = np.einsum('nj,nj->n', x_all, R[:, 1, :])
    ang = np.arctan2(s2, s1)

    psi   = np.empty(len(orbs))
    psi0  = np.empty(len(orbs))
    mjump = np.zeros(len(orbs))
    edges = np.concatenate([[0], np.cumsum(lens)])
    for i in range(len(orbs)):
        a = np.unwrap(ang[edges[i]:edges[i+1]])
        psi[i], psi0[i] = a[-1], a[0]
        if len(a) > 1:
            mjump[i] = np.abs(np.diff(a)).max()
    k  = np.floor((psi + np.pi) / (2*np.pi)).astype(int)
    ok = mjump < jump_tol
    return psi#, k, psi0, mjump, ok

def create_potTotal(potMW,time_total,massLMC,radiusLMC,radiusLMC_max,lambda_df,posvelLMC=np.array([-1.03123226, -40.61613304, -27.53945439,   -56.28965995, -229.10644953,  216.89944591])):

    if radiusLMC >= 8:
        bminCouLog = 2.2*radiusLMC-14
    else:
        bminCouLog = 0.45*radiusLMC
    
    potLMC     = agama.Potential(type              = 'spheroid',
                                 mass              = 1.,
                                 scaleradius       = radiusLMC,
                                 outercutoffradius = radiusLMC_max,
                                 gamma             = 1,
                                 beta              = 3)

    massLMC_total = massLMC/potLMC.enclosedMass(20.)

    potLMC     = agama.Potential(type              = 'spheroid',
                                 mass              = massLMC_total,
                                 scaleradius       = radiusLMC,
                                 outercutoffradius = radiusLMC_max,
                                 gamma             = 1,
                                 beta              = 3)

    # This computes the past orbits of the Milky Way and the LMC

    def difeq(vars, t):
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
        sigma = 120. #sigmafnc(dist)     # approximate MW velocity dispersion at this point
        # distance-dependent Coulomb logarithm
        # (an approximation that best matches the results of N-body simulations)
        couLog= max(0, np.log(dist / bminCouLog))
        X     = vmag / (sigma * 2**.5)
        drag  = -lambda_df*(4*np.pi * rho * dv / vmag *
                  (scipy.special.erf(X) - 2/np.pi**.5 * X * np.exp(-X*X)) *
                  massLMC_total * agama.G**2 / vmag**2 * couLog)   # dynamical friction force
        return np.hstack((v0, f0, v1, f1 + drag))

    Tcurr = 0
    Trewind = -time_total
    
    Tstep   = 1./64
    tgrid   = np.linspace(Trewind, Tcurr, round((Tcurr-Trewind)/Tstep)+1)
    ic      = np.hstack((np.zeros(6), posvelLMC))
    sol     = scipy.integrate.odeint(difeq, ic, tgrid[::-1])[::-1]

    # This sets up the combined potential of the Milky Way and the LMC

    trajLMC = np.column_stack([tgrid, sol[:,6:12] - sol[:,0:6]])
    # MW trajectory in the inertial frame
    trajMWx = agama.Spline(tgrid, sol[:,0], der=sol[:,3])
    trajMWy = agama.Spline(tgrid, sol[:,1], der=sol[:,4])
    trajMWz = agama.Spline(tgrid, sol[:,2], der=sol[:,5])
    # MW centre acceleration is minus the second derivative of its trajectory in the inertial frame
    accMW   = np.column_stack([tgrid, -trajMWx(tgrid, 2), -trajMWy(tgrid, 2), -trajMWz(tgrid, 2)])
    potacc  = agama.Potential(type='UniformAcceleration', file=accMW)
    potLMCm = agama.Potential(potential=potLMC, center=trajLMC)  # potential of the moving LMC

    # finally, the total time-dependent potential in the non-inertial MW-centric reference frame
    potTotal= agama.Potential(potMW, potLMCm, potacc)

    return potTotal,trajLMC

def short_axis_to_euler(n, psi=0.0):
    """agama 'orientation' angles putting the model's intrinsic z axis along n.
    psi spins the intrinsic x,y axes about n (irrelevant if axisRatioY == 1)."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    if n[0] < 0: n = -n                      # headless axis; keeps beta in [0, pi/2]
    beta  = np.arccos(np.clip(n[2], -1, 1))
    alpha = 0.0 if np.hypot(n[0], n[1]) < 1e-12 else np.arctan2(n[0], -n[1])
    return alpha, beta, psi                  # gamma IS the roll about n

potbulge = dict(Type='Spheroid', mass=51600*232500, scaleRadius=0.2, outerCutoffRadius=1.8, gamma=0.0, beta=1.8)
potdisk  = dict(Type='Disk', SurfaceDensity=3803.5*232500, scaleRadius=3.0, scaleHeight=-0.4)
potbary  = agama.Potential(potbulge, potdisk)


def makemw(vc_30,scaleRadius, gamma, beta, alpha, q_in, q_out, p_out, alpha_q, beta_q, gamma_q, shapeRadius, show=False):
    params = dict(Type='Spheroid', outerCutoffRadius=500, cutoffStrength=2,
        gamma=gamma, beta=beta, alpha=alpha, scaleRadius=scaleRadius, densityNorm=1)
    pot0 = agama.Potential(**params)
    r0   = 30.
    vcr0 = (-r0*pot0.force(r0,0,0)[0])**0.5
    params['densityNorm'] = (vc_30/vcr0)**2
    dens = agama.Density(params)
    ca,sa= np.cos(alpha_q), np.sin(alpha_q)
    cg,sg= np.cos(gamma_q), np.sin(gamma_q)
    def mydens(x):
        r2 = np.sum(x**2, axis=1)
        ch = 1 / (1 + r2 / shapeRadius**2)  # changeover fnc: 1 at small radii, 0 at large radii
        q  = q_out + (q_in-q_out) * ch
        p  = p_out + ( 1  -p_out) * ch
        cb,sb= np.cos(beta_q*(1-ch)), np.sin(beta_q*(1-ch))
        xp, yp, zp = np.einsum('ijk,kj->ik', np.array( [
            [ ca*cg - sa*cb*sg,  sa*cg + ca*cb*sg, sb*sg],
            [-ca*sg - sa*cb*cg, -sa*sg + ca*cb*cg, sb*cg],
            [         sa*sb   ,         -ca*sb   , cb   ] ]), x)
        rt = (xp**2 + (yp/p)**2 + (zp/q)**2)**0.5 * (p*q)**(1./3)
        return dens.density(np.column_stack((rt, rt*0, rt*0)))
    lmax = 12
    pothalo = agama.Potential(type='multipole', density=mydens,
        lmax=lmax, mmax=lmax, symmetry='r', rmin=1e-2, rmax=1e3)
    potmw = agama.Potential(potbary[0], agama.Potential(type='multipole',
        density=agama.Density(pothalo, potbary[1]), lmax=16, mmax=lmax, symmetry='r', rmin=1e-2, rmax=1e3))
    #potmw = agama.Potential(potbary, pothalo)  <<< would be nearly identical, but less efficient
    '''print('MW Vcirc at 8kpc=%g, at 20kpc=%g, at 50kpc=%g' %
        ((-potmw.force(8,0,0)[0]*8)**0.5, (-potmw.force(20,0,0)[0]*20)**0.5, (-potmw.force(50,0,0)[0]*50)**0.5))'''
    return potmw

def create_stream_restricted_nbody_rewind(
    time_total, pot_host, posvel_sat, xv_parts, mass_parts):
    """
    Create a stream using the "restricted N-body method", which follow the orbits of particles 
    both inside the progenitor and after they become stripped, and updates the potential of the progenitor
    self-consistently (approximating it as spherical).
    Arguments:
        time_total:  duration of time for stream generation 
            (positive; orbit of the progenitor integrated from present day (t=0) back to time -time_total).
        pot_host:    an instance of agama.Potential for the host galaxy.
        posvel_sat:  present-day position and velocity of the satellite (array of length 6).
        xv:          position and velocities of each particle (shape: num_particles, 6)
        mass:        mass of each particle (array of length num_particles)
    Return:
        xv_stream: position and velocity of stream particles at present time (shape: num_particles, 6).

    """
    # get initial potential of the satellite
    pot_sat = agama.Potential(type='multipole', particles=(xv_parts[:,0:3], mass_parts), symmetry='r',lmax=2)
    
    # integrate the orbit of the progenitor from its present-day posvel (at time t=0) back in time
    # for an interval time_total, storing the trajectory at every timestep of the ODE integrator
    # (as specified by trajsize=0) to ensure an accurate interpolation
    time_sat, orbit_sat = agama.orbit(potential=pot_host, ic=posvel_sat, time=-time_total,
                                      trajsize=0,dtype=float)

    # reverse the arrays to make them increasing in time
    time_sat  = time_sat [::-1]
    orbit_sat = orbit_sat[::-1]
    
    print('velocity dispersion in the progenitor: %g km/s' % np.std(xv_parts[:,3]))
    
    # shift the particles to the initial position/velocity of the satellite
    xv = xv_parts*1. + orbit_sat[0]
    
    
    time_begin = -time_total  # start of the simulation
    time_end   = 0.0
    time_index = 0
    wallclock_begin = time.time()

    stripping_time =  -time_total*np.ones(len(xv))
    
    while time_begin < time_end:
        # update interval is set to 2 timesteps of the original orbit integrator,
        # this choice makes it possible to resolve the rapid evolution around pericentre passages
        # in sufficient detail (though we still approximate the satellite potential as spherical)
        time_index = min(time_index+1, len(time_sat)-1)


        # initialize the time-dependent total potential (host + moving sat) on this time interval

        for counter in range(2):

            if counter == 0:
                pot_sat_for_step = pot_sat
            else:
                print('Loop {0}'.format(counter))
                pot_sat_for_step = agama.Potential(agama.Potential(potential=pot_sat, scale=[[time_begin, 1, 1], [time_sat[time_index], 0, 1]]),
                                                   agama.Potential(potential=pot_sat_guess, scale=[[time_begin, 0, 1], [time_sat[time_index], 1, 1]]) )
            
            
            pot_sat_moving = agama.Potential(potential=pot_sat_for_step, center=np.column_stack([time_sat, orbit_sat]))
            pot_total = agama.Potential(pot_host, pot_sat_moving)

            # compute the trajectories of all particles moving in the combined potential of
            # the host galaxy and the moving satellite.
            # to speed up computations, we use a less stringent accuracy parameter than the default value of 1e-8;
            # however, if one further loosens it to 1e-4, the satellite gets artificially disrupted too quickly!

            orbit_array = agama.orbit(ic=xv, potential=pot_total, dtype=float,trajsize=1, #separateTime=False,
                                      time=time_sat[time_index]-time_begin, timestart=time_begin, accuracy=1e-8, maxNumSteps=int(1e5))

            xv_guess = np.vstack(orbit_array[:,1])
        
            #xv_guess = np.vstack(agama.orbit(ic=xv, potential=pot_total, trajsize=1,
            #                                time=time_sat[time_index]-time_begin, timestart=time_begin, accuracy=1e-8, maxNumSteps=int(1e5))[:,1])

            # update the potential of the satellite (using a spherical monopole approximation),
            # subtracting the position of the satellite centre at the current time from particle coords
            xv_rel = xv_guess - orbit_sat[time_index]
            pot_sat_guess = agama.Potential(type='multipole', particles=(xv_rel[:,0:3], mass_parts), symmetry='r',lmax=2)
        
        xv = xv_guess*1.
        pot_sat = pot_sat_guess

        # update the potential of the satellite (using a spherical monopole approximation),
        # subtracting the position of the satellite centre at the current time from particle coords
        time_begin = time_sat[time_index]
        xv_rel = xv - orbit_sat[time_index]

        bound = pot_sat.potential(xv_rel[:,0:3]) + 0.5 * np.sum(xv_rel[:,3:6]**2, axis=1) < 0

        stripping_time[bound] = time_begin
        
        print('t=%6.3f, Phi(0)=%6.2f, bound mass=%5.0f' %
            (time_begin, pot_sat.potential(0,0,0), np.sum(mass_parts[bound])))
    
    print('wallclock time: %.1f s' % (time.time() - wallclock_begin))
    return xv, stripping_time

def eval_logL(phi2_prog,dist_prog,pm1_prog,pm2_prog,vhel_prog,vc_30,rs_NFW,gamma_NFW,beta_NFW,alpha_NFW,q_in,q_NFW,p_NFW,rs_shape,x_NFW,y_NFW,z_NFW,psi_NFW,M_LMC,rs_LMC,rmax_LMC,pmra_lmc,pmdec_lmc,vhel_lmc,dist_lmc,lambda_df,sigma_track,sigma_dm,sigma_pm1,sigma_pm2,sigma_vr,rs_plum,counter):

    #comm = MPI.COMM_WORLD
    pid = counter #comm.Get_rank() 

    time_total = 4.*1.0227

    M_prog = 2e7
    M_plum = M_prog

    num_particles = np.int64(1e5)

    rho_plum = 3.*M_plum/(4.*np.pi*rs_plum**3.)
    
    params_stars = dict(type='Spheroid',densityNorm=rho_plum,gamma=0.,beta=5.,alpha=2,scaleRadius=rs_plum,outerCutoffRadius=10*rs_plum,cutoffStrength=2.)

    
    pot_sat = agama.Potential(params_stars)
    
    plum_density = agama.Density(params_stars)
    
    df_plum = agama.DistributionFunction(type='quasispherical', potential=pot_sat, density=plum_density)

    xv_stars,mass_stars =  agama.GalaxyModel(potential=pot_sat, df=df_plum).sample(num_particles)

    alpha_euler, beta_euler, gamma_euler = short_axis_to_euler([x_NFW, y_NFW, z_NFW], psi_NFW)
    
    #scaleRadius, gamma, beta, alpha, q_in, q_out, p_out, alpha_q, beta_q, gamma_q, shapeRadius
    params = [vc_30,rs_NFW, gamma_NFW, beta_NFW, alpha_NFW, q_in, q_NFW, p_NFW, alpha_euler, beta_euler, gamma_euler,rs_shape]
    potMW = makemw(*params)

    pos_dwarf,vel_dwarf = pos6d_from_obs(0.,phi2_prog,dist_prog,pm1_prog,pm2_prog,vhel_prog,R_phi12_radec=R_phi12_radec)

    pos_LMC,vel_LMC = pos6d_from_obs(78.76,-69.19,dist_lmc,pmra_lmc,pmdec_lmc,vhel_lmc,R_phi12_radec=np.diag([1,1,1]))

    pos6d_LMC = np.hstack([pos_LMC,vel_LMC])
    pos6d_dwarf = np.hstack([pos_dwarf,vel_dwarf])
  
    potMWLMC,trajLMC = create_potTotal(potMW,time_total,M_LMC,rs_LMC,rmax_LMC,lambda_df,pos6d_LMC)
    
    xv_stream, t_strip = create_stream_restricted_nbody_rewind(time_total, potMWLMC, pos6d_dwarf, xv_stars, mass_stars)
    
    ss = np.random.choice(range(len(xv_stream)),len(xv_stream)//2,replace=False)
    
    xv_stream = xv_stream[ss]
    t_strip = t_strip[ss]

    phi1,phi2,dist,pm1,pm2,vgsr = obs_from_pos6d(xv_stream[:,:3],xv_stream[:,3:6],R_phi12_radec=R_phi12_radec,reflex_correction=True)
    phi1,phi2,dist,pm1,pm2,vhel = obs_from_pos6d(xv_stream[:,:3],xv_stream[:,3:6],R_phi12_radec=R_phi12_radec)

    phi1,phi2,dist,pm1,pm2,vgsr = obs_from_pos6d(xv_stream[:,:3],xv_stream[:,3:6],R_phi12_radec=R_phi12_radec,reflex_correction=True)
    phi1,phi2,dist,pm1,pm2,vhel = obs_from_pos6d(xv_stream[:,:3],xv_stream[:,3:6],R_phi12_radec=R_phi12_radec)

    logL_st, logL_pm1, logL_pm2, logL_dist, logL_vr,logL_likef_stars, logL, p_mem_stars = logL_calculator(phi1,phi2,dist,pm1,pm2,vgsr,sigma_track,sigma_dm,sigma_pm1,sigma_pm2,sigma_vr,0.03,pid)

    fileout = open('save_logL_{0}.txt'.format(pid),'a')    

    print(phi2_prog,dist_prog,pm1_prog,pm2_prog,vhel_prog,vc_30,rs_NFW,gamma_NFW,beta_NFW,alpha_NFW,q_in,q_NFW,p_NFW,rs_shape,x_NFW,y_NFW,z_NFW,psi_NFW,M_LMC,rs_LMC,rmax_LMC,pmra_lmc,pmdec_lmc,vhel_lmc,dist_lmc,lambda_df,sigma_track,sigma_dm,sigma_pm1,sigma_pm2,sigma_vr,logL_st, logL_pm1, logL_pm2, logL_dist, logL_vr,logL_likef_stars, logL,file=fileout)

    fileout.close()
    
    return xv_stream,t_strip,logL
    '''return logL_st, logL_pm1, logL_pm2, logL_dist, logL_vr,logL_likef_vel, logL_likef_sky, logL'''
    
def logL_calculator(phi1,phi2,dist,pm1,pm2,vgsr,sigma_track,sigma_dm,sigma_pm1,sigma_pm2,sigma_vr,f_bg,pid):
    
    def return_mlhood(phi1_data,phi2_data,phi1_mid):
        def lhood(args):
            a_guess = args[0]
            b_guess = args[1]
            sigma_guess = args[2]
            sigma_eff = (sigma_guess**2.)**0.5
            phi2_guess = a_guess*(phi1_data-phi1_mid)+b_guess
            return np.sum(np.log(sigma_eff)+(phi2_data-phi2_guess)**2./(2.*sigma_eff**2.))

        def dlhood(args):
            a_guess = args[0]
            b_guess = args[1]
            sigma_guess = args[2]
            sigma_eff = (sigma_guess**2.)**0.5
            phi2_guess = a_guess*(phi1_data-phi1_mid)+b_guess
            dlogLda = -np.sum((phi2_data-phi2_guess)/(sigma_eff**2.)*(phi1_data-phi1_mid))
            dlogLdb = -np.sum((phi2_data-phi2_guess)/(sigma_eff**2.))
            dlogLdsigma = np.sum(1./sigma_guess - (phi2_data-phi2_guess)**2./(sigma_guess**3.))
            return np.array([dlogLda,dlogLdb,dlogLdsigma])


        result = scipy.optimize.fmin_bfgs(lhood,[0.,np.mean(phi2_data),np.std(phi2_data)],fprime=dlhood,full_output=True,disp=False)

        a_estimate = result[0][0]
        a_error = scipy.linalg.sqrtm(result[3])[0][0]

        b_estimate = result[0][1]
        b_error = scipy.linalg.sqrtm(result[3])[1][1]

        sigma_estimate = result[0][2]
        sigma_error = scipy.linalg.sqrtm(result[3])[2][2]

        mu_model = b_estimate
        sigma_model = sigma_estimate
        sigma_mu_model = b_error

        return mu_model,sigma_model,sigma_mu_model

    logL = 0.
    
    dL0 = track_arr['phi1'][1]-track_arr['phi1'][0]

    logL_st = 0.
    
    for counter in range(len(track_arr)):
        t_var = track_arr['phi1'][counter]
        mask = np.where((phi1 > t_var-dL0/2.)*(phi1 < t_var+dL0/2.))[0]
        if len(mask) > 5:
            phi1_data = phi1[mask]
            phi2_data = phi2[mask]
            phi1_mid = t_var

            mu_model,sigma_model,sigma_mu_model = return_mlhood(phi1_data,phi2_data,phi1_mid)

        else:
            phi2_model_nearest = phi2[np.argpartition(np.abs(phi1 - t_var), 19)[:20]].mean()
            sigma = (track_arr['ephi2'][counter]**2. + sigma_track**2.)**0.5
            logL_st -= 100.*(1. + np.abs(phi2_model_nearest - track_arr['phi2'][counter])/sigma)
            continue
        
        mu_obs = track_arr['phi2'][counter]
        
        sigma_obs = track_arr['ephi2'][counter]

        #print('Track: ',t_var,sigma_obs,sigma_mu_model, sigma_model)
        
        sigma = (sigma_mu_model**2.+sigma_obs**2.+sigma_track**2.)**0.5

        logL_st -= np.log(np.sqrt(2.*np.pi*sigma**2.))+0.5*(mu_model-mu_obs)**2./(sigma)**2.

    logL += logL_st

    logL_dist = 0.

    dm_stream = 5.*np.log10(dist)+10.

    dL0 = dm_arr['phi1'][1]-dm_arr['phi1'][0]

    for counter in range(len(dm_arr)):
        t_var = dm_arr['phi1'][counter]
        mask = np.where((phi1 > t_var-dL0/2.)*(phi1 < t_var+dL0/2.))[0]
        if len(mask) > 5:
            phi1_data = phi1[mask]
            phi2_data = dm_stream[mask]
            phi1_mid = t_var
            mu_model,sigma_model,sigma_mu_model = return_mlhood(phi1_data,phi2_data,phi1_mid)
            
        else:
            dm_model_nearest = dm_stream[np.argpartition(np.abs(phi1 - t_var), 19)[:20]].mean()
            sigma = (dm_arr['edm'][counter]**2. + sigma_dm**2.)**0.5
            logL_dist -= 100.*(1. + np.abs(dm_model_nearest - dm_arr['dm'][counter])/sigma)
            continue

        mu_obs = dm_arr['dm'][counter]
            
        sigma_obs = dm_arr['edm'][counter]

        #print('Dist: ',t_var,sigma_obs,sigma_mu_model, sigma_model)
        
        sigma = (sigma_mu_model**2.+sigma_obs**2.+sigma_dm**2.)**0.5

        logL_dist -= np.log(np.sqrt(2.*np.pi*sigma**2.))+0.5*(mu_model-mu_obs)**2./(sigma)**2.

    logL += logL_dist

    logL_pm1 = 0.

    dL0 = pm1_arr['phi1'][1]-pm1_arr['phi1'][0]

    for counter in range(len(pm1_arr)):
        t_var = pm1_arr['phi1'][counter]
        mask = np.where((phi1 > t_var-dL0/2.)*(phi1 < t_var+dL0/2.))[0]
        if len(mask) > 5:
            phi1_data = phi1[mask]
            phi2_data = pm1[mask]
            phi1_mid = t_var
 
            mu_model,sigma_model,sigma_mu_model = return_mlhood(phi1_data,phi2_data,phi1_mid)
            
        else:
            pm1_model_nearest = pm1[np.argpartition(np.abs(phi1 - t_var), 19)[:20]].mean()
            sigma = (pm1_arr['epmphi1'][counter]**2. + sigma_pm1**2.)**0.5
            logL_pm1 -= 100.*(1. + np.abs(pm1_model_nearest - pm1_arr['pmphi1'][counter])/sigma)
            continue

        mu_obs = pm1_arr['pmphi1'][counter]
            
        sigma_obs = pm1_arr['epmphi1'][counter]

        #print('pm1: ',t_var,sigma_obs,sigma_mu_model, sigma_model)
        
        sigma = (sigma_mu_model**2.+sigma_obs**2.+sigma_pm1**2.)**0.5

        logL_pm1 -= np.log(np.sqrt(2.*np.pi*sigma**2.))+0.5*(mu_model-mu_obs)**2./(sigma)**2.

    logL += logL_pm1

    logL_pm2 = 0.

    dL0 = pm2_arr['phi1'][1]-pm2_arr['phi1'][0]

    for counter in range(len(pm2_arr)):
        t_var = pm2_arr['phi1'][counter]
        mask = np.where((phi1 > t_var-dL0/2.)*(phi1 < t_var+dL0/2.))[0]
        if len(mask) > 5:
            phi1_data = phi1[mask]
            phi2_data = pm2[mask]
            phi1_mid = t_var

            mu_model,sigma_model,sigma_mu_model = return_mlhood(phi1_data,phi2_data,phi1_mid)
            
        else:
            pm2_model_nearest = pm2[np.argpartition(np.abs(phi1 - t_var), 19)[:20]].mean()
            sigma = (pm2_arr['epmphi2'][counter]**2. + sigma_pm2**2.)**0.5
            logL_pm2 -= 100.*(1. + np.abs(pm2_model_nearest - pm2_arr['pmphi2'][counter])/sigma)
            continue

        mu_obs = pm2_arr['pmphi2'][counter]
            
        sigma_obs = pm2_arr['epmphi2'][counter]

        #print('pm2: ',t_var,sigma_obs,sigma_mu_model, sigma_model)
        
        sigma = (sigma_mu_model**2.+sigma_obs**2.+sigma_pm2**2.)**0.5

        logL_pm2 -= np.log(np.sqrt(2.*np.pi*sigma**2.))+0.5*(mu_model-mu_obs)**2./(sigma)**2.

                
    logL += logL_pm2
    
    logL_vr = 0.

    dL0 = rv_arr['phi1'][1]-rv_arr['phi1'][0]

    for counter in range(len(rv_arr)):
        t_var = rv_arr['phi1'][counter]
        mask = np.where((phi1 > t_var-dL0/2.)*(phi1 < t_var+dL0/2.))[0]
        if len(mask) > 5:
            phi1_data = phi1[mask]
            phi2_data = vgsr[mask]
            phi1_mid = t_var

            mu_model,sigma_model,sigma_mu_model = return_mlhood(phi1_data,phi2_data,phi1_mid)
        else:
            vr_model_nearest = vgsr[np.argpartition(np.abs(phi1 - t_var), 19)[:20]].mean()
            sigma = (rv_arr['erv'][counter]**2. + sigma_vr**2.)**0.5
            logL_vr -= 100.*(1. + np.abs(vr_model_nearest - rv_arr['rv_gsr'][counter])/sigma)
            continue

        mu_obs = rv_arr['rv_gsr'][counter]

        sigma_obs = rv_arr['erv'][counter]

        #print('vgsr: ',t_var,sigma_obs,sigma_mu_model, sigma_model)
        
        sigma = (sigma_mu_model**2.+sigma_obs**2.+sigma_vr**2.)**0.5

        logL_vr -= np.log(np.sqrt(2.*np.pi*sigma**2.))+0.5*(mu_model-mu_obs)**2./(sigma)**2.

    logL += logL_vr

    bandx = 0.5           # deg,   kernel along the stream
    bandy = 0.3           # deg,   kernel across the stream
    bandv = 2.0           # km/s,  velocity kernel (star errors added in quadrature)
 
    P_b   = f_bg          # prior probability that a star is not a member
    Y_b   = 0.            # km/s,  mean of the background velocity distribution
    V_b   = 100.**2.      # (km/s)^2, its variance
 
    def field_chords(x0, fields):
        """The phi2 intervals covered by the fields at a given phi1, merged where they overlap.
        The max() in the merge is required: with equal field radii a narrow chord can be nested
        inside a wide one, and without it the merged interval would be truncated."""
        dd = fields[:, 2]**2. - (x0 - fields[:, 0])**2.
        mask = np.where(dd > 0.)[0]
        if len(mask) == 0:
            return []
        lo = fields[mask, 1] - dd[mask]**0.5
        hi = fields[mask, 1] + dd[mask]**0.5
        order = np.argsort(lo)
        lo, hi = lo[order], hi[order]
        out = [[lo[0], hi[0]]]
        for a, b in zip(lo[1:], hi[1:]):
            if a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out

    def log_chord_mass(a, b, y, h):
        """log of the mass of a Gaussian of width h centred on y inside [a, b], stable in both tails."""
        ua, ub = (a - y)/h, (b - y)/h                       # ua < ub
        out = np.empty_like(y)
        lo = ub <= 0.                                       # y above the window: both in the lower tail
        hi = ua >= 0.                                       # y below the window: both in the upper tail
        mid = ~(lo | hi)                                    # window straddles y: no cancellation
        out[lo] = log_ndtr(ub[lo]) + np.log1p(-np.exp(log_ndtr(ua[lo]) - log_ndtr(ub[lo])))
        out[hi] = log_ndtr(-ua[hi]) + np.log1p(-np.exp(log_ndtr(-ub[hi]) - log_ndtr(-ua[hi])))
        out[mid] = np.log(ndtr(ub[mid]) - ndtr(ua[mid]))
        return out
    
    def likef_stars(data):
        """log L summed over the observed stars, and their membership probabilities."""
 
        xdat, ydat, vdat, evdat, fields = data
 
        if len(xmod) == 0:
            return -np.inf, np.zeros(len(xdat))
 
        lwx = -0.5*((xdat[:, None] - xmod[None, :])/bandx)**2.
 
        sv2 = bandv**2. + evdat[:, None]**2.
 
        lnum = (lwx
                - 0.5*((ydat[:, None] - ymod[None, :])/bandy)**2.
                - 0.5*np.log(2.*np.pi*bandy**2.)
                - 0.5*(vdat[:, None] - vmod[None, :])**2./sv2
                - 0.5*np.log(2.*np.pi*sv2))

        lmass = np.full((len(xdat), len(xmod)), -np.inf)
        width = np.zeros(len(xdat))
        for i in range(len(xdat)):
            for a, b in field_chords(xdat[i], fields):
                lmass[i] = np.logaddexp(lmass[i], log_chord_mass(a, b, ymod, bandy))
                width[i] += b - a
 
        lden = lwx + lmass
 
        lp_str = (scipy.special.logsumexp(lnum, axis=1)
                  - scipy.special.logsumexp(lden, axis=1))
 
        lp_bg = (-np.log(np.maximum(width, 1e-300))
                 - 0.5*(vdat - Y_b)**2./(V_b + evdat**2.)
                 - 0.5*np.log(2.*np.pi*(V_b + evdat**2.)))
 
        lstar = np.logaddexp(np.log(1. - P_b) + lp_str, np.log(P_b) + lp_bg)
 
        p_mem = np.exp(np.log(1. - P_b) + lp_str - lstar)
 
        ret = lstar.sum()
 
        if not np.isfinite(ret):
            return -np.inf, p_mem
        return ret, p_mem

    mask_model = np.where(phi1 < -70.)[0]

    xmod, ymod, vmod = phi1[mask_model], phi2[mask_model], vgsr[mask_model]

    data = phi1_oc, phi2_oc, oc_arr['vgsr'], oc_arr['vel_std'], fields
 
    logL_likef_stars, p_mem_stars = likef_stars(data)
 
    logL += logL_likef_stars

    if make_plots:
    
        fig,ax = plt.subplots(5,1,sharex=True)

        model_color = 'deepskyblue'

        ax[0].set_xlim(-100.,150.)

        ax[0].scatter(phi1,phi2,s=1,alpha=0.1,c=model_color,rasterized=True)

        ax[0].scatter(phi1_oc[p_mem_stars<0.9],phi2_oc[p_mem_stars<0.9],c='k',s=1)
        ax[0].scatter(phi1_oc[p_mem_stars>=0.9],phi2_oc[p_mem_stars>=0.9],c='r',s=1)
    
        ax[0].errorbar(track_arr['phi1'],track_arr['phi2'],yerr=track_arr['ephi2'],c='r',marker='o',ecolor='r',markerfacecolor='r',capsize=3,linestyle='None',ms=1)
        
        mu_stream = 5.*np.log10(dist)+10.
        ax[1].scatter(phi1,mu_stream,s=1,alpha=0.1,c=model_color,rasterized=True)
        ax[1].errorbar(dm_arr['phi1'],dm_arr['dm'],yerr=dm_arr['edm'],c='r',marker='o',ecolor='r',markerfacecolor='r',capsize=3,linestyle='None',ms=1)
    
        ax[2].scatter(phi1,pm1,s=1,alpha=0.1,c=model_color,rasterized=True)
        ax[2].errorbar(pm1_arr['phi1'],pm1_arr['pmphi1'],yerr=pm1_arr['epmphi1'],c='r',marker='o',ecolor='r',markerfacecolor='r',capsize=3,linestyle='None',ms=1)
        ax[2].set_ylim(-1,5)

        ax[2].scatter(phi1_oc,pm1_oc,c='k',s=1)
    
        ax[3].scatter(phi1,pm2,s=1,alpha=0.1,c=model_color,rasterized=True)
        ax[3].errorbar(pm2_arr['phi1'],pm2_arr['pmphi2'],yerr=pm2_arr['epmphi2'],c='r',marker='o',ecolor='r',markerfacecolor='r',capsize=3,linestyle='None',ms=1)
        ax[3].set_ylim(0,2.5)

        ax[3].scatter(phi1_oc,pm2_oc,c='k',s=1)
    
        ax[4].scatter(phi1,vgsr,s=1,alpha=0.1,c=model_color,rasterized=True)

        ax[4].scatter(phi1_oc[p_mem_stars<0.9],oc_arr['vgsr'][p_mem_stars<0.9],c='k',s=1)
        ax[4].scatter(phi1_oc[p_mem_stars>=0.9],oc_arr['vgsr'][p_mem_stars>=0.9],c='r',s=1)
    
        ax[4].errorbar(rv_arr['phi1'],rv_arr['rv_gsr'],yerr=rv_arr['erv'],c='r',marker='o',ecolor='r',markerfacecolor='r',capsize=3,linestyle='None',ms=1)

    
        ax[4].set_ylabel(r'$v_{\rm gsr}$'+'\n(km/s)',fontsize=12)
    
        ax[4].set_xlabel(r'$\phi_1$'+'\n(deg)',fontsize=12)
        ax[0].set_ylabel(r'$\phi_2$'+'\n(deg)',fontsize=12)
        ax[1].set_ylabel(r'm-M'+'\n(mag)',fontsize=12)
        ax[2].set_ylabel(r'$\mu_{\phi_1}^*$'+ '\n(mas/yr)',fontsize=12)
        ax[3].set_ylabel(r'$\mu_{\phi_2}$'+'\n(mas/yr)',fontsize=12)

        counter = 0

        ax[0].set_ylim(-20,7.)
        
        ax[1].yaxis.set_ticks([16,18,20])
        ax[2].yaxis.set_ticks([0,2,4])
        ax[3].yaxis.set_ticks([0,1,2])
        ax[4].yaxis.set_ticks([-200,0,200])
        ax[4].set_ylim(-250,250)
    
        ax[0].tick_params(labelsize=12)
        ax[1].tick_params(labelsize=12)
        ax[2].tick_params(labelsize=12)
        ax[3].tick_params(labelsize=12)
        ax[4].tick_params(labelsize=12)

        for i in range(5):
            ax[i].minorticks_on()
            ax[i].tick_params(which="both",direction='in')
            ax[i].yaxis.set_ticks_position('both')
            ax[i].xaxis.set_ticks_position('both')
   
    
        fig.align_ylabels()
    
        plt.tight_layout()
    
        plt.subplots_adjust(hspace=0)
    
        plt.savefig('oc_{0}_RN.png'.format(pid),dpi=500)

        plt.clf()
    
    return logL_st, logL_pm1, logL_pm2, logL_dist, logL_vr,logL_likef_stars, logL, p_mem_stars
