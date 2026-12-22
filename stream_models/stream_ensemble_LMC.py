"""Ensemble of Orphan-Chenab streams for random draws from the MCMC samples (present day only).

For each draw this runs stream_snapshots_LMC.run(..., final_only=True), i.e. exactly the same
model, LMC-kick / closest-approach / energy bookkeeping and OC membership as the best-fit
snapshot file, but stores only the present-day particle state. Each realisation also keeps the
progenitor and LMC orbits (10 Myr cadence; progenitor also at full resolution).

Samples: the MCMC sample files
  --fit kink     Tango_L_KDE_C_new_all_250_DE/mcmc_samples_OC_kink.h5    (fit with the kink stars)
  --fit spline   Tango_L_C_250_DE/mcmc_samples_OC_spline.h5              (spline-only fit)
with one dataset per parameter (one value per sample; sample i = step i // nwalkers, walker
i % nwalkers), q_NFW, 'logL' (the log-probability of each sample) and the attribute nwalkers.
Parameters are matched to the model by name. The spline-only fit has no f_bg: it is fixed
(--f-bg, default 0.1), the kink-star likelihood term is ignored and no member stars are
recorded; those files carry the track terms logL_track..logL_vr and logL_spline instead.

Output (in --outdir; default stream_ensemble_LMC for --fit kink, stream_ensemble_LMC_spline for
--fit spline):
  draws.h5           the selected draws: sample index, step and walker, the sample values as
                     stored in the sample file, the 32 model parameters and the sample log-prob
  stream_XXXX.h5     one file per draw (XXXX = draw index); same layout as stream_snapshots_LMC.h5
                     but with final/ instead of snapshots/. Root attrs give the draw index, the
                     sample's position in the file and its log-prob; OC_members/ attrs give
                     logL recomputed here.
A directory that already holds other draws is refused, so that streams of different draws
cannot be mixed: move it away or give another --outdir.

Default 1e4+2 particles: LMC/progenitor orbits are independent of this and closest-approach
statistics of the kink region agree with 4e4+2 to <0.1 kpc / <1 Myr for the best fit, while each
draw is ~4x faster; OC_members logL/p_mem then differ slightly from the fit (made with 4e4+2).
LMC/d_stream gives the closest stream-LMC distance at every 10 Myr snapshot.

Files are written to a temporary name and renamed when complete, so an interrupted run can be
restarted and will skip finished draws. Run from the Triaxial_MW directory (data files are
loaded relative to it). Serial:   python stream_ensemble_LMC.py --fit kink
MPI (one draw per rank at a time, one agama thread per rank):   srun python stream_ensemble_LMC.py --fit kink
"""
import argparse
import os
import time as _time

import numpy as np
import h5py
import agama

import stream_snapshots_LMC as S

SAMPLE_DIR = '/Users/de0012/Documents/Surrey/Gadget-3/Real_Streams/OC/Chen/'
FITS = {'kink':   dict(samples=SAMPLE_DIR + 'Tango_L_KDE_C_new_all_250_DE/mcmc_samples_OC_kink.h5',
                       outdir='stream_ensemble_LMC'),
        'spline': dict(samples=SAMPLE_DIR + 'Tango_L_C_250_DE/mcmc_samples_OC_spline.h5',
                       outdir='stream_ensemble_LMC_spline')}


def select_draws(sample_file, ndraw, seed=42, f_bg=0.1):
    """Random samples from the sample file, without replacement, and their 32 model parameters
    (S.PARAM_NAMES order). f_bg is used for sample files without f_bg (spline-only fit)."""
    with h5py.File(sample_file, 'r') as f:
        nwalkers = int(f.attrs['nwalkers'])
        lp = f['logL'][:]
        flat = np.flatnonzero(np.isfinite(lp))
        # random order, so any subset of draws (e.g. the first 100) is itself a fair sample
        pick = np.random.default_rng(seed).choice(flat, size=ndraw, replace=False)
        names = [k for k in f.keys() if k != 'logL']
        sample = np.column_stack([f[k][:][pick] for k in names])
        members = 'f_bg' in f                # spline-only fits: no kink stars in the likelihood
    stored = dict(zip(names, sample.T))
    params = np.empty((ndraw, len(S.PARAM_NAMES)))
    for i, name in enumerate(S.PARAM_NAMES):
        if name in stored:
            params[:, i] = stored[name]
        elif name == 'f_bg':
            params[:, i] = f_bg
        else:
            raise KeyError('%s has no dataset for the model parameter %s' % (sample_file, name))
    return dict(index=pick, step=pick // nwalkers, walker=pick % nwalkers, sample=sample, sample_names=names,
                params=params, log_prob=lp[pick], members=members, nwalkers=nwalkers, n_samples=len(lp))


def write_draws(fname, d, sample_file, seed):
    with h5py.File(fname, 'w') as h:
        h.attrs['sample_file'] = sample_file
        h.attrs['seed'] = seed
        h.attrs['nwalkers'] = d['nwalkers']
        h.attrs['n_samples'] = d['n_samples']
        h.attrs['description'] = ('draw k -> stream_%04d.h5; index = position in the sample file (step = index // '
                                  'nwalkers, walker = index % nwalkers); sample = the values stored there; '
                                  'params = the 32 eval_logL parameters (f_bg is fixed for spline-only fits)')
        for k in ('index', 'step', 'walker', 'sample', 'params', 'log_prob'):
            h.create_dataset(k, data=d[k])
        h['sample'].attrs['names'] = d['sample_names']
        h['params'].attrs['names'] = S.PARAM_NAMES


def check_draws(fname, d):
    """Stop if the draws already in this directory are not the ones selected now."""
    with h5py.File(fname, 'r') as h:
        same = h['params'].shape == d['params'].shape and np.array_equal(h['params'][:], d['params'])
    if not same:
        raise SystemExit('%s holds different draws.\nMove that directory away or give another --outdir, '
                         'so that streams of different draws are not mixed.' % fname)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fit', choices=sorted(FITS), default='kink', help='which fit to draw from (default: kink)')
    ap.add_argument('--samples', default=None, help='sample file (default: the file of --fit)')
    ap.add_argument('--outdir', default=None, help='output directory (default: the directory of --fit)')
    ap.add_argument('--ndraw', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42, help='seed for choosing the draws')
    ap.add_argument('--f-bg', type=float, default=0.1,
                    help='f_bg used for sample files without f_bg (spline-only fit), which do not fit it')
    ap.add_argument('--first', type=int, default=0, help='only run draws first..last-1 (for splitting jobs)')
    ap.add_argument('--last', type=int, default=None)
    ap.add_argument('--nparticles', type=int, default=int(1e4+2),
                    help='stream particles (default 1e4+2; the fit was made with 4e4+2, use 40002 for logL/p_mem\n'
                         'that match the fit exactly)')
    ap.add_argument('--dtype', default='f8')
    ap.add_argument('--threads', type=int, default=None, help='agama threads (default: all cores serial, 1 under MPI)')
    args = ap.parse_args()
    sample_file = args.samples or FITS[args.fit]['samples']
    outdir = args.outdir or FITS[args.fit]['outdir']

    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank, size = comm.Get_rank(), comm.Get_size()
    except ImportError:
        comm, rank, size = None, 0, 1
    agama.setNumThreads(args.threads if args.threads is not None else (1 if size > 1 else 0))

    d = select_draws(sample_file, args.ndraw, args.seed, args.f_bg)   # same on every rank
    members = d['members']
    os.makedirs(outdir, exist_ok=True)
    draws_file = os.path.join(outdir, 'draws.h5')
    if rank == 0 and not os.path.exists(draws_file):
        write_draws(draws_file, d, sample_file, args.seed)
    if comm is not None:
        comm.Barrier()
    check_draws(draws_file, d)

    last = args.ndraw if args.last is None else min(args.last, args.ndraw)
    todo = [k for k in range(args.first, last) if k % size == rank]
    for k in todo:
        fout = os.path.join(outdir, 'stream_%04d.h5' % k)
        if os.path.exists(fout):
            continue
        tmp = fout + '.tmp.%d' % rank
        tic = _time.time()
        attrs = dict(draw=k, sample_index=d['index'][k], sample_step=d['step'][k], sample_walker=d['walker'][k],
                     sample_log_prob=d['log_prob'][k], sample_file=sample_file)
        S.run(d['params'][k], tmp, num_particles=np.int64(args.nparticles), dtype=args.dtype,
              verbose=False, final_only=True, attrs=attrs, members=members)
        os.replace(tmp, fout)
        with h5py.File(fout, 'r') as h:
            if members:
                g = h['OC_members']
                info = 'logL %.3f (sample log-prob %.3f), %d OC stars p>%g' % (g.attrs['logL'], d['log_prob'][k],
                                                                              len(g['high_p/source_id']), g.attrs['p_cut'])
            else:
                info = 'track logL %.3f (sample log-prob %.3f)' % (h.attrs['logL_spline'], d['log_prob'][k])
        print('[rank %d] draw %04d (sample %d: step %d, walker %d): %s  [%.0f s]'
              % (rank, k, d['index'][k], d['step'][k], d['walker'][k], info, _time.time() - tic), flush=True)


if __name__ == '__main__':
    main()
