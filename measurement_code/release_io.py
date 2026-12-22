"""
Data access layer for the OC-kink paper with two modes of operation,
selected by the OC_DATA_MODE environment variable:

  live   -- (default when cache/delve_dr3.psav is present) read the internal
            data (WSDB query caches, internal S5 catalogue, raw S5 field
            headers) and WRITE the public caches/catalogues into
            data/ as a side effect. This is how the release
            is produced: the same code that makes the paper figures
            writes the released files, so they cannot desynchronise.
  cached -- read only those public files. This is what an outside user
            of the data release runs; no WSDB, no internal S5 data, no
            dustmaps are needed.

Everything is written into data/: the caches needed to re-make the
figures and the catalogues released with the paper. In the public
release that directory sits next to the code directory (../data).

All paths are relative to the current directory; run everything from the
directory containing this file.
"""
import os
import gc
import shutil
import datetime
import numpy as np
import astropy.table as atpy

S5_CAT = '../ting_streams/cats/cat_s5_dr3.7.fits'  # internal, live only
# (DR3.7 is what the spectroscopic sample sent to Denis for the
# dynamical fits was based on)
DELVE_PSAV = 'cache/delve_dr3.psav'  # 42 GB WSDB query cache, live only
RRL_PARENT_FITS = 'cache/rrcache3_dr3.fits'  # WSDB query cache, live only
# K23 best-fit model
OC_MODEL_SRC = 'external/from_denis/best_fit_oc_model.fits'

# phi1/phi2 box containing everything plotted in the DELVE and S5 figures
KINK_BOX_PHI1 = (-102, -48)
KINK_BOX_PHI2 = (-21, 21)

# data/ here; ../data in the public release (measurement_code/ + data/),
# recognised by the K23 knot tables not being next to the scripts.
# Must not depend on data/ existing: it is created on the first run.
DATA_DIR = 'data' if os.path.isdir('koposov23_fitses') else '../data'

# column -> (unit, description) of the released catalogues
COLINFO = {
    'source_id': (None, 'Gaia DR3 source_id'),
    'ra': ('deg', 'Gaia DR3 right ascension'),
    'dec': ('deg', 'Gaia DR3 declination'),
    'pmra': ('mas/yr', 'Gaia DR3 proper motion in RA'),
    'pmdec': ('mas/yr', 'Gaia DR3 proper motion in Dec'),
    'pm_error': ('mas/yr', 'sqrt(pmra_error*pmdec_error)'),
    'parallax': ('mas', 'Gaia DR3 parallax'),
    'parallax_error': ('mas', 'Gaia DR3 parallax uncertainty'),
    'phot_g_mean_mag': ('mag', 'Gaia DR3 G'),
    'phot_bp_mean_mag': ('mag', 'Gaia DR3 BP'),
    'phot_rp_mean_mag': ('mag', 'Gaia DR3 RP'),
    'ebv': ('mag', 'E(B-V) from Schlegel et al. (1998)'),
    'g': ('mag', 'DELVE DR3 wavg_mag_psf_g, not extinction corrected'),
    'r': ('mag', 'DELVE DR3 wavg_mag_psf_r, not extinction corrected'),
    'i': ('mag', 'DELVE DR3 wavg_mag_psf_i, not extinction corrected'),
    's_g': (None, 'DELVE DR3 spread_model_g'),
    's_r': (None, 'DELVE DR3 spread_model_r'),
    's_i': (None, 'DELVE DR3 spread_model_i'),
    'phi1': ('deg', 'stream longitude, pole (72,-14) deg, zero at RA=191.10487'),
    'phi2': ('deg', 'stream latitude'),
    'dm': ('mag', 'RR Lyrae distance modulus from G assuming [Fe/H]=-2'),
    'vel50': ('km/s', 'S5 heliocentric radial velocity (posterior median)'),
    'vel_std': ('km/s', 'S5 radial velocity uncertainty'),
    'vgsr': ('km/s', 'vel50 corrected for the Solar motion'),
    'feh50': (None, 'S5 [Fe/H] (posterior median)'),
    'feh_std': (None, 'S5 [Fe/H] uncertainty'),
    'logg50': (None, 'S5 log g (posterior median)'),
    'good_star_pb': (None, 'S5 probability of being a good star'),
    'best_sn_1700d': (None, 'S5 signal-to-noise, red arm (1700D)'),
    'best_sn_580v': (None, 'S5 signal-to-noise, blue arm (580V)'),
    'rv_sel': (None, 'within 30 km/s of the radial velocity spline'),
    'track_sel': (None, 'within 1.5 deg of the stream track'),
    'bhb_sel': (None, 'on the BHB ridge line'),
    'rgb_sel': (None, 'on the RGB ridge line (not bhb_sel)'),
}


def _set_colinfo(tab, colinfo):
    for c in tab.colnames:
        tab[c].unit, tab[c].description = colinfo[c]


MODE = os.environ.get('OC_DATA_MODE')
if MODE is None:
    MODE = 'live' if os.path.exists(DELVE_PSAV) else 'cached'
assert MODE in ['live', 'cached'], MODE
print(f'release_io: {MODE} mode')


def _data_path(name, write=False):
    if write:
        os.makedirs(DATA_DIR, exist_ok=True)
    return os.path.join(DATA_DIR, name)


def _read_parquet_dict(path):
    T = atpy.Table.read(path, format='parquet')
    return {c: np.asarray(T[c]) for c in T.colnames}


def fill_s5(D):
    """Attach the S5 columns to the DELVE x Gaia dictionary by a
    1 arcsec cross-match to the internal S5 catalogue (live mode only).
    vel50 is the heliocentric velocity, vgsr the same corrected for the
    Solar motion."""
    from astrolibpy import match_lists
    from astrolibpy import correct_pm
    XT = atpy.Table().read(S5_CAT)
    good_sel = XT['good_star'] & ((XT['best_sn_1700d'] > 3) |
                                  (XT['best_sn_580v'] > 3))
    XT = XT[good_sel]
    XXD, XXind = match_lists.match_lists(D['ra'], D['dec'], XT['ra'],
                                         XT['dec'], 1. / 3600)
    vgsr = correct_pm.correct_vel(XT['ra'], XT['dec'], XT['vel50'])
    x1 = np.isfinite(XXD)
    x2 = XXind[x1]
    del XXind, XXD
    XT['vgsr'] = vgsr
    for col in [
            'good_star_pb', 'best_sn_1700d', 'best_sn_580v', 'vel50', 'vgsr',
            'vel_std', 'feh50', 'feh_std', 'logg50'
    ]:
        D[col] = D['ra'] + np.nan
        D[col][x1] = XT[col][x2]
    del x1, x2


def get_delve():
    """
    The DELVE DR3 x Gaia DR3 sample with the S5 spectroscopy attached.

    live:   restore the full 42 GB WSDB query cache (the |phi2|<40 deg
            band around the stream track, see the SQL in delve_sel.py),
            attach S5 (DR3.7) and keep every star in the phi1/phi2
            box plotted in the paper (KINK_BOX_*), selected or not, so
            that the CMD and the selection itself can be reproduced
            from the public cache. Written as parquet (~1 GB).
    cached: read that parquet.
    """
    cache = _data_path('delve_kink_region.parquet')
    if MODE == 'cached':
        return _read_parquet_dict(cache)

    from astrolibpy.idlsave import idlsave
    import oc_selection
    D = idlsave.restore(DELVE_PSAV, asdict=True)
    for col in ['phot_g_mean_flux_over_error', 'phot_g_n_obs', 'z', 's_z']:
        del D[col]
    gc.collect()
    fill_s5(D)
    orfi1, orfi2 = oc_selection.get_phi1_phi2(D['ra'], D['dec'])
    keep = (oc_selection.betw(orfi1, *KINK_BOX_PHI1)
            & oc_selection.betw(orfi2, *KINK_BOX_PHI2))
    D = {k: np.asarray(v)[keep] for k, v in D.items()}
    del keep
    gc.collect()
    print(f'release_io: DELVE cache {len(D["ra"])} rows -> {cache}')
    atpy.Table(D).write(_data_path('delve_kink_region.parquet', write=True),
                        format='parquet',
                        overwrite=True)
    return D


def get_rrl_parent():
    """
    The RR Lyrae parent catalogue (Gaia DR3 + literature RRL cross-
    matched to gaia_dr3.gaia_source; built by prepare_rr_dr3.py from
    WSDB) with the SFD E(B-V) attached, so that cached mode needs
    neither WSDB nor dustmaps. Returns an astropy Table.
    """
    cache = _data_path('rrl_parent_gaia_dr3.parquet')
    if MODE == 'cached':
        return atpy.Table.read(cache, format='parquet')

    tab = atpy.Table().read(RRL_PARENT_FITS, format='fits')
    if 'ebv' not in tab.colnames:
        import dustmaps.sfd
        tab['ebv'] = dustmaps.sfd.SFDQuery().query_equ(np.asarray(tab['ra']),
                                                       np.asarray(tab['dec']))
    tab.write(_data_path('rrl_parent_gaia_dr3.parquet', write=True),
              format='parquet',
              overwrite=True)
    return tab


def get_field_centres():
    """
    Unique S5 field centres. live: extracted from the headers of the
    internal S5 data files (get_fields.doit()) and cached as FITS;
    cached: read from the cache. Returns (radecs [N,2], epochs, names)
    exactly as get_fields.doit() does.
    """
    cache = _data_path('s5_field_centres.fits')
    if MODE == 'cached':
        T = atpy.Table.read(cache)
        return (np.array([T['ra'], T['dec']]).T, np.asarray(T['epoch']),
                np.asarray(T['name']))

    import get_fields
    radecs, epochs, names = get_fields.doit()
    T = atpy.Table({
        'ra': radecs[:, 0],
        'dec': radecs[:, 1],
        'epoch': epochs,
        'name': names
    })
    _set_colinfo(
        T, {
            'ra': ('deg', 'pointing centre right ascension'),
            'dec': ('deg', 'pointing centre declination'),
            'epoch': ('yr', 'epoch of the observation'),
            'name': (None, 'S5 field name')
        })
    T.write(_data_path('s5_field_centres.fits', write=True), overwrite=True)
    return radecs, epochs, names


def get_oc_model():
    """
    The K23 best-fit OC stream model (identical to the Koposov+2023
    Zenodo release). In live mode the file is copied from external/
    into data/; both modes then read that copy, so the figures
    and the release use one and the same file.
    """
    cache = _data_path('best_fit_oc_model.fits')
    if MODE == 'live':
        if (not os.path.exists(cache)
                or os.path.getmtime(cache) < os.path.getmtime(OC_MODEL_SRC)):
            os.makedirs(DATA_DIR, exist_ok=True)
            shutil.copyfile(OC_MODEL_SRC, cache)
    return atpy.Table.read(cache)


def save_catalog(name, tab, description, colinfo=COLINFO):
    """Write a released catalogue (FITS) into data/ with
    provenance metadata. This runs in cached mode too: regenerating the
    catalogues from the public caches is part of the reproducibility
    story."""
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, name + '.fits')
    tab = atpy.Table(tab)
    _set_colinfo(tab, colinfo)
    tab.meta['PAPER'] = 'Erkal, Koposov et al. - OC stream kink'
    tab.meta['CREATED'] = datetime.datetime.now().isoformat(timespec='seconds')
    tab.meta['DESCR'] = description
    tab.write(path, overwrite=True)
    print(f'release_io: wrote catalogue {path} ({len(tab)} rows)')
