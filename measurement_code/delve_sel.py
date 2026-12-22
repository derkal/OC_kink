import sys

import sqlutilpy as sqlutil
from astrolibpy.idlsave import idlsave
from stream_globals import rapol, decpol, ra_ref
from astrolibpy import sphere_rotate
import numpy as np
import astropy.table as atpy
from astrolibpy import correct_pm
import gc
from hook_splines import RV_I
import oc_selection
from oc_selection import betw, RGB_X, RGB_Y, BHB_X, BHB_Y
import release_io

WSDB = list(open('WSDB', 'r'))[0]
cache = False
fname = 'cache/delve_dr3.psav'
'''
create table gaia_x_delve_dr3 as  with x as materialized
(select * from gaia_dr3.gaia_source where  (b>5 or b<-5)) select x.*,xx.*
from x left join lateral ( select wavg_mag_psf_g,
wavg_mag_psf_r,wavg_mag_psf_i,wavg_mag_psf_z,spread_model_g,
spread_model_r,spread_model_i,spread_model_z from
delve_dr3.main as d where q3c_join(x.ra,x.dec,d.ra,d.dec,
0.5/3600) order by q3c_dist(x.ra,x.dec,d.ra,d.dec) asc limit 1)  as xx   on true;
'''
if cache:
    D = idlsave.restore(fname, asdict=True)
else:
    D = sqlutil.get(
        '''select source_id,phot_g_mean_flux_over_error,phot_g_n_obs,
ra,dec,ebv,
phot_bp_mean_mag,phot_rp_mean_mag,phot_g_mean_mag,pmra,pmdec,parallax,
parallax_error,  wavg_mag_psf_g as g ,wavg_mag_psf_r as r,
wavg_mag_psf_i as i ,wavg_mag_psf_z as z,spread_model_g
as s_g,spread_model_r as s_r,spread_model_i as s_i,spread_model_z as s_z,
sqrt(pmra_error*pmdec_error) as pm_error
from gaia_x_delve_dr3 where
parallax<0.117 + 2*parallax_error and q3c_dist(ra,dec,72,-14)
between 90-40 and 90+40  ''',
        asDict=True,
        host=WSDB)
    idlsave.save(fname, ','.join(D.keys()), *[D[_] for _ in D.keys()])
