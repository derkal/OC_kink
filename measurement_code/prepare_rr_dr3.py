import sqlutilpy as sqlutil
# import numpy as np

from astrolibpy.idlplotInd import plot
import astropy.table as atpy


def betw(x, x1, x2):
    return (x >= x1) & (x < x2)


WSDB = open('WSDB').read()
conn = sqlutil.getConnection(host=WSDB, db='wsdb', driver='psycopg')
T = atpy.Table().read('external/huang_rrl.csv')
sqlutil.upload('huang_ztf_rrl', T, temp=True, noCommit=True, conn=conn)
D = sqlutil.get(
    '''  with x as (select  '1GAIA' as origin, pf, g3.source_id,g3.ra,g3.dec,
g3.pmra,g3.pmdec, g3.pmra_error,g3.pmdec_error,
g3.phot_g_mean_mag,g3.ebv,g3.phot_bp_mean_mag,g3.phot_rp_mean_mag from
gaia_dr3_aux.gaia_all_rrlyrae as x, gaia_dr3.gaia_source as  g3 where
 x.source_id = g3.source_id ),
y as (select  '2SESAR',null::real as pf,
source_id, g.ra,
g.dec,pmra,pmdec,
g.pmra_error,g.pmdec_error,
phot_g_mean_mag,ebv,phot_bp_mean_mag,phot_rp_mean_mag
from (select * from sesar order by q3c_ang2ipix(raj2000,dej2000)) as s,
gaia_dr3.gaia_source as g where q3c_join(s.raj2000,
s.dej2000,g.ra,g.dec,1./3600)),
y1 as (select  '4STRINGER',null::real as pf,
source_id, g.ra,
g.dec,pmra,pmdec,
g.pmra_error,g.pmdec_error,
phot_g_mean_mag,ebv,phot_bp_mean_mag,phot_rp_mean_mag
from stringer_dr41 as s,  gaia_dr3.gaia_source as g where q3c_join(s.ra,
s.dec,g.ra,g.dec,1./3600)),
y2 as ( select '3ZTF',best_period as pf ,
g.source_id,g.ra,g.dec,g.pmra,g.pmdec,
g.pmra_error,g.pmdec_error,
g.phot_g_mean_mag, g.ebv,
phot_bp_mean_mag,phot_rp_mean_mag              from huang_ztf_rrl as z,
 gaia_dr3.gaia_source as g where q3c_join(z.ra,
z.dec,g.ra,g.dec,1./3600))
,
z as ( select * from x union all
select * from y union all select * from y1 union all select * from y2),
z1 as (select *, row_number() over (partition by source_id order by origin) as xid   from z )
select * from z1 where xid=1;
; ''',
    conn=conn,
    asDict=True)
origin, per, sid, ra, dec, pmra, pmdec, G, ebv, bp, rp = (
    D['origin'], D['pf'], D['source_id'], D['ra'], D['dec'], D['pmra'],
    D['pmdec'], D['phot_g_mean_mag'], D['ebv'], D['phot_bp_mean_mag'],
    D['phot_rp_mean_mag'])

atpy.Table(D).write('cache/rrcache3_dr3.fits', overwrite=True)
