# OC stream kink -- observational figures and data release code

The code that produces the observational figures and the released
catalogues of the paper on the kink in the Orphan-Chenab (OC) stream
caused by its encounter with the LMC (Erkal, Koposov et al.).

## Reproducing the figures

1. Install the dependencies (Python >= 3.12 recommended):

   ```
   pip install -r requirements.txt
   ```

   A LaTeX installation with Helvetica and the `sfmath` package is
   also needed, because the figures are rendered with matplotlib's
   `usetex` (see `plot_preamb.py`).

2. Download the data release from Zenodo; this unpacks it into
   `data/` next to this directory (`../data`):

   ```
   python fetch_data.py
   ```

3. Make the figures, from this directory:

   ```
   MPLBACKEND=Agg python rrl_map.py     # RR Lyrae selection + catalogue
   MPLBACKEND=Agg python paper_figs.py  # the three figures + catalogues
   ```

   The figures appear in `plots/`: `oc_obs_rrl.pdf` (Fig. 1 of the
   paper), `oc_obs_delve.pdf` (Fig. 2), `oc_obs_s5.pdf` (Fig. 3). The
   catalogues in `../data` are rewritten from the caches there.

## What is what

- `paper_figs.py` -- the three observational figures and the DELVE RGB
  and S5 member catalogues.
- `rrl_map.py` -- RR Lyrae selection, catalogue and diagnostic figures.
- `oc_selection.py` -- all selection cuts used in the paper.
- `hook_splines.py` -- the stream track / proper motion / distance /
  radial velocity splines (the Koposov et al. 2023 knots in
  `../data/koposov23_fitses/` with the updates of this paper);
  `python hook_splines.py` exports the knot table.
- `release_io.py` -- data access. Here it only reads `../data`
  ("cached" mode); its "live" mode is how the release was produced from
  the internal survey data.
- `delve_sel.py`, `prepare_rr_dr3.py`, `get_fields.py` -- provenance:
  the database queries and raw-file processing that built the files in
  `../data`. They are NOT runnable outside the host institute; the
  SQL documents exactly how the parent samples were made.
- `plot_preamb.py`, `xplotter.py`, `stream_globals.py` -- plotting
  configuration, a plotting helper, and the stream coordinate pole.

The data files are described in `../data/README.md`.
