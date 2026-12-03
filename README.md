# PySM 3 model catalog

Downloads every foreground preset model shipped with [PySM 3](https://github.com/galsci/pysm)
and builds a PDF reference showing all of their maps: templates, spectral-parameter
maps, model-specific maps, and emission at a few frequencies.

Built against `pysm3 3.4.6` (46 presets). The output is about 99 pages, landscape A4.

## What's in the PDF

- Cover page and a clickable table of contents, plus PDF bookmarks grouped by family
  (dust, synchrotron, free-free, AME, CMB, CO, CIB, radio galaxies, tSZ, kSZ, dipole).
- For each preset, a page of maps in Mollweide projection (Galactic coordinates):
  - **template** maps: `I_ref`, `Q_ref`, `U_ref`, CMB/SZ maps, dust layers
  - **spectral** maps: dust beta and temperature, synchrotron index, spectral curvature,
    spinning-dust peak frequency, starlight intensity `uval`
  - **model-specific** maps and curves: galactic-plane fix maps, CO templates,
    polarization angle and depolarization maps, spinning-dust SED, CMB and small-scale power spectra
  - mean and standard deviation under every map
  - the model parameters and the raw preset config
  - for Hensley and Draine models (d5, d7, d8), a grain-composition chart showing the iron fraction
- A second page per preset with emission I, Q, U at 30, 100 and 353 GHz
  (115, 230 and 345 GHz for CO).

Colour scales are robust (percentile-clipped). Heavy-tailed positive maps use an asinh
scale and Q/U use a symmetric diverging scale.

## Usage

```bash
python -m venv .venv
.venv/bin/pip install pysm3 healpy matplotlib astropy reportlab pypdf

# Stage 1: download templates and extract maps into cache/
.venv/bin/python fetch_models.py

# Stage 2: render the PDF to out/pysm3_catalog.pdf
.venv/bin/python make_pdf.py
```

### `fetch_models.py` options

```
python fetch_models.py d0 s5 c1        # only some presets
python fetch_models.py --force         # redo presets that are already cached
python fetch_models.py --nside 128     # working resolution (default 128)
python fetch_models.py --max-gb 13     # per-worker memory cap (default 6)
python fetch_models.py --timeout 7200  # per-preset timeout in seconds
```

Each preset runs in its own subprocess with a memory cap, so one failure cannot take
down the others. Failures are written to `cache/<preset>.err`, and the PDF lists any
presets that are missing.

### `make_pdf.py` options

```
python make_pdf.py -o path/to/output.pdf
```

## Resources and gotchas

- **Disk:** PySM fetches templates from NERSC into the astropy cache
  (`~/.cache/astropy`). The full set is roughly 40 GB.
- **Time:** the first full download takes a while, mainly the WebSky, Agora, Halfdome
  and FLAMINGO SZ templates and the CIB and radio-galaxy maps.
- **Memory:** nside 4096 and 8192 templates cannot be read the way PySM normally does
  (several GB as float64). `fetch_models.py` patches in a memory-light reader that
  block-averages down to the working nside. The 13 GB cap is only needed for the largest
  SZ models, so a machine with 16 GB of RAM is borderline.
- **Temp directory:** astropy downloads through the system temp directory. If `/tmp` is a
  small tmpfs, set `TMPDIR` to a directory on disk:
  `export TMPDIR=$PWD/tmp`.
- **Resolution:** all maps are shown at nside 128, so fine structure is not visible.
- **Randomness:** d5, d7 and c1 set a seed in the preset config. I have not checked whether
  the d11 and s6 realizations are seeded, so those maps may differ between runs.

## Layout

```
fetch_models.py   stage 1: download models, dump maps to cache/
make_pdf.py       stage 2: build the PDF from cache/
cache/            <preset>.npz (maps) and <preset>.json (metadata)
out/              pysm3_catalog.pdf
```
