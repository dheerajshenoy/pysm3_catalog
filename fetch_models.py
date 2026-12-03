#!/usr/bin/env python
"""Stage 1: download every PySM 3 preset model and dump its maps to disk.

For each preset in ``pysm3.sky.PRESET_MODELS`` this script instantiates the
model (which makes PySM download the required templates from NERSC into the
astropy cache), then extracts

  * every HEALPix map held by the model (templates, spectral-index maps,
    temperature maps, peak-frequency maps, ...), and
  * the emission (I, Q, U) at a few representative frequencies.

Results are written to ``cache/<preset>.npz`` + ``cache/<preset>.json``.
Each preset runs in its own subprocess so one failure / OOM cannot kill the rest.

Usage:
    python fetch_models.py                 # everything
    python fetch_models.py d0 s5 c1        # only some presets
    python fetch_models.py --nside 128 --max-gb 1.0
"""
import argparse, json, subprocess, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"

FREQS_GHZ = [30.0, 100.0, 353.0]
CO_FREQS_GHZ = [115.0, 230.0, 345.0]


def preset_names():
    import pysm3
    return list(pysm3.sky.PRESET_MODELS.keys())


CURVE_NAMES = {"emissivity", "cmb_spectra", "small_scale_cl", "small_scale_cl_pl_index",
               "small_scale_cl_mbb_index", "small_scale_cl_mbb_temperature"}


def _as_array(v):
    import numpy as np
    from astropy import units as u
    if isinstance(v, u.Quantity):
        return np.asarray(v.value), str(v.unit)
    if isinstance(v, np.ndarray):
        return v, ""
    return None


def _labels(name, shape):
    """Human labels for the stack of maps stored under attribute ``name``."""
    if len(shape) == 3:  # (layers, IQU, npix)
        return [f"layer {l} {st}" for l in range(shape[0]) for st in "IQU"]
    n = shape[0]
    if n == 3 and name in ("map", "m"):
        return ["I", "Q", "U"]
    if n == 1:
        return [name]
    if name in ("mbb_index", "mbb_temperature", "pl_index"):
        return [f"{name} layer {i}" for i in range(n)]
    if name == "galplane_fix_map":
        return [f"{name} [{i}]" for i in range(n)]
    return [f"{name} [{i}]" for i in range(n)]


def _is_map(v, npix):
    import numpy as np
    r = _as_array(v)
    if r is None:
        return None
    arr, unit = r
    if arr.dtype.kind not in "fc" or arr.ndim not in (1, 2, 3) or arr.shape[-1] != npix:
        return None
    if arr.ndim == 2 and arr.shape[0] > 12:
        return None
    if arr.ndim == 3:
        arr = arr.reshape(-1, npix)
        return arr.astype("float32"), unit, tuple(v.shape)
    return np.atleast_2d(arr).astype("float32"), unit, tuple(np.atleast_2d(arr).shape)


def extract(model, label, npix, out, meta):
    """Collect maps, 1-D curves and emission from one pysm3 Model."""
    import numpy as np
    from astropy import units as u
    maps, curves = {}, {}

    def add_map(name, arr, unit, labels):
        out[f"{label}|map|{name}"] = arr
        maps[name] = {"unit": unit, "ncomp": int(arr.shape[0]), "labels": labels}

    for name, val in vars(model).items():
        if name.startswith("_"):
            continue
        if isinstance(val, dict):  # e.g. CO template maps per line, galplane fix maps
            for k, vv in val.items():
                r = _is_map(vv, npix)
                if r is not None:
                    arr, unit, shp = r
                    add_map(f"{name}[{k}]", arr, unit, [f"{name}[{k}]"] if arr.shape[0] == 1 else _labels(f"{name}[{k}]", shp))
            continue
        if name in CURVE_NAMES:
            r = _as_array(val)
            if r is not None:
                out[f"{label}|curve|{name}"] = np.atleast_2d(r[0]).astype("float64")
                curves[name] = r[1]
            continue
        r = _is_map(val, npix)
        if r is None:
            continue
        arr, unit, shp = r
        add_map(name, arr, unit, _labels(name, shp))
    # scalar parameters worth printing
    params = {}
    for name, val in vars(model).items():
        if name.startswith("_") or name in maps:
            continue
        if isinstance(val, u.Quantity) and val.size == 1:
            params[name] = f"{val.value:.4g} {val.unit}"
        elif isinstance(val, (int, float, str, bool)) and name not in ("nside",):
            params[name] = str(val)
    freqs = CO_FREQS_GHZ if type(model).__name__ == "COLines" else FREQS_GHZ
    emis = {}
    for f in freqs:
        try:
            try:
                e = model.get_emission(f * u.GHz)
            except AssertionError as ae:
                if "lmax" not in str(ae):
                    raise
                pb = model.pre_applied_beam  # declare the output beam equal to the pre-applied one
                fw = pb.get(model.nside, pb[str(model.templates_nside)]) * model.pre_applied_beam_units
                e = model.get_emission(f * u.GHz, lmax=3 * model.nside - 1, fwhm=fw)
            import pysm3.units as pu
            e = e.to(pu.uK_RJ, pu.cmb_equivalencies(f * u.GHz)).value
            e = np.atleast_2d(e).astype("float32")
            out[f"{label}|emis|{f:g}"] = e
            emis[f"{f:g}"] = "uK_RJ"
        except Exception as ex:  # keep going
            emis[f"{f:g}"] = f"ERROR {type(ex).__name__}: {ex}"
    meta["components"][label] = {"class": type(model).__name__, "maps": maps, "curves": curves,
                                 "params": params, "emission": emis}



def install_light_read_map():
    """Memory-light replacement for pysm3's read_map for very high-res maps.

    PySM reads an nside-8192 template as float64 (6 GB) and then ud_grades it.
    For this catalogue we only need low-res previews, so for single-field maps
    with nside > 2048 we memory-map the FITS table and block-average in NESTED
    order chunk by chunk.
    """
    import numpy as np, healpy as hp
    from astropy import units as u
    from astropy.io import fits
    import pysm3.models.template as T
    orig = T.read_map

    def light(path, nside, unit=None, field=0, map_dist=None):
        if not (isinstance(path, str) and isinstance(field, int) and Path(path).exists()):
            return orig(path, nside, unit=unit, field=field, map_dist=map_dist)
        with fits.open(path, memmap=True) as h:
            hdr = h[1].header
            col = h[1].data.field(field)
            npix_in = col.size
            nside_in = hp.npix2nside(npix_in)
            if nside_in <= 2048 or nside_in <= nside:
                return orig(path, nside, unit=unit, field=field, map_dist=map_dist)
            ordering = hdr.get("ORDERING", "RING").upper()
            flat = col.reshape(-1)
            npix_out = hp.nside2npix(nside)
            k = (nside_in // nside) ** 2
            out = np.zeros(npix_out, dtype=np.float64)
            step = max(1, 2 ** 24 // k)
            for p0 in range(0, npix_out, step):
                p1 = min(npix_out, p0 + step)
                nest_idx = np.arange(p0 * k, p1 * k, dtype=np.int64)
                src = hp.nest2ring(nside_in, nest_idx) if ordering == "RING" else nest_idx
                out[p0:p1] = flat[src].astype(np.float64).reshape(-1, k).mean(axis=1)
            out = hp.reorder(out, n2r=True)
            tunit = hdr.get("TUNIT1", None)
            if unit is None:
                unit = u.Unit(tunit) if tunit else u.dimensionless_unscaled
            return u.Quantity(out, unit, copy=False)

    T.read_map = light

def worker(preset, nside):
    import numpy as np, pysm3
    install_light_read_map()
    cfg = pysm3.sky.PRESET_MODELS[preset]
    meta = {"preset": preset, "config": cfg, "nside": nside, "components": {}}
    out = {}
    t0 = time.time()
    comp = pysm3.sky.get_pysm_emission(preset, nside=nside)
    comps = comp if isinstance(comp, (list, tuple)) else [comp]
    flat = []
    for c in comps:  # nested presets (d4, a1, a2) come back as a Sky of components
        flat += list(c.components) if isinstance(c, pysm3.Sky) else [c]
    comps = flat
    npix = 12 * nside ** 2
    for i, c in enumerate(comps):
        label = type(c).__name__ if len(comps) == 1 else f"comp{i + 1}"
        if len(comps) == 1:
            label = "main"
        extract(c, label, npix, out, meta)
    meta["seconds"] = round(time.time() - t0, 1)
    np.savez_compressed(CACHE / f"{preset}.npz", **out)
    (CACHE / f"{preset}.json").write_text(json.dumps(meta, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("presets", nargs="*")
    ap.add_argument("--nside", type=int, default=128, help="working resolution (default 128)")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--max-gb", type=float, default=6.0, help="per-worker memory cap in GB (default 6)")
    ap.add_argument("--force", action="store_true", help="redo presets already cached")
    ap.add_argument("--timeout", type=int, default=7200, help="per-preset timeout, s")
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    if a.worker:
        import resource
        lim = int(a.max_gb * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))  # fail with MemoryError, not OOM-kill
        try:
            worker(a.worker, a.nside)
        except Exception:
            tb = traceback.format_exc()
            (CACHE / f"{a.worker}.err").write_text(tb)
            print(tb, file=sys.stderr)
            sys.exit(1)
        return
    names = a.presets or preset_names()
    for n in names:
        if (CACHE / f"{n}.json").exists() and not a.force:
            print(f"[skip] {n} (cached)"); continue
        print(f"[....] {n}", flush=True)
        (CACHE / f"{n}.err").unlink(missing_ok=True)
        try:
            r = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--worker", n,
                                "--nside", str(a.nside), "--max-gb", str(a.max_gb)], timeout=a.timeout)
            print(f"[{'ok' if r.returncode == 0 else 'FAIL'}] {n}", flush=True)
        except subprocess.TimeoutExpired:
            (CACHE / f"{n}.err").write_text("timeout"); print(f"[TIME] {n}")


if __name__ == "__main__":
    main()
