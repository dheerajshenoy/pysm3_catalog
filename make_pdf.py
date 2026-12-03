#!/usr/bin/env python
"""Stage 2: build a reference PDF from the maps dumped by fetch_models.py.

Layout: cover, table of contents, then one section per component family
(dust, synchrotron, ...) with an overview table and, for every preset, a
page of template / spectral-parameter maps followed by a page of emission
maps (I, Q, U) at a few frequencies.

Usage:  python make_pdf.py [-o out/pysm3_catalog.pdf]
"""
import argparse, json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.backends.backend_pdf import PdfPages
import healpy as hp

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"

FAMILIES = [
    ("d", "Thermal dust"), ("s", "Synchrotron"), ("f", "Free-free"),
    ("a", "Anomalous microwave emission (AME)"), ("c", "CMB"), ("co", "CO lines"),
    ("cib", "Cosmic infrared background"), ("rg", "Radio galaxies"),
    ("tsz", "Thermal SZ"), ("ksz", "Kinetic SZ"), ("dip", "CMB dipole"),
]
DESC = {
    "d0": "Modified black body, uniform beta=1.54 and T=20 K (Planck 2015 template).",
    "d1": "Modified black body, spatially varying beta and T (Planck 2015 Commander).",
    "d2": "As d1 with extra small-scale beta variations (mean 1.59, sigma 0.2).",
    "d3": "As d1 with extra small-scale beta variations (mean 1.59, sigma 0.3).",
    "d4": "Two-component dust model (Meisner & Finkbeiner 2015).",
    "d5": "Hensley & Draine 2017 physical dust model, silicate+carbon only.",
    "d6": "Modified black body with frequency decorrelation (correlation length 5).",
    "d7": "Hensley & Draine 2017 with iron inclusions (f_fe=0.44).",
    "d8": "Hensley & Draine 2017 with iron inclusions and fixed starlight U=0.2.",
    "d9": "GNILC dust template (Planck 2018) with uniform beta and T.",
    "d10": "GNILC dust with spatially varying beta and T, small scales added.",
    "d11": "GNILC dust realization with small-scale non-Gaussian structure.",
    "d12": "Line-of-sight dust layers (Martinez-Solaeche / Kyle-Dust 6 layers).",
    "s0": "Power law, uniform beta=-3 (Haslam + WMAP polarization).",
    "s1": "Power law, spatially varying beta.",
    "s2": "Power law, latitude-varying beta.",
    "s3": "Curved power law, curvature -0.052.",
    "s4": "Planck/WMAP-based template, uniform beta=-3.1.",
    "s5": "As s4 with spatially varying beta.",
    "s6": "Synchrotron realization with small-scale non-Gaussian structure.",
    "s7": "As s5 with spatially varying spectral curvature.",
    "f1": "Free-free: power law, beta=-2.14 (Commander template).",
    "a1": "Spinning dust, two components (Commander), unpolarized.",
    "a2": "Spinning dust, two components, 2% polarization fraction.",
    "c1": "Lensed CMB Gaussian realization from CAMB spectra.",
    "c2": "Precomputed lensed CMB map.",
    "c3": "WebSky unlensed CMB.", "c4": "WebSky lensed CMB.",
    "co1": "CO J=1-0, 2-1, 3-2 lines, unpolarized.",
    "co2": "CO lines with 0.1% polarization.",
    "co3": "As co2 plus high-latitude clouds.",
    "cib1": "WebSky cosmic infrared background.",
    "tsz1": "Thermal SZ (y-map) from WebSky 0.4.", "ksz1": "Kinetic SZ from WebSky 0.4.",
    "tsz2": "Thermal SZ from Agora (BAHAMAS80), unlensed.", "ksz2": "Kinetic SZ from Agora (BAHAMAS80), unlensed.",
    "tsz3": "Thermal SZ from Agora (BAHAMAS80), lensed.", "ksz3": "Kinetic SZ from Agora (BAHAMAS80), lensed.",
    "tsz4": "Thermal SZ from Halfdome (B16 halo model).",
    "ksz5": "Kinetic SZ from FLAMINGO (L1_m9), lensed.", "ksz6": "Kinetic SZ from FLAMINGO (fgas-8sigma), lensed.",
    "dip1": "CMB dipole (NPIPE amplitude/direction, T_cmb=2.72548 K).",
    "dip2": "CMB dipole with quadrupole correction.",
    "rg1": "WebSky radio galaxies.", "rg2": "Radio point-source catalog.",
    "rg3": "Radio-galaxy background maps (interpolated).",
}


def family_of(name):
    for key, label in sorted(FAMILIES, key=lambda x: -len(x[0])):
        if re.fullmatch(key + r"\d+", name):
            return key
    return "other"


def natural(name):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def valid(arr):
    return arr[np.isfinite(arr) & (arr != hp.UNSEEN)]


def style_for(label, arr):
    """Pick colormap/normalisation from the map label; returns (cmap, norm, note)."""
    a = valid(arr)
    if a.size == 0:
        return "viridis", mcolors.Normalize(0, 1), ""
    if "angle" in label:
        return "twilight", mcolors.Normalize(np.percentile(a, 1), np.percentile(a, 99)), ""
    if re.search(r"(^|[ _])[QU]($|[ _])", label):
        v = np.percentile(np.abs(a), 99) or 1.0
        return "RdBu_r", mcolors.Normalize(-v, v), ""
    lo, hi = np.percentile(a, [1, 99.5])
    if hi <= lo:
        lo, hi = float(a.min()), float(a.max()) + 1e-12
    if lo >= 0 and hi / max(np.median(a), 1e-30) > 20:   # heavy-tailed positive (dust, synch, ...)
        return "inferno", mcolors.AsinhNorm(linear_width=max(np.median(a), 1e-12), vmin=lo, vmax=hi), "asinh scale"
    return "viridis", mcolors.Normalize(lo, hi), ""


_PROJ = {}


def project(arr, xsize=900):
    nside = hp.npix2nside(arr.size)
    if "p" not in _PROJ:
        _PROJ["p"] = hp.projector.MollweideProj(xsize=xsize)
    P = _PROJ["p"]
    return P.projmap(arr.astype(float), lambda x, y, z: hp.vec2pix(nside, x, y, z))


def fmt(x):
    return f"{x:.3g}"


def draw(fig, rect, arr, title, unit, label, tag=""):
    cmap, norm, note = style_for(label, arr)
    a = valid(arr)
    stats = f"mean = {fmt(a.mean())}   \u03c3 = {fmt(a.std())}" if a.size else "no valid pixels"
    ax = fig.add_axes(rect)
    ax.axis("off")
    img = project(np.where(np.isfinite(arr), arr, hp.UNSEEN))
    img = np.ma.masked_where((img == hp.UNSEEN) | ~np.isfinite(img), img)
    cm = plt.get_cmap(cmap).copy(); cm.set_bad("#ececec")
    im = ax.imshow(img, cmap=cm, norm=norm, aspect="equal", interpolation="nearest", origin="lower")
    ax.set_title(title, fontsize=9 if len(title) < 26 else 7.5, pad=12 if tag else 3, loc="left", fontweight="bold")
    if tag:
        ax.text(1.0, 1.01, tag, transform=ax.transAxes, fontsize=6.5, ha="right", va="bottom", color="#888")
    l, b, w, h = rect
    cax = fig.add_axes([l + 0.12 * w, b - 0.025, 0.76 * w, 0.011])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.set_label((unit or "dimensionless") + (f"  ({note})" if note else ""), fontsize=7, labelpad=1)
    fig.text(l + w / 2, b - 0.072, stats, fontsize=7.5, ha="center", va="top", color="#222",
             bbox=dict(boxstyle="round,pad=0.25", fc="#f3f3f3", ec="#cfcfcf", lw=0.5))
    return ax


def draw_curve(fig, rect, name, data, unit):
    """1-D model-specific curves (spinning-dust emissivity, CMB spectra, small-scale Cl)."""
    l, b, w, h = rect
    ax = fig.add_axes([l + 0.12 * w, b - 0.02, 0.84 * w, h + 0.03])
    if name == "emissivity":
        ax.loglog(data[0], data[1], color="#c0392b")
        ax.set_xlabel("frequency  [GHz]", fontsize=7); ax.set_ylabel("emissivity (arb.)", fontsize=7)
        title = "spinning-dust SED template"
    elif name == "cmb_spectra":
        ell = data[0]
        for row, lab in zip(range(1, 4), ("TT", "EE", "BB")):
            ax.loglog(ell, data[row], label=lab, lw=1)
        ax.legend(fontsize=6, frameon=False)
        ax.set_xlabel("multipole $\\ell$", fontsize=7); ax.set_ylabel("$\\ell(\\ell+1)C_\\ell/2\\pi$  [$\\mu K^2$]", fontsize=7)
        title = "input CMB power spectra (CAMB)"
    else:
        rows = np.atleast_2d(data)
        ell = np.arange(rows.shape[1])
        for i, row in enumerate(rows):
            ax.loglog(ell[1:], np.abs(row[1:]) + 1e-300, lw=0.8, label=f"[{i}]")
        if rows.shape[0] > 1:
            ax.legend(fontsize=6, frameon=False, ncol=2)
        ax.set_xlabel("multipole $\\ell$", fontsize=7); ax.set_ylabel(f"$|C_\\ell|$  [{unit or 'arb.'}]", fontsize=7)
        title = name.replace("_", " ")
    ax.tick_params(labelsize=6.5)
    ax.grid(alpha=0.25, lw=0.4)
    ax.set_title(title, fontsize=9, loc="left", fontweight="bold", pad=12)
    ax.text(1.0, 1.01, "model-specific", transform=ax.transAxes, fontsize=6.5, ha="right", va="bottom", color="#888")


def page_frame(fig, title, subtitle, page_label):
    fig.text(0.04, 0.962, title, fontsize=17, fontweight="bold", va="bottom")
    fig.text(0.04, 0.945, subtitle, fontsize=8.5, color="#444", va="top", wrap=True)
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.912, 0.912], color="#999", lw=0.6))
    fig.text(0.96, 0.02, page_label, fontsize=7, ha="right", color="#777")
    fig.text(0.04, 0.02, "PySM 3 model reference", fontsize=7, color="#777")


TEMPLATE_BASES = {"I_ref", "Q_ref", "U_ref", "map", "m", "layers"}
SPECTRAL_BASES = {"mbb_index", "mbb_temperature", "pl_index", "spectral_curvature", "freq_peak", "uval"}
GROUP_ORDER = {"template": 0, "spectral": 1, "model-specific": 2}
GROUP_NOTE = {"template": "template", "spectral": "spectral", "model-specific": "model-specific"}
SPECTRAL_NICE = {"mbb_index": "mbb_index  (dust emissivity index \u03b2)",
                 "mbb_temperature": "mbb_temperature  (dust T_d)",
                 "pl_index": "pl_index  (power-law index \u03b2_s)",
                 "spectral_curvature": "spectral_curvature  (\u03b2_c, curvature)",
                 "freq_peak": "freq_peak  (spinning-dust peak \u03bd)",
                 "uval": "uval  (starlight intensity U)"}


def default_labels(name, n):
    if n == 3 and name in ("map", "m"):
        return ["I", "Q", "U"]
    if n == 1:
        return [name]
    return [f"{name} [{i}]" for i in range(n)]


def group_of(attr):
    base = attr.split("[")[0]
    if base in TEMPLATE_BASES:
        return "template"
    if base in SPECTRAL_BASES:
        return "spectral"
    return "model-specific"


def collect_items(label, comp, npz):
    items = []
    for m, info in comp["maps"].items():
        arr = npz[f"{label}|map|{m}"]
        labs = info.get("labels") or default_labels(m, arr.shape[0])
        g = group_of(m)
        for i in range(arr.shape[0]):
            ttl = labs[i]
            base = m.split("[")[0]
            if base in SPECTRAL_NICE and arr.shape[0] == 1:
                ttl = SPECTRAL_NICE[base]
            if m == "m":
                ttl = "template  (SZ map)"
            items.append(dict(kind="map", title=ttl, label=labs[i], arr=arr[i],
                              unit=info["unit"], group=g, key=(GROUP_ORDER[g], len(items))))
    for c in comp.get("curves", {}):
        items.append(dict(kind="curve", title=c, name=c, data=npz[f"{label}|curve|{c}"],
                          unit=comp["curves"][c], group="model-specific", key=(3, len(items))))
    items.sort(key=lambda d: d["key"])
    return items


def curvature_note(fig, comp):
    pr = comp["params"]
    if "spectral_curvature" not in pr or "spectral_curvature" in comp["maps"]:
        return False
    fig.text(0.78, 0.66, "Spectral curvature (constant)", fontsize=8, fontweight="bold")
    fig.text(0.78, 0.625, f"\u03b2_c = {pr['spectral_curvature'].split()[0]}  at  {pr.get('freq_curve', '').strip()}",
             fontsize=9, bbox=dict(boxstyle="round,pad=0.4", fc="#fdf2e0", ec="#e0b060", lw=0.7))
    return True


def composition_box(fig, comp, cfg):
    """Hensley & Draine 2017 grain composition (iron fraction etc.) as bars."""
    pr = comp["params"]
    if "f_fe" not in pr:
        return False
    vals = [("f_fe  (iron)", float(pr["f_fe"])), ("f_car  (carbon)", float(pr.get("f_car", 0))),
            ("f_sil  (silicate)", float(pr.get("f_sil", 0)))]
    ax = fig.add_axes([0.80, 0.60, 0.17, 0.13])
    cols = ["#b5532a", "#444444", "#4a7fb0"]
    ax.barh([v[0] for v in vals][::-1], [v[1] for v in vals][::-1], color=cols[::-1])
    for i, (k, v) in enumerate(vals[::-1]):
        ax.text(v + 0.02, i, f"{v:g}", va="center", fontsize=7)
    ax.set_xlim(0, 1.25); ax.tick_params(labelsize=6.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Grain composition", fontsize=8, fontweight="bold", loc="left")
    return True


def model_pages(pdf, name, meta, npz, toc, pageno):
    first_page = pageno[0]
    for label, comp in meta["components"].items():
        sub_cfg = meta["config"].get(label) if isinstance(meta["config"].get(label), dict) else meta["config"]
        cfg_short = {k: v for k, v in sub_cfg.items() if not isinstance(v, dict)}
        suffix = "" if label == "main" else f" - {label}"
        items = collect_items(label, comp, npz)
        per_page = 9
        npages = max(1, int(np.ceil(len(items) / per_page)))
        for pi, p0 in enumerate(range(0, len(items), per_page)):
            chunk = items[p0:p0 + per_page]
            fig = plt.figure(figsize=(11.69, 8.27))
            sub = f"{DESC.get(name, '')}   class: {comp['class']}   |   nside shown: {meta['nside']}"
            ttl = f"{name}{suffix}  -  templates, spectral & model-specific maps"
            if npages > 1:
                ttl += f"  ({pi + 1}/{npages})"
            page_frame(fig, ttl, sub, f"p.{pageno[0]}")
            nc = 3
            nr = int(np.ceil(len(chunk) / nc))
            top, bot = 0.895, 0.06
            W = 0.72
            cw = W / nc
            ch = (top - bot) / max(nr, 2 if len(chunk) > 3 else 1) if nr > 1 else (top - bot) / 2
            ch = min(ch, (top - bot) / 3)
            for j, it in enumerate(chunk):
                r, c = divmod(j, nc)
                rect = [0.03 + c * cw + 0.01, top - (r + 1) * ch + 0.095, cw - 0.02, ch - 0.15]
                if it["kind"] == "map":
                    draw(fig, rect, it["arr"], it["title"], it["unit"], it["label"], GROUP_NOTE[it["group"]])
                else:
                    draw_curve(fig, rect, it["name"], it["data"], it["unit"])
            # right-hand column: key parameters
            fig.text(0.78, 0.895, "Parameters", fontsize=9, fontweight="bold", va="top")
            body = "\n".join(_wrap(f"{k}: {v}", 36) for k, v in comp["params"].items()
                             if k not in ("max_nside", "is_IQU"))
            fig.text(0.78, 0.872, body, fontsize=6.6, va="top", family="monospace", color="#222")
            if pi == 0:
                composition_box(fig, comp, cfg_short) or curvature_note(fig, comp)
            fig.text(0.78, 0.42, "Preset config", fontsize=9, fontweight="bold", va="top")
            fig.text(0.78, 0.397, "\n".join(_wrap(f"{k}: {v}", 36) for k, v in cfg_short.items()),
                     fontsize=5.8, va="top", family="monospace", color="#222")
            pdf.savefig(fig); plt.close(fig); pageno[0] += 1
        # ---- emission page
        keys = [k for k in npz.files if k.startswith(f"{label}|emis|")]
        if keys:
            fig = plt.figure(figsize=(11.69, 8.27))
            page_frame(fig, f"{name}{suffix}  -  emission maps",
                       "Rows: Stokes I, Q, U in uK_RJ. Columns: frequency. Q/U share a symmetric colour scale.",
                       f"p.{pageno[0]}")
            keys.sort(key=lambda k: float(k.split("|")[-1]))
            nc = len(keys)
            top, bot = 0.895, 0.03
            cw = 0.92 / nc; ch = (top - bot) / 3
            for c, k in enumerate(keys):
                e = npz[k]
                f = k.split("|")[-1]
                for r, st in enumerate("IQU"):
                    if r >= e.shape[0]:
                        continue
                    rect = [0.04 + c * cw + 0.005, top - (r + 1) * ch + 0.105, cw - 0.015, ch - 0.15]
                    draw(fig, rect, e[r], f"{st}  @ {f} GHz", "uK_RJ", st, "emission")
            pdf.savefig(fig); plt.close(fig); pageno[0] += 1
    if pageno[0] > first_page:
        toc.append((name, first_page))


def _wrap(s, n):
    return "\n  ".join([s[i:i + n] for i in range(0, len(s), n)]) if len(s) > n else s


def cover(pdf, names, ver):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.5, 0.62, "PySM 3 Foreground Model Reference", ha="center", fontsize=30, fontweight="bold")
    fig.text(0.5, 0.55, f"Templates, spectral parameter maps and emission for {len(names)} preset models",
             ha="center", fontsize=13, color="#444")
    fig.text(0.5, 0.48, f"pysm3 {ver}   -   maps shown in Galactic coordinates, Mollweide projection",
             ha="center", fontsize=10, color="#666")
    pdf.savefig(fig); plt.close(fig)


def toc_page(pdf, entries, pageno):
    """entries: list of (family label, [(name, page, desc)])"""
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", default=str(HERE / "out" / "pysm3_catalog.pdf"))
    a = ap.parse_args()
    import pysm3
    names = sorted([p.stem for p in CACHE.glob("*.json")], key=natural)
    fam_order = [k for k, _ in FAMILIES] + ["other"]
    names.sort(key=lambda n: (fam_order.index(family_of(n)), natural(n)))
    failed = sorted([p.stem for p in CACHE.glob("*.err")], key=natural)
    Path(a.output).parent.mkdir(exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    # ---- lay out the contents first so we know how many pages it needs
    pages_layout, cur_page, y, cur = [], [], 0.885, None
    for n in names:
        fam = family_of(n)
        need = 0.034 + 0.0165 if fam != cur else 0.0165
        if y - need < 0.07:
            pages_layout.append(cur_page); cur_page, y, cur = [], 0.885, None
        if fam != cur:
            cur = fam; y -= 0.012
            cur_page.append(("fam", dict(FAMILIES).get(fam, "Other") + ("" if True else ""), y)); y -= 0.022
        cur_page.append(("model", n, y)); y -= 0.0165
    pages_layout.append(cur_page)
    ncp = len(pages_layout)

    tmp = Path(a.output).with_suffix(".body.pdf")
    toc = []
    pageno = [2 + ncp]  # page 1 = cover, pages 2..1+ncp = contents, models follow
    with PdfPages(tmp) as body:
        for n in names:
            meta = json.loads((CACHE / f"{n}.json").read_text())
            with np.load(CACHE / f"{n}.npz") as npz:
                model_pages(body, n, meta, npz, toc, pageno)
            print("rendered", n, flush=True)
    start = {n: p for n, p in toc}
    rows = []  # (name, y, contents page index)
    front_path = Path(a.output).with_suffix(".front.pdf")
    with PdfPages(front_path) as front:
        cover(front, names, pysm3.__version__)
        for pi, items in enumerate(pages_layout):
            fig = plt.figure(figsize=(11.69, 8.27))
            page_frame(fig, "Contents" + (" (cont.)" if pi else ""),
                       "Preset name, short description and first page. Entries are clickable; bookmarks are in the sidebar.",
                       f"p.{2 + pi}")
            for kind, val, yy in items:
                if kind == "fam":
                    fig.text(0.04, yy, val, fontsize=9.5, fontweight="bold", color="#1f4e79")
                else:
                    rows.append((val, yy, 1 + pi))
                    fig.text(0.05, yy, val, fontsize=8, family="monospace", fontweight="bold")
                    fig.text(0.10, yy, DESC.get(val, ""), fontsize=7.6)
                    fig.text(0.95, yy, str(start.get(val, "")), fontsize=8, ha="right")
            if pi == ncp - 1 and failed:
                fig.text(0.04, 0.045, "Not available (download/memory failure): " + ", ".join(failed), fontsize=7, color="#a00")
            front.savefig(fig); plt.close(fig)
    from pypdf import PdfWriter
    from pypdf.annotations import Link
    w = PdfWriter()
    for f in (front_path, tmp):
        w.append(str(f))
    W, H = 11.69 * 72, 8.27 * 72
    # clickable contents rows (page 2 = index 1)
    for n, y, cpi in rows:
        if n in start:
            w.add_annotation(page_number=cpi, annotation=Link(
                rect=(0.04 * W, (y - 0.004) * H, 0.96 * W, (y + 0.014) * H),
                target_page_index=start[n] - 1))
    # bookmarks sidebar: cover, contents, then family -> models
    w.add_outline_item(title="Cover", page_number=0)
    w.add_outline_item(title="Contents", page_number=1)  # ncp pages from here
    fam_item = {}
    for n in names:
        if n not in start:
            continue
        fam = family_of(n)
        if fam not in fam_item:
            fam_item[fam] = w.add_outline_item(title=dict(FAMILIES).get(fam, "Other"), page_number=start[n] - 1)
        w.add_outline_item(title=f"{n} - {DESC.get(n, '')}"[:90], page_number=start[n] - 1, parent=fam_item[fam])
    w.page_mode = "/UseOutlines"
    w.write(a.output)
    front_path.unlink(); tmp.unlink()
    print("wrote", a.output)


if __name__ == "__main__":
    main()
