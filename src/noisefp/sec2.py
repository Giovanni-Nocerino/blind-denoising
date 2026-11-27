"""Section 2 - noise model and the Z13 descriptor. Experiments 2.1-2.5.

    python -m noisefp.sec2 --images-dir /path/to/imagenette --out outputs/sec2

Writes csv, json and vector figures; prints per-stage progress and timing. No Jupyter kernel.

    2.1  standardised sensitivity   no physical parameter is invisible to the descriptor
    2.2  redundancy                 no coordinate duplicates another
    2.3  parameter recovery         each functional estimates what it claims to
    2.4  frequency invariance       band energies track the period, structural functionals do not
    2.5  retrieval geometry         does banding stay its own nearest neighbour off-calibration?
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np

t0 = time.time()
def log(msg): print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)

# Okabe-Ito: colourblind-safe, the scientific standard
BLUE, VERMILLION, GREY = "#0072B2", "#D55E00", "#666666"
EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# ------------------------------------------------------------------ content images
def procedural_texture(shape, rng):
    """Band-limited texture with roughly natural-image statistics.

    Only so the script runs anywhere; pass --images-dir to use real photographs.
    """
    F = np.fft.fft2(rng.normal(0, 1, shape))
    fy, fx = np.meshgrid(np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1]), indexing="ij")
    img = np.real(np.fft.ifft2(F / (np.sqrt(fy**2 + fx**2) + 1e-3) ** 1.2))
    img = (img - img.min()) / (img.max() - img.min() + 1e-9)
    return np.clip(20 + 215 * img, 0, 255)


def collect_images(root):
    """Walk `root`, grouping image files by their first-level subdirectory (one per class)."""
    root = os.path.abspath(os.path.expanduser(root)); groups = {}
    for dirpath, _, files in os.walk(root):
        hits = sorted(os.path.join(dirpath, f) for f in files if f.lower().endswith(EXT))
        if hits:
            rel = os.path.relpath(dirpath, root)
            groups.setdefault("." if rel == "." else rel.split(os.sep)[0], []).extend(hits)
    for k in groups: groups[k].sort()
    return groups


def load_images(n, size, image_dir=None, seed=0):
    """Centre-cropped RGB images, drawn round-robin across classes so content stays diverse.

    Unreadable or undersized files are skipped and reported; the pool is oversampled so those
    skips do not leave gaps.
    """
    rng = np.random.default_rng(seed); paths = []
    if image_dir:
        groups = collect_images(image_dir)
        if not groups: raise FileNotFoundError(f"no images under {image_dir}")
        log(f"{sum(len(v) for v in groups.values())} files in {len(groups)} groups: "
            + ", ".join(sorted(groups)[:8]) + (" ..." if len(groups) > 8 else ""))
        keys = sorted(groups); limit = 3 * n + 20; i = 0
        while len(paths) < limit and any(len(groups[k]) > i for k in keys):
            for k in keys:
                if len(groups[k]) > i and len(paths) < limit: paths.append(groups[k][i])
            i += 1
    out, skipped = [], []
    if paths:
        from PIL import Image
        for f in paths:
            if len(out) >= n: break
            try:
                with Image.open(f) as im:
                    a = np.asarray(im.convert("RGB"), dtype=np.float64)
            except Exception as e:                       # truncated file, not an image, permissions
                skipped.append((f, type(e).__name__)); continue
            h, w = a.shape[:2]
            if h < size or w < size: skipped.append((f, "too_small")); continue
            i0, j0 = (h - size) // 2, (w - size) // 2
            out.append(a[i0:i0 + size, j0:j0 + size])
    if skipped:
        log(f"skipped {len(skipped)} files (first: "
            + ", ".join(f"{os.path.basename(f)}[{r}]" for f, r in skipped[:3]) + ")")
    if len(out) < n:
        if image_dir: log(f"warning: only {len(out)} usable images, padding with procedural textures")
        for _ in range(n - len(out)):
            out.append(np.stack([procedural_texture((size, size), rng)] * 3, -1))
    return out[:n]


# ------------------------------------------------------------------ experiments
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images-dir", default=os.environ.get("SEC2_IMAGE_DIR") or None,
                    help="directory of clean images; omit to use procedural textures")
    ap.add_argument("--out", default="outputs/sec2")
    ap.add_argument("--n-images", type=int, default=int(os.environ.get("SEC2_N_IMAGES", 8)))
    ap.add_argument("--n-seeds", type=int, default=int(os.environ.get("SEC2_N_SEEDS", 3)))
    ap.add_argument("--n-sweep", type=int, default=int(os.environ.get("SEC2_N_SWEEP", 7)))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20260906)
    a = ap.parse_args(argv)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, pandas as pd
    from scipy.stats import spearmanr
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from noisefp.z13 import z13, NAMES, BLOCKS
    from noisefp import synth

    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 300, "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .5})
    os.makedirs(a.out, exist_ok=True)

    def save(fig, name):
        """Vector for the paper, raster for quick viewing in the notebook."""
        fig.tight_layout()
        fig.savefig(f"{a.out}/{name}.pdf"); fig.savefig(f"{a.out}/{name}.png", dpi=160)
        plt.close(fig)
    log(f"config: n_images={a.n_images} n_seeds={a.n_seeds} n_sweep={a.n_sweep} size={a.size}")
    IMAGES = load_images(a.n_images, a.size, a.images_dir, seed=a.seed)
    log(f"{len(IMAGES)} images {IMAGES[0].shape}")

    def desc(fam, p, n_img=None, n_seed=None, seed0=0):
        """Descriptors of `fam` at parameters `p`, over images x noise realisations."""
        n_img = n_img or a.n_images; n_seed = n_seed or a.n_seeds
        return np.stack([z13(synth.apply_noise(im, fam, p, np.random.default_rng(seed0 + 977*i + s)))
                         for i, im in enumerate(IMAGES[:n_img]) for s in range(n_seed)])

    # --- 2.0 what each coordinate answers on each mechanism, at nominal parameters
    rows = [dict(family=f, **{n: v for n, v in zip(NAMES,
             desc(f, synth.reference_params(f), n_seed=1, seed0=7).mean(0))})
            for f in synth.FAMILIES]
    pd.DataFrame(rows).set_index("family").to_csv(f"{a.out}/overview_reference_params.csv")
    log("2.0 overview written")

    # --- noise floor: how much a coordinate wobbles at FIXED parameters, across seeds and images.
    #     Every sensitivity below is expressed in these units, so "visible" has a meaning.
    floor = {f: desc(f, synth.reference_params(f), seed0=11).std(0, ddof=1) + 1e-12
             for f in synth.FAMILIES}
    pd.DataFrame(floor, index=NAMES).T.to_csv(f"{a.out}/noise_floor.csv")
    log("noise floor estimated")

    # --- 2.1 standardised sensitivity
    cols, S = [], []
    for fam, spec in synth.FAMILIES.items():
        for par in spec:
            m = np.stack([desc(fam, {**synth.reference_params(fam), par: v}, n_seed=1, seed0=101).mean(0)
                          for v in synth.sweep_values(fam, par, a.n_sweep)])
            S.append((m.max(0) - m.min(0)) / floor[fam]); cols.append(f"{fam}.{par}")
            log(f"  sweep {fam}.{par}")
    S = np.stack(S, 1)
    sens = pd.DataFrame(S, index=NAMES, columns=cols); sens.to_csv(f"{a.out}/sensitivity.csv")
    vis = sens.max(axis=0)
    log(f"2.1 visible parameters (>3 sd): {(vis>3).sum()}/{len(vis)}; "
        f"weakest: {vis.idxmin()} at {vis.min():.1f} sd")

    M = np.log10(np.clip(S, .1, None))          # sensitivities span decades -> log colour scale
    fig, ax = plt.subplots(figsize=(.42*len(cols)+2.2, .30*len(NAMES)+1.9))
    im = ax.imshow(M, aspect="auto", cmap="Blues", vmin=np.log10(.1), vmax=np.log10(300))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90)
    ax.set_yticks(range(len(NAMES))); ax.set_yticklabels(NAMES); ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.02, ticks=np.log10([.1, 1, 10, 100]))
    cb.ax.set_yticklabels(["0.1", "1", "10", "100"])
    cb.set_label("shift across the parameter range (noise-floor sd)")
    ax.set_title("Sensitivity of each coordinate to each physical parameter", pad=8)
    save(fig, "fig_2_1_sensitivity")

    # --- 2.2 redundancy, on the population pooled over all sweeps
    POP = np.concatenate([desc(fam, {**synth.reference_params(fam), par: v},
                               n_seed=1, seed0=303)
                          for fam, spec in synth.FAMILIES.items() for par in spec
                          for v in synth.sweep_values(fam, par, max(a.n_sweep//2, 3))])
    C = np.corrcoef((POP - POP.mean(0)) / (POP.std(0) + 1e-12), rowvar=False)
    ev = np.clip(np.linalg.eigvalsh(C), 1e-12, None); p = ev / ev.sum()
    eff = float(np.exp(-(p*np.log(p)).sum()))   # effective rank = exp(entropy of the spectrum)
    off = np.abs(C - np.eye(len(C))); i, j = np.unravel_index(off.argmax(), off.shape)
    pd.DataFrame(C, index=NAMES, columns=NAMES).to_csv(f"{a.out}/feature_correlation.csv")
    log(f"2.2 effective rank {eff:.2f}/13; most correlated pair {NAMES[i]}~{NAMES[j]} "
        f"|rho|={off[i,j]:.2f}")

    # --- 2.3 parameter recovery through the coordinate each parameter was meant to drive
    #     Two pairings were corrected after the first run, both design errors of the table
    #     rather than failures of the descriptor:
    #       banding.period is no longer paired with peak_prom. peak_prom is built to be
    #         period-invariant - that is exactly what 2.4 tests - so asking it to recover the
    #         period is self-contradictory. The period is located by a band energy.
    #       neither is annular.f0. Both are frequency-LOCATION parameters, and no single
    #         fractional band is designed to locate a frequency: as the line or the ring
    #         sweeps, each band rises and then falls, so no rank coefficient can work on it.
    #         The band block locates a frequency collectively, so the quantity these two
    #         parameters were designed to drive is the centroid of the band profile. The
    #         choice is fixed by construction, not by which coordinate scored best.
    def coord(name):
        k = NAMES.index(name)
        return lambda V: V[:, k]

    def band_centroid(V):
        e = np.clip(V[:, BLOCKS["radial"]], 0, None)
        return (e * np.arange(e.shape[1])).sum(1) / (e.sum(1) + 1e-12)

    DESIGNED = [("gaussian", "sigma", "marg_var", coord("marg_var")),
                ("impulse", "p", "marg_kurt", coord("marg_kurt")),
                ("poisson", "peak", "sig_slope", coord("sig_slope")),
                ("correlated", "length", "spat_rlag01", coord("spat_rlag01")),
                ("banding", "amp", "line_frac", coord("line_frac")),
                ("banding", "period", "band centroid", band_centroid),
                ("anisotropic", "corr_x", "anisotropy", coord("anisotropy")),
                ("annular", "f0", "band centroid", band_centroid)]
    fig, axes = plt.subplots(2, 4, figsize=(9.5, 4.6)); rec = []
    for ax_, (fam, par, feat, get) in zip(axes.ravel(), DESIGNED):
        xs, ys = [], []
        for v in synth.sweep_values(fam, par, a.n_sweep):
            d = get(desc(fam, {**synth.reference_params(fam), par: v}, n_seed=1, seed0=505))
            xs += [v]*len(d); ys += list(d)
        rho = float(spearmanr(xs, ys).statistic)
        rec.append(dict(family=fam, parameter=par, feature=feat, spearman=rho))
        ax_.scatter(xs, ys, s=5, color=BLUE, alpha=.35, linewidths=0)
        ax_.set_title(f"{fam}.{par} -> {feat}\nSpearman {rho:+.2f}", fontsize=7.5)
        ax_.set_xlabel(par); ax_.set_ylabel(feat)
    save(fig, "fig_2_3_recovery")
    pd.DataFrame(rec).to_csv(f"{a.out}/parameter_recovery.csv", index=False)
    log("2.3 parameter recovery written")

    # --- 2.4 response to the period alone, amplitude and orientation held fixed
    periods = np.linspace(*synth.FAMILIES["banding"]["period"][1], 11)
    Mp = np.stack([desc("banding", {**synth.reference_params("banding"), "period": T},
                        n_seed=1, seed0=707).mean(0) for T in periods])
    Mz = (Mp - Mp.mean(0)) / floor["banding"]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for lbl, idx, col in [("band energies", BLOCKS["radial"], VERMILLION),
                          ("structural functionals", BLOCKS["structural"], BLUE)]:
        for k in idx: ax.plot(periods, Mz[:, k], color=col, alpha=.35, lw=1)
        ax.plot(periods, np.median(Mz[:, idx], 1), color=col, lw=2.4, label=lbl)
    ax.axhline(0, color=GREY, lw=.8); ax.set_xlabel("banding period (pixels)")
    ax.set_ylabel("shift (noise-floor sd)")
    ax.set_title("Coordinate response to a change of period alone")
    ax.legend(frameon=False, fontsize=7.5)
    save(fig, "fig_2_4_period_invariance")
    span = pd.DataFrame({"coordinate": NAMES, "period_span_sd": np.abs(Mz).max(0),
                         "block": ["marginal"]*3 + ["signal"] + ["spatial"] + ["band"]*4
                                  + ["structural"]*4}).set_index("coordinate")
    span.to_csv(f"{a.out}/period_response.csv")
    log("2.4 median period span by block: "
        + ", ".join(f"{k}={v:.1f}" for k, v in span.groupby("block")["period_span_sd"].median().items()))

    # --- 2.5 retrieval geometry: which family is the nearest neighbour, as the period moves?
    fams = list(synth.FAMILIES)
    refs = {f: desc(f, synth.reference_params(f), n_seed=3, seed0=909) for f in fams}
    Rall = np.concatenate([refs[f] for f in fams]); mu, sd = Rall.mean(0), Rall.std(0) + 1e-12
    refz = {f: (refs[f] - mu) / sd for f in fams}
    SPACES = {"band energies only": BLOCKS["radial"],
              "structural only": BLOCKS["structural"],
              "full Z13": list(range(13))}
    pr = np.linspace(*synth.FAMILIES["banding"]["period"][1], 9)
    res = {k: [] for k in SPACES}; conf = []
    for T in pr:
        Q = (desc("banding", {**synth.reference_params("banding"), "period": T},
                  n_seed=1, seed0=1313) - mu) / sd
        for name, idx in SPACES.items():
            won = []
            for q in Q:
                d = {f: float(((refz[f][:, idx] - q[idx])**2).sum(1).min()) for f in fams}
                won.append(min(d, key=d.get))
            res[name].append(won.count("banding") / len(Q))
            # which family it falls into when it is not banding - free, and it is what
            # section 3 needs in order to know what the mistake costs downstream
            conf.append(dict(period=round(float(T), 1), space=name,
                             **{f: won.count(f) for f in fams}))
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for (name, ys), col, mk in zip(res.items(), [VERMILLION, BLUE, GREY], ["o", "s", "^"]):
        ax.plot(pr, ys, marker=mk, ms=4.5, lw=2, color=col, label=name)
    ax.axvline(synth.reference_params("banding")["period"], color=GREY, ls=":", lw=1)
    ax.set_ylim(-.03, 1.08); ax.set_xlabel("query period (pixels)")
    ax.set_ylabel("fraction whose nearest neighbour is banding")
    ax.set_title("Correct-family retrieval as the period moves off calibration")
    ax.legend(frameon=False, fontsize=7.5)
    save(fig, "fig_2_5_retrieval_vs_period")
    pd.DataFrame(res, index=np.round(pr, 1)).to_csv(f"{a.out}/retrieval_vs_period.csv")
    pd.DataFrame(conf).to_csv(f"{a.out}/retrieval_confusion.csv", index=False)
    log("2.5 retrieval written")

    json.dump({"effective_rank": eff, "max_abs_corr": float(off[i, j]),
               "most_correlated_pair": [NAMES[i], NAMES[j]],
               "n_visible_params": int((vis > 3).sum()), "n_params": int(len(vis)),
               "weakest_param": str(vis.idxmin()), "weakest_param_sd": float(vis.min()),
               "config": vars(a), "runtime_s": round(time.time() - t0, 1)},
              open(f"{a.out}/summary.json", "w"), indent=1, default=str)
    log(f"DONE in {time.time()-t0:.0f}s - artefacts in {a.out}/")


if __name__ == "__main__":
    main()
