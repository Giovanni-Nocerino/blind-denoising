"""Section 3 - descriptor validation on the discrete benchmark B1. Experiments 3.1-3.5.

    python -m noisefp.sec3 --out outputs/sec3

Stage 1 regenerates the 10 x 40 x 30 benchmark cells and computes the 17-coordinate superset, once,
cached to `<out>/z17.npz`. Stage 2 runs every experiment as a column subset of that tensor, so no
comparison between representations can be contaminated by a different image or a different seed.

No denoiser is executed: the PSNR of every candidate on every cell is already in the frozen tensors.

    bridge   the regenerated cells reproduce the published X13
    3.1      condition recognition            40-way, leave-one-content-domain-out
    3.2      decision-class recognition       the 40 conditions collapse to K winning candidates
    3.3      content leakage                  disjoint image identities, with a permutation null
    3.4      representation ablation IN dB    the router's realised gain - this is the decision
    3.5      distance vs substitution cost    why the router works while missing the condition
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np

t0 = time.time()
def log(msg): print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)

BLUE, VERMILLION, GREY, GREEN = "#0072B2", "#D55E00", "#666666", "#009E73"


# ------------------------------------------------------------------ stage 1: the descriptor tensor
def _one_domain(args):
    di, dom, conds, n_img = args
    from noisefp import bench
    from noisefp.z17 import z17
    imgs = bench.clean(dom, n=n_img)
    out = np.zeros((len(conds), n_img, 17))
    for ci, c in enumerate(conds):
        for ii in range(n_img):
            out[ci, ii] = z17(bench.noisy(imgs[ii], c, di, ci, ii))
    return di, out


def build_tensor(path, n_img, nproc):
    """(10, 40, n_img, 17), cached. Regenerating is deterministic, so the cache is safe to reuse."""
    from noisefp import bench
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        if z["Z"].shape[2] >= n_img:
            log(f"cache hit {path} {z['Z'].shape}")
            return z["Z"][:, :, :n_img]
        log(f"cache has only {z['Z'].shape[2]} images, recomputing")
    doms, conds, _, _ = bench.axes()
    jobs = [(di, d, conds, n_img) for di, d in enumerate(doms)]
    Z = np.zeros((len(doms), len(conds), n_img, 17))
    if nproc > 1:
        import multiprocessing as mp
        with mp.Pool(nproc) as pool:
            for di, A in pool.imap_unordered(_one_domain, jobs):
                Z[di] = A; log(f"  domain {doms[di]}")
    else:
        for j in jobs:
            di, A = _one_domain(j); Z[di] = A; log(f"  domain {doms[di]}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, Z=Z, domains=np.array(doms), conds=np.array(conds))
    return Z


# ------------------------------------------------------------------ shared helpers
def standardise(train, query):
    mu, sd = train.mean(0), train.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return (train - mu) / sd, (query - mu) / sd


def nearest_centroid(Xtr, ytr, Xq, n_cls):
    cen = np.stack([Xtr[ytr == k].mean(0) for k in range(n_cls)])
    return ((Xq[:, None, :] - cen[None]) ** 2).sum(-1)


def nn_labels(Xq, Xr, yr, chunk=512):
    """Label of each query's nearest reference. Chunked: the full pairwise matrix is 36M entries."""
    out = np.empty(len(Xq), dtype=yr.dtype)
    rr = (Xr ** 2).sum(1)
    for i in range(0, len(Xq), chunk):
        q = Xq[i:i+chunk]
        d = (q ** 2).sum(1)[:, None] - 2 * q @ Xr.T + rr[None]
        out[i:i+chunk] = yr[d.argmin(1)]
    return out


def topk_acc(D, y, k):
    order = np.argsort(D, axis=1)[:, :k]
    return float(np.mean([y[i] in order[i] for i in range(len(y))]))


def boot_paired(per_domain, n=2000, seed=0):
    """Paired bootstrap over content domains: the unit of resampling is the domain, not the image."""
    rng = np.random.default_rng(seed)
    dom_means = np.array([np.mean(v) for v in per_domain])
    idx = rng.integers(0, len(dom_means), size=(n, len(dom_means)))
    b = dom_means[idx].mean(1)
    return float(dom_means.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ------------------------------------------------------------------ the router, in dB
def router_gain(Z, idx, P, lib, nov, n_img):
    """Realised dB of `hard` over `fixed`, leave-one-content-domain-out, on the novel conditions.

    Standardisation, the calibration-best lookup and the fixed baseline are all estimated on the
    TRAINING domains only. Returns per-domain gain lists so the bootstrap can resample domains.
    """
    D = Z.shape[0]
    per_dom, per_dom_oracle, per_fam = [], [], {}
    for t in range(D):
        tr = [k for k in range(D) if k != t]
        raw = Z[np.ix_(tr, lib)][..., idx].reshape(-1, len(idx))
        ref_cond = np.tile(np.repeat(lib, n_img), len(tr))
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        R = (raw - mu) / sd
        Q = Z[t][..., idx]
        Pc = P[np.ix_(tr, lib)]
        best_of = {c: int(Pc[:, j].mean(axis=(0, 1)).argmax()) for j, c in enumerate(lib)}
        fixed = int(Pc.mean(axis=(0, 1, 2)).argmax())
        g, o = [], []
        for ci in nov:
            for ii in range(n_img):
                q = (Q[ci, ii] - mu) / sd
                j = int(((R - q) ** 2).sum(1).argmin())
                cand = best_of[ref_cond[j]]
                gain = P[t, ci, ii, cand] - P[t, ci, ii, fixed]
                g.append(gain); o.append(P[t, ci, ii].max() - P[t, ci, ii, fixed])
                per_fam.setdefault(ci, []).append(gain)
        per_dom.append(g); per_dom_oracle.append(o)
    return per_dom, per_dom_oracle, per_fam


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/sec3")
    ap.add_argument("--n-images", type=int, default=int(os.environ.get("SEC3_N_IMAGES", 30)))
    ap.add_argument("--nproc", type=int, default=int(os.environ.get("NPROC", 1)))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--skip-bridge", action="store_true")
    ap.add_argument("--ablation", action="store_true",
                    help="also run the block ablation; off by default - the paper reports Z13 only")
    a = ap.parse_args(argv)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, pandas as pd
    from scipy.stats import spearmanr
    from noisefp import bench
    from noisefp.z17 import z17, NAMES, REPRESENTATIONS, ABLATION
    REPS = ABLATION if a.ablation else REPRESENTATIONS

    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 300, "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .5})
    os.makedirs(a.out, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(f"{a.out}/{name}.pdf"); fig.savefig(f"{a.out}/{name}.png", dpi=160)
        plt.close(fig)

    doms, conds, lib, nov = bench.axes()
    log(f"{len(doms)} domains x {len(conds)} conditions x {a.n_images} images; "
        f"{len(lib)} calibration, {len(nov)} novel")

    # --- bridge: are the regenerated cells the published ones?
    if not a.skip_bridge:
        rel, worst, ok = bench.check_bridge(z17, n_domains=2, n_images=3)
        pd.DataFrame({"coordinate": NAMES[:13], "max_rel_dev": rel}).to_csv(
            f"{a.out}/bridge_check.csv", index=False)
        log(f"bridge vs frozen X13: worst relative deviation {worst:.2e} -> "
            f"{'PASS' if ok else 'FAIL'}")
        if not ok:
            raise SystemExit("bridge check failed - the regenerated cells are not the published "
                             "ones; stop and diagnose before trusting anything below")

    Z = build_tensor(f"{a.out}/z17.npz", a.n_images, a.nproc)
    log(f"descriptor tensor {Z.shape}")
    d = bench.frozen()
    # The paper's toolboxes are defined as specific column ranges of the frozen tensors, not as the
    # tensors in full. The ranges below are the definitions; do not widen them.
    zn = list(d["zoo_neural"])
    SPEC, SOTA = slice(0, 14), slice(16, 24)
    # Names carry the design axis the headroom rule turns on - how much complementarity a pool
    # holds: no learning, narrow learning, broad learning, and the mixture of the first and third.
    TB = {"Operators":   (d["P_classical"][:, :, :a.n_images],    list(d["zoo_classical"])),
          "Specialists": (d["P_neural"][:, :, :a.n_images, SPEC], zn[SPEC]),
          "Pretrained":  (d["P_neural"][:, :, :a.n_images, SOTA], zn[SOTA])}
    mb = bench.mixed_best()
    if mb is not None:
        TB["Hybrid"] = (mb[0][:, :, :a.n_images], mb[1])
    log("toolboxes: " + ", ".join(f"{k} ({v[0].shape[-1]})" for k, v in TB.items()))
    n_img = a.n_images

    # --- 3.1 condition recognition, 40-way, leave-one-content-domain-out
    rows = []
    y_cond = np.repeat(np.arange(len(conds)), n_img)
    for name, idx in REPS.items():
        t1, t3, nn1 = [], [], []
        for t in range(len(doms)):
            tr = [k for k in range(len(doms)) if k != t]
            Xtr = Z[tr][..., idx].reshape(-1, len(idx))
            Xq = Z[t][..., idx].reshape(-1, len(idx))
            Xtr, Xq = standardise(Xtr, Xq)
            ytr = np.tile(y_cond, len(tr))
            D = nearest_centroid(Xtr, ytr, Xq, len(conds))
            t1.append(topk_acc(D, y_cond, 1)); t3.append(topk_acc(D, y_cond, 3))
            nn1.append(float((nn_labels(Xq, Xtr, ytr) == y_cond).mean()))
        rows.append(dict(representation=name, centroid_top1=np.mean(t1), centroid_top3=np.mean(t3),
                         one_nn_top1=np.mean(nn1),
                         chance_top1=1/len(conds), chance_top3=3/len(conds)))
        log(f"  3.1 {name:20s} centroid top1 {np.mean(t1):.3f} top3 {np.mean(t3):.3f} | "
            f"1NN top1 {np.mean(nn1):.3f}  (chance {1/len(conds):.3f})")
    pd.DataFrame(rows).to_csv(f"{a.out}/3_1_condition_recognition.csv", index=False)

    # --- 3.2 decision-class recognition: relabel each condition by the candidate that wins it
    rows2, classes = [], {}
    for tb, (P, zoo) in TB.items():
        best = P.mean(axis=(0, 2)).argmax(1)
        uni = sorted(set(best.tolist())); rel_lab = np.array([uni.index(x) for x in best])
        classes[tb] = {"n_classes": len(uni), "chance": 1/len(uni),
                       "winners": {zoo[u]: [conds[i] for i in range(len(conds)) if best[i] == u]
                                   for u in uni}}
        log(f"  3.2 {tb}: {len(conds)} conditions -> {len(uni)} decision classes "
            f"(chance {1/len(uni):.3f})")
        y = np.repeat(rel_lab, n_img)
        for name, idx in REPS.items():
            acc, accn = [], []
            for t in range(len(doms)):
                tr = [k for k in range(len(doms)) if k != t]
                Xtr = Z[tr][..., idx].reshape(-1, len(idx))
                Xq = Z[t][..., idx].reshape(-1, len(idx))
                Xtr, Xq = standardise(Xtr, Xq)
                ytr = np.tile(y, len(tr))
                acc.append(topk_acc(nearest_centroid(Xtr, ytr, Xq, len(uni)), y, 1))
                accn.append(float((nn_labels(Xq, Xtr, ytr) == y).mean()))
            rows2.append(dict(toolbox=tb, representation=name, centroid=np.mean(acc),
                              one_nn=np.mean(accn), n_classes=len(uni), chance=1/len(uni)))
            log(f"  3.2 {tb:15s} {name:8s} centroid {np.mean(acc):.3f}  1NN {np.mean(accn):.3f}  "
                f"({len(uni)} classes, chance {1/len(uni):.3f})")
    pd.DataFrame(rows2).to_csv(f"{a.out}/3_2_decision_class.csv", index=False)
    json.dump(classes, open(f"{a.out}/3_2_decision_classes.json", "w"), indent=1)

    # --- 3.3 content leakage, PROTOCOL B, plus the re-identification diagnostic
    #     Protocol B has two disjointnesses, and both matter:
    #       image identities  - references from the first half, queries from the second, so the
    #                           same photograph is never on both sides;
    #       conditions        - 5-fold, so a query cannot find a reference of its own noise
    #                           condition, where the content signature is most comparable.
    #     The draft's protocol folded conditions ONLY, which let the same photograph sit on both
    #     sides; measured with 1-NN that inflates domain accuracy to ~43%.
    #     Chance is measured, not assumed: image identities are permuted into `n_domains` random
    #     groups and the whole measurement is repeated.
    rng = np.random.default_rng(0)
    half = n_img // 2
    n_folds = 5
    folds = np.array_split(np.arange(len(conds)), n_folds)

    def leakage(idx, group):
        """Domain accuracy under protocol B.

        `group` is (n_domains, n_images): the class of each PHOTOGRAPH. With group[d, i] = d it is
        the real measurement. The permutation null passes a random balanced regrouping of the same
        300 photographs, which leaves the geometry untouched and only relabels what counts as a
        class - the honest way to ask how much of the accuracy is structure rather than arithmetic.
        """
        cen, nn = [], []
        for f in range(n_folds):
            qc = folds[f]; rc = np.setdiff1d(np.arange(len(conds)), qc)
            Xr = Z[:, rc, :half][..., idx]; Xq = Z[:, qc, half:][..., idx]
            k = len(idx)
            fr = Xr.reshape(-1, k); fq = Xq.reshape(-1, k)
            mu, sd = fr.mean(0), fr.std(0); sd = np.where(sd < 1e-9, 1.0, sd)
            fr = (fr - mu) / sd; fq = (fq - mu) / sd
            yr = np.tile(group[:, :half][:, None, :], (1, len(rc), 1)).reshape(-1)
            yq = np.tile(group[:, half:][:, None, :], (1, len(qc), 1)).reshape(-1)
            cen.append(float((nearest_centroid(fr, yr, fq, len(doms)).argmin(1) == yq).mean()))
            nn.append(float((nn_labels(fq, fr, yr) == yq).mean()))
        return float(np.mean(cen)), float(np.mean(nn))

    TRUE_GROUP = np.repeat(np.arange(len(doms))[:, None], n_img, axis=1)

    def random_group(rng):
        """A balanced random regrouping of the 300 photographs into n_domains classes."""
        g = np.repeat(np.arange(len(doms)), n_img)
        return rng.permutation(g).reshape(len(doms), n_img)

    def reidentify(Z_, idx):
        """1-NN re-identification of the SAME photograph under a DIFFERENT noise condition.

        Shared identities on purpose: this is not a domain control, it is the sharpest available
        probe of how much image-specific signature a representation carries. Chance is
        1 / (domains x identities) because the search pool is every photograph in the benchmark.
        """
        k = len(idx)
        X = Z_[..., idx]                                  # (D, C, I, k)
        flat = X.transpose(0, 2, 1, 3).reshape(len(doms) * n_img, len(conds), k)
        ident = np.arange(len(doms) * n_img)
        hits = tot = 0
        for c in range(len(conds)):
            others = [j for j in range(len(conds)) if j != c]
            R = flat[:, others].reshape(-1, k)
            yr = np.repeat(ident, len(others))
            Q = flat[:, c]
            mu, sd = R.mean(0), R.std(0); sd = np.where(sd < 1e-9, 1.0, sd)
            got = nn_labels((Q - mu) / sd, (R - mu) / sd, yr)
            hits += int((got == ident).sum()); tot += len(ident)
        return hits / tot, 1.0 / (len(doms) * n_img)

    rows3 = []
    for name, idx in REPS.items():
        cen, nn = leakage(idx, TRUE_GROUP)
        null_c, null_n = [], []
        for _ in range(max(a.n_perm // 10, 5)):
            c0, n0 = leakage(idx, random_group(rng))
            null_c.append(c0); null_n.append(n0)
        mc, sc = float(np.mean(null_c)), float(np.std(null_c))
        mn, sn = float(np.mean(null_n)), float(np.std(null_n))
        reid, reid_chance = reidentify(Z, idx)
        rows3.append(dict(representation=name, centroid=cen, one_nn=nn,
                          null_centroid=mc, null_centroid_sd=sc,
                          null_one_nn=mn, null_one_nn_sd=sn,
                          z_centroid=(cen - mc) / (sc + 1e-12), z_one_nn=(nn - mn) / (sn + 1e-12),
                          reidentification=reid, reid_chance=reid_chance))
        log(f"  3.3 {name:24s} centroid {cen:.3f} (null {mc:.3f})  1NN {nn:.3f} (null {mn:.3f})  "
            f"same-photo re-id {reid:.3f} vs {reid_chance:.2e}")
    pd.DataFrame(rows3).to_csv(f"{a.out}/3_3_content_leakage.csv", index=False)

    # --- 3.4 the ablation that decides, measured in realised dB
    rows4 = []
    for tb, (P, zoo) in TB.items():
        for name, idx in REPS.items():
            per_dom, per_orc, per_fam = router_gain(Z, idx, P, lib, nov, n_img)
            micro, lo, hi = boot_paired(per_dom, a.n_boot)
            macro = float(np.mean([np.mean(v) for v in per_fam.values()]))
            fam = {}
            for ci, v in per_fam.items():
                fam.setdefault(bench.family(conds[ci]), []).extend(v)
            orc = float(np.mean([np.mean(v) for v in per_orc]))
            rows4.append(dict(toolbox=tb, representation=name, micro_db=micro,
                              ci_lo=lo, ci_hi=hi, macro_condition_db=macro, oracle_db=orc,
                              pct_of_oracle=100*micro/orc if orc else np.nan,
                              **{f"fam_{k}": float(np.mean(v)) for k, v in fam.items()}))
            log(f"  3.4 {tb:13s} {name:24s} {micro:+.3f} dB [{lo:+.3f}, {hi:+.3f}]  "
                f"oracle {orc:+.3f}")
    R4 = pd.DataFrame(rows4); R4.to_csv(f"{a.out}/3_4_ablation_db.csv", index=False)

    fig, axes = plt.subplots(1, len(TB), figsize=(4.6*len(TB), 3.6), sharey=False)
    for ax, tb in zip(np.atleast_1d(axes), TB):
        s = R4[R4.toolbox == tb].sort_values("micro_db")
        yy = np.arange(len(s))
        col = [VERMILLION if "Z13 (paper)" == n else BLUE for n in s.representation]
        ax.barh(yy, s.micro_db, color=col, height=.62)
        ax.errorbar(s.micro_db, yy, xerr=[s.micro_db-s.ci_lo, s.ci_hi-s.micro_db],
                    fmt="none", ecolor=GREY, elinewidth=1, capsize=2)
        ax.axvline(0, color=GREY, lw=.8)
        ax.set_yticks(yy); ax.set_yticklabels(s.representation, fontsize=7)
        ax.set_xlabel("router gain over fixed (dB)"); ax.set_title(tb)
    save(fig, "fig_3_4_ablation_db")

    # --- 3.5 does descriptor distance track what a substitution costs?
    rows5 = []
    for tb, (P, zoo) in TB.items():
        best = P.mean(axis=(0, 2)).argmax(1)
        for name, idx in REPS.items():
            C = Z[..., idx].reshape(len(doms), len(conds), n_img, len(idx)).mean(axis=(0, 2))
            C = (C - C.mean(0)) / (C.std(0) + 1e-12)
            dist, cost = [], []
            for i in range(len(conds)):
                for j in range(len(conds)):
                    if i == j: continue
                    dist.append(float(np.sqrt(((C[i]-C[j])**2).sum())))
                    cost.append(float(P[:, i, :, best[i]].mean() - P[:, i, :, best[j]].mean()))
            rho = float(spearmanr(dist, cost).statistic)
            rows5.append(dict(toolbox=tb, representation=name, spearman=rho))
            if name == "Z13 (paper)":
                fig, ax = plt.subplots(figsize=(4.2, 3.4))
                ax.scatter(dist, cost, s=7, color=BLUE, alpha=.4, linewidths=0)
                ax.set_xlabel("descriptor distance between conditions")
                ax.set_ylabel("dB lost by substituting the other's best candidate")
                ax.set_title(f"{tb} - Z13, Spearman {rho:+.2f}")
                save(fig, f"fig_3_5_distance_vs_cost_{tb}")
    pd.DataFrame(rows5).to_csv(f"{a.out}/3_5_distance_vs_cost.csv", index=False)

    json.dump({"config": vars(a), "runtime_s": round(time.time()-t0, 1),
               "n_domains": len(doms), "n_conditions": len(conds),
               "n_calibration": len(lib), "n_novel": len(nov)},
              open(f"{a.out}/summary.json", "w"), indent=1, default=str)
    log(f"DONE in {time.time()-t0:.0f}s - artefacts in {a.out}/")


if __name__ == "__main__":
    main()
