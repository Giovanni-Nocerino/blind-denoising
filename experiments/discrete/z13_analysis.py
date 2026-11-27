"""Stage 2 - the discrete suite's final numbers under Z13. CPU, no denoiser, no GPU.

    python z13_analysis.py

Everything is recomputed from the frozen PSNR tensor and the Z13 tensor stage 1 produced, so a
denoiser is never run: changing the descriptor changes only which column is selected.

WHAT IT PRODUCES
  geometry.csv       descriptor validation - exact-condition retrieval vs decision-class accuracy,
                     and the rank correlation between descriptor distance and substitution cost
  main.csv           every routing method per toolbox, gain over calibration-fixed, paired intervals
  per_family.csv     the same by degradation family, with the impulse ablation
  summary.txt        the readout

PROTOCOL, unchanged from the published discrete study
  outer leave-one-content-domain-out; everything - standardisation, the condition -> best-denoiser
  table, the calibration-fixed baseline, any fitted model - comes from the nine training domains and
  the 14 calibration conditions only; evaluation is the 26 held-out conditions of the held-out
  domain. Paired bootstrap over content domains and image identities jointly, 5000 replicates,
  the 26-condition suite held together.
"""
from __future__ import annotations
import argparse, os, pickle, sys, time

import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "zerotrain_zoo", "src"))
sys.path.insert(0, os.path.join(ROOT, "rewrite", "src"))
t0 = time.time()
def log(m): print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)

N_BOOT, SEED = 5000, 20260915


class _NumpyCompatUnpickler(pickle.Unpickler):
    """Read a pickle written by NumPy 2.x under NumPy 1.x, and the reverse.

    NumPy 2 moved its internals from `numpy.core` to `numpy._core`, and a pickle records the module
    path of every class it stores. The benchmark files in this repository were written months apart
    by different environments, so one of them will always be on the wrong side of that rename.
    Remapping at unpickle time is local and reversible; upgrading the environment to read a cached
    array is not.
    """

    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = module.replace("numpy._core", "numpy.core", 1)
        elif module.startswith("numpy.core"):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = module.replace("numpy.core", "numpy._core", 1)
        return super().find_class(module, name)


def read_pickle(path):
    with open(path, "rb") as fh:
        try:
            return pickle.load(fh)
        except (ModuleNotFoundError, AttributeError):
            fh.seek(0)
            return _NumpyCompatUnpickler(fh).load()


# ------------------------------------------------------------------ data
def load(out_dir, scale="none"):
    """Per-toolbox PSNR tensors and the Z13 descriptor, on the same 10 x 40 x 30 cells.

    Each pool carries its OWN tensor rather than a slice of a shared one, because MIXED-BEST comes
    from the complementary-toolbox run and is not a column range of the legacy 33-model matrix.
    """
    from noisefp.z17 import REPRESENTATIONS, NAMES
    base = os.path.join(ROOT, "zerotrain_zoo")
    res = read_pickle(os.path.join(base, "artifacts", "benchmark", "res_uniform.pkl"))
    P33 = np.concatenate([res["P_classical"], res["P_neural"][..., :14],
                          res["P_neural"][..., 16:24]], axis=-1)
    n33 = (list(res["zoo_classical"]) + list(res["zoo_neural"][:14])
           + list(res["zoo_neural"][16:24]))
    if P33.shape != (10, 40, 30, 33):
        raise RuntimeError(f"legacy tensor {P33.shape}, expected (10,40,30,33)")
    if any(n.startswith("M_gen") for n in n33):
        raise RuntimeError("the excluded generalists are in the tensor")

    P = {"classical_11": (P33[..., 0:11], n33[0:11]),
         "specialists_14": (P33[..., 11:25], n33[11:25]),
         "sota_8": (P33[..., 25:33], n33[25:33])}

    cp = os.path.join(base, "results", "complementary_toolbox", "16cb696a4f2e",
                      "complementary_benchmark.pkl")
    if os.path.exists(cp):
        c = read_pickle(cp)
        if list(c["domains"]) != list(res["domains"]) or \
           list(c["conditions"]) != list(res["conds"]):
            raise RuntimeError("MIXED-BEST is indexed on a different domain or condition order")
        Pm = np.asarray(c["P"], float)
        if Pm.shape[:3] != P33.shape[:3]:
            raise RuntimeError(f"MIXED-BEST tensor {Pm.shape} does not match the benchmark cells")
        P["mixed_best_18"] = (Pm, [str(x) for x in c["model_names"]])
    else:
        raise RuntimeError(f"{cp} is missing - MIXED-BEST cannot be assembled")

    z = np.load(os.path.join(out_dir, "z17_discrete.npz"), allow_pickle=True)
    Z17 = np.asarray(z["Z17"], float)
    if Z17.shape[:3] != P33.shape[:3]:
        raise RuntimeError(f"Z17 {Z17.shape} does not match the benchmark cells {P33.shape[:3]}")
    from noisefp.z17 import scale_correct
    Z = scale_correct(Z17[..., REPRESENTATIONS["Z13"]],
                      [NAMES[i] for i in REPRESENTATIONS["Z13"]], scale)
    for tb, (Pt, nt) in P.items():
        if not np.isfinite(Pt).all():
            raise RuntimeError(f"non-finite PSNR in {tb}")
    return dict(P=P, Z=Z, conds=list(res["conds"]), domains=list(res["domains"]),
                lib=np.arange(14), novel=np.arange(14, 40),
                toolboxes=list(P), scale=scale, coord_names=[NAMES[i] for i in REPRESENTATIONS["Z13"]])


def family_of(conds):
    """Degradation family of each condition name, as the published tables group them."""
    out = []
    for c in conds:
        s = c.lower()
        if "+" in s: out.append("mixture")
        elif s.startswith("sp_"): out.append("impulse")
        elif s.startswith("gaussian") or s.startswith("laplacian") or s.startswith("uniform"):
            out.append("additive")
        elif s.startswith("poisson") or s.startswith("speckle"): out.append("signal-dep")
        elif s.startswith("corr"): out.append("correlated")
        elif s.startswith("band"): out.append("banding")
        elif s.startswith("aniso"): out.append("anisotropic")
        elif s.startswith("annular"): out.append("annular")
        else: out.append("other")
    return np.array(out)


#: Conditions whose GENERATOR contains the impulse (salt-and-pepper) mechanism. Declared here and
#: derived independently from `fpcore` below; the two must agree or the import fails. Neither
#: membership is decidable from the condition name by prefix matching: `speckle_15` starts with
#: "sp" and is signal-dependent noise, `G25+SP5_p03` contains impulse and carries no "sp_". A
#: previous implementation matched on the name and got both wrong, which silently changed what the
#: published impulse ablation was ablating.
IMPULSE_CONDITIONS = frozenset({
    "sp_5pct",                                                   # calibration library
    "sp_8pct", "G25+SP5_p03", "G25+SP5_p06",                     # held-out conditions
    "annular+SP5_p03", "annular+SP5_p06",
})


def _impulse_from_generator():
    """The same set, read off fpcore's own condition definitions rather than off the names."""
    import fpcore as F
    out = set()
    for c in F.COND_NAMES:
        parts = F.MIXTURE_COMPONENTS.get(c, (c,))
        if any(F.FAMILY[x] == "impulse" for x in parts):
            out.add(c)
    return out


def check_condition_masks():
    """Fail loudly if the declared impulse set and the generator have drifted apart."""
    import fpcore as F
    derived = _impulse_from_generator()
    if derived != set(IMPULSE_CONDITIONS):
        raise RuntimeError(
            "the impulse mask no longer matches the generator - fix the declaration, do not "
            f"pattern-match names: only in generator {sorted(derived - set(IMPULSE_CONDITIONS))}, "
            f"only declared {sorted(set(IMPULSE_CONDITIONS) - derived)}")
    names = list(F.COND_NAMES)
    fam = family_of(names)
    for c, f in zip(names, fam):
        if (f == "impulse") != (F.FAMILY[c] == "impulse"):
            raise RuntimeError(f"family_of disagrees with fpcore on {c}: {f} vs {F.FAMILY[c]}")
        if (f == "mixture") != (c in F.MIXTURE_COMPONENTS):
            raise RuntimeError(f"family_of calls {c} {f}, fpcore says mixture={c in F.MIXTURE_COMPONENTS}")


def has_impulse(conds):
    """True where the condition's generator contains the impulse mechanism.

    The impulse ablation removes five of the 26 held-out conditions: `sp_8pct` and the four
    mixtures built on `sp_5pct`. Do not reimplement this from the condition strings.
    """
    import fpcore as F
    check_condition_masks()
    unknown = [str(c) for c in conds if str(c) not in F.CONDITIONS]
    if unknown:
        raise RuntimeError(f"not benchmark conditions: {unknown[:5]}")
    return np.array([str(c) in IMPULSE_CONDITIONS for c in conds])


# ------------------------------------------------------------------ one fold
def fold(D, tb, td):
    """Everything the held-out domain needs, fitted on the nine training domains only."""
    P, names = D["P"][tb]
    Z, lib, novel = D["Z"], D["lib"], D["novel"]
    cols = np.arange(P.shape[-1])
    tr = np.array([d for d in range(P.shape[0]) if d != td])

    A = Z[tr][:, lib]                                   # (9, 14, 30, 13)
    flat = A.reshape(-1, A.shape[-1]); mu, sd = flat.mean(0), flat.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    refs = ((A - mu) / sd).transpose(1, 0, 2, 3).reshape(-1, A.shape[-1])
    ref_cond = np.repeat(np.arange(len(lib)), len(tr) * A.shape[2])

    perf = P[tr][:, lib][..., cols].mean(axis=(0, 2))    # (14, K) calibration performance
    best_for_lib = perf.argmax(1)                        # condition -> column inside `cols`
    fixed = int(P[tr][:, lib][..., cols].mean(axis=(0, 1, 2)).argmax())

    Q = (Z[td, novel].reshape(-1, Z.shape[-1]) - mu) / sd
    d2 = ((Q[:, None] - refs[None]) ** 2).sum(-1)
    nearest_cond = ref_cond[d2.argmin(1)]
    hard = best_for_lib[nearest_cond]

    Pq = P[td][novel][..., cols].reshape(-1, len(cols))  # (26*30, K)
    return dict(tr=tr, cols=cols, mu=mu, sd=sd, refs=refs, ref_cond=ref_cond,
                best_for_lib=best_for_lib, fixed=fixed, Pq=Pq, hard=hard,
                nearest_cond=nearest_cond, perf=perf,
                cond_idx=np.repeat(novel, Z.shape[2]), img_idx=np.tile(np.arange(Z.shape[2]),
                                                                       len(novel)))


def learned(D, tb, td, f, mode, Cs=(0.01, 0.1, 1.0, 10.0, 100.0)):
    """Logistic regression on Z13: -> calibration condition, or -> denoiser index directly.

    The regularisation strength is chosen by an inner leave-one-training-domain-out loop, so the
    held-out content domain plays no part in it.
    """
    from sklearn.linear_model import LogisticRegression
    P, _ = D["P"][tb]
    Z, lib, novel = D["Z"], D["lib"], D["novel"]
    cols, tr = f["cols"], f["tr"]

    def xy(dom):
        X = ((Z[dom][:, lib] - f["mu"]) / f["sd"]).reshape(-1, Z.shape[-1])
        if mode == "condition":
            y = np.tile(np.repeat(np.arange(len(lib)), Z.shape[2]), len(dom))
        else:
            y = P[dom][:, lib][..., cols].reshape(-1, len(cols)).argmax(1)
        return X, y

    best_C, best_v = None, -np.inf
    for C in Cs:
        v = []
        for u in tr:
            inner = np.array([d for d in tr if d != u])
            X, y = xy(inner)
            if len(np.unique(y)) < 2: continue
            m = LogisticRegression(C=C, max_iter=2000).fit(X, y)
            Xi = ((Z[u][:, lib] - f["mu"]) / f["sd"]).reshape(-1, Z.shape[-1])
            pred = m.predict(Xi)
            sel = f["best_for_lib"][pred] if mode == "condition" else pred
            Pi = P[u][:, lib][..., cols].reshape(-1, len(cols))
            v.append(Pi[np.arange(len(sel)), sel].mean())
        if v and np.mean(v) > best_v: best_C, best_v = C, float(np.mean(v))

    X, y = xy(tr)
    m = LogisticRegression(C=best_C, max_iter=2000).fit(X, y)
    Q = (Z[td, novel].reshape(-1, Z.shape[-1]) - f["mu"]) / f["sd"]
    pred = m.predict(Q)
    return (f["best_for_lib"][pred] if mode == "condition" else pred), best_C


def load_niqe(D, tb, td):
    """NIQE of every candidate output, from the k-inference cache (novel conditions only)."""
    base = os.path.join(ROOT, "zerotrain_zoo", "runtime", "k_inference_cache")
    novel, doms, conds = D["novel"], D["domains"], D["conds"]
    rows = []
    for ci in novel:
        p = os.path.join(base, f"full_{tb}_{doms[td]}_{ci}_{conds[ci]}.pkl")
        if not os.path.exists(p): return None
        z = read_pickle(p)
        want = list(D["P"][tb][1])
        if list(z["names"]) != want:
            raise RuntimeError(f"the NIQE cache for {tb} lists candidates in a different order "
                               f"than the PSNR tensor; refusing to index one by the other")
        rows.append(np.asarray(z["nr"]["niqe"] if isinstance(z["nr"], dict) else z["nr"], float))
    return np.concatenate(rows, 0)


# ------------------------------------------------------------------ descriptor geometry
def geometry(D, out):
    """Does Z13 recognise the corruption, and does it recognise the DECISION?"""
    Z, conds = D["Z"], D["conds"]
    n_dom, n_cond, n_img, _ = Z.shape
    rows = []
    top1 = top3 = tot = 0
    retrieved = np.zeros((n_dom, n_cond, n_img), int)
    for td in range(n_dom):
        tr = np.array([d for d in range(n_dom) if d != td])
        A = Z[tr]
        flat = A.reshape(-1, A.shape[-1]); mu, sd = flat.mean(0), flat.std(0)
        sd = np.where(sd == 0, 1.0, sd)
        refs = ((A - mu) / sd).transpose(1, 0, 2, 3).reshape(-1, A.shape[-1])
        ref_cond = np.repeat(np.arange(n_cond), len(tr) * n_img)
        Q = (Z[td].reshape(-1, Z.shape[-1]) - mu) / sd
        d2 = ((Q[:, None] - refs[None]) ** 2).sum(-1)
        per_cond = np.stack([d2[:, ref_cond == c].min(1) for c in range(n_cond)], 1)
        o = np.argsort(per_cond, 1)
        truth = np.repeat(np.arange(n_cond), n_img)
        top1 += int((o[:, 0] == truth).sum()); top3 += int((o[:, :3] == truth[:, None]).any(1).sum())
        tot += len(truth)
        retrieved[td] = o[:, 0].reshape(n_cond, n_img)
    rows.append(dict(quantity="exact condition, 1-NN, 40-way", value=top1/tot, chance=1/n_cond,
                     n=tot))
    rows.append(dict(quantity="exact condition, top-3", value=top3/tot, chance=3/n_cond, n=tot))

    for tb in D["toolboxes"]:
        P, _ = D["P"][tb]
        acc = n = 0; cls_of = None
        for td in range(n_dom):
            tr = np.array([d for d in range(n_dom) if d != td])
            pref = P[tr].mean(axis=(0, 2)).argmax(1)                 # 40 conditions -> denoiser
            cls_of = pref
            truth = np.repeat(np.arange(n_cond), n_img).reshape(n_cond, n_img)
            acc += int((pref[retrieved[td]] == pref[truth]).sum()); n += truth.size
        maj = np.bincount(cls_of).max()/len(cls_of)
        rows.append(dict(quantity=f"decision class [{tb}]", value=acc/n,
                         chance=1/len(np.unique(cls_of)), majority=maj,
                         n_classes=len(np.unique(cls_of)), n=n))

    # descriptor distance against the dB cost of substituting one condition's denoiser for another
    from scipy.stats import spearmanr
    cen = Z.mean(axis=(0, 2))                                         # (40, 13)
    s = Z.reshape(-1, Z.shape[-1]).std(0); s = np.where(s == 0, 1, s)
    dist = np.sqrt((((cen[:, None] - cen[None]) / s) ** 2).sum(-1))
    for tb in D["toolboxes"]:
        P, _ = D["P"][tb]
        M_ = P.mean(axis=(0, 2))
        pref = M_.argmax(1); best = M_.max(1)
        cost = best[:, None] - M_[np.arange(n_cond)[:, None], pref[None]]
        iu = ~np.eye(n_cond, dtype=bool)
        r, p = spearmanr(dist[iu], cost[iu])
        rows.append(dict(quantity=f"Spearman(distance, substitution cost) [{tb}]", value=r,
                         p_value=p, n=int(iu.sum())))
    G = pd.DataFrame(rows); G.to_csv(os.path.join(out, "geometry.csv"), index=False)
    log("geometry\n" + G.to_string(index=False))
    return G


# ------------------------------------------------------------------ bootstrap
def boot(gains, n_boot=N_BOOT, seed=SEED):
    """gains: (n_dom, n_img, n_cond, n_arm) -> point estimate and paired draws over arms."""
    rng = np.random.default_rng(seed)
    nd, ni = gains.shape[0], gains.shape[1]
    cell = gains.mean(2)                                   # average the 26-condition suite first
    point = cell.mean(axis=(0, 1))
    di = rng.integers(0, nd, size=(n_boot, nd)); ii = rng.integers(0, ni, size=(n_boot, ni))
    draws = np.empty((n_boot, gains.shape[-1]))
    for b in range(n_boot):
        draws[b] = cell[np.ix_(di[b], ii[b])].mean(axis=(0, 1))
    return point, draws


def ci(d, lo=2.5, hi=97.5):
    return float(np.percentile(d, lo)), float(np.percentile(d, hi))


_D = None


def _part_path(parts, tb, td):
    return os.path.join(parts, f"{tb}_{td}.pkl")


def _work(job):
    """One (toolbox, held-out domain) fold: every per-fold selection, cached to disk."""
    tb, td, parts = job
    D = _D
    f = fold(D, tb, td)
    sel, Cs = {"hard": f["hard"]}, []
    for mode, nm in (("condition", "lr_condition"), ("direct", "lr_direct")):
        s_, C_ = learned(D, tb, td, f, mode); sel[nm] = s_; Cs.append((tb, td, mode, C_))
    nr = load_niqe(D, tb, td)
    if nr is not None:
        sel["nr_niqe"] = nr.argmin(1)          # run every candidate, keep the best-looking
    tmp = _part_path(parts, tb, td) + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(dict(Pq=f["Pq"], fixed=f["fixed"], sel=sel, Cs=Cs), fh)
    os.replace(tmp, _part_path(parts, tb, td))
    return tb, td


def run_folds(D, parts, workers, budget):
    """Fill the fold cache in parallel; stop starting new work after `budget` seconds."""
    global _D
    _D = D
    os.makedirs(parts, exist_ok=True)
    jobs = [(tb, td, parts) for tb in D["toolboxes"] for td in range(D["Z"].shape[0])
            if not os.path.exists(_part_path(parts, tb, td))]
    if not jobs:
        return True
    import multiprocessing as mp
    t_start = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for i, (tb, td) in enumerate(pool.imap_unordered(_work, jobs), 1):
            log(f"  fold cached {tb} {td+1} ({i}/{len(jobs)})")
            if budget and time.time() - t_start > budget:
                pool.terminate()
                break
    left = [j for j in jobs if not os.path.exists(_part_path(parts, j[0], j[1]))]
    log(f"fold cache: {len(left)} folds still missing")
    return not left


def main(argv=None):
    ap = argparse.ArgumentParser(description="discrete suite under Z13")
    ap.add_argument("--cache", default=os.path.join(HERE, "cache"))
    ap.add_argument("--out", default=None,
                    help="default: results/ for --scale none (frozen), results_log/ for --scale log")
    ap.add_argument("--scale", choices=["none", "log"], default="log",
                    help="log(marg_var), asinh(marg_kurt) before standardisation")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget", type=float, default=0,
                    help="seconds after which fold caching stops (resume by re-running); 0 = none")
    a = ap.parse_args(argv)
    a.out = a.out or os.path.join(HERE, "results" if a.scale == "none" else "results_log")
    os.makedirs(a.out, exist_ok=True)

    D = load(a.cache, a.scale)
    log(f"scale correction: {a.scale}")
    for tb in D["toolboxes"]:
        log(f"  {tb:24s} {D['P'][tb][0].shape[-1]:2d} candidates")
    log(f"Z13 {D['Z'].shape}  coords {D['coord_names']}")
    parts = os.path.join(a.out, "_fold_cache")
    if not run_folds(D, parts, a.workers, a.budget):
        log("incomplete - re-run the same command to resume")
        return 2
    geometry(D, a.out)

    conds = np.array(D["conds"]); novel = D["novel"]
    fam = family_of(conds)[novel]; imp = has_impulse(conds)[novel]
    n_dom, n_img, n_cond = D["Z"].shape[0], D["Z"].shape[2], len(novel)

    # One call each for `hard` and the learned routers; K calls for exhaustive NIQE selection,
    # which is the alternative a practitioner reaches for when there is no descriptor.
    ARMS = ["hard", "lr_condition", "lr_direct", "nr_niqe", "oracle"]
    CALLS = {"hard": "1", "lr_condition": "1", "lr_direct": "1", "nr_niqe": "K", "oracle": "-"}
    main_rows, fam_rows = [], []
    Cs = []
    for tb in D["toolboxes"]:
        G = np.full((n_dom, n_img, n_cond, len(ARMS)), np.nan)
        head = np.zeros((n_dom, n_img, n_cond))
        nr_ok = True
        for td in range(n_dom):
            with open(_part_path(parts, tb, td), "rb") as fh:
                W = pickle.load(fh)
            Pq, fx, sel = W["Pq"], W["fixed"], dict(W["sel"])
            base = Pq[:, fx]
            Cs.extend(W["Cs"])
            if "nr_niqe" not in sel:
                nr_ok = False                      # this pool has no cached no-reference scores
            for j, arm in enumerate(ARMS):
                if arm == "oracle":
                    v = Pq.max(1)
                elif arm not in sel:
                    continue                       # left as NaN and dropped from the tables
                else:
                    v = Pq[np.arange(len(Pq)), sel[arm]]
                G[td, :, :, j] = (v - base).reshape(n_cond, n_img).T
            head[td] = (Pq.max(1) - base).reshape(n_cond, n_img).T
        if not nr_ok:
            log(f"  {tb}: no NIQE cache for this pool - the exhaustive arm is left empty")
            G[..., ARMS.index("nr_niqe")] = np.nan
        keep = ~np.isnan(G).any(axis=(0, 1, 2))
        pt_, dr_ = boot(G[..., keep], a.n_boot)
        pt = np.full(len(ARMS), np.nan); dr = np.full((a.n_boot, len(ARMS)), np.nan)
        pt[keep] = pt_; dr[:, keep] = dr_
        hd = float(head.mean())
        row = dict(toolbox=tb, oracle_headroom_db=hd, n_boot=a.n_boot)
        for j, arm in enumerate(ARMS):
            if not keep[j]:
                row[f"{arm}_db"] = np.nan; continue
            lo, hi = ci(dr[:, j])
            row[f"{arm}_db"], row[f"{arm}_lo"], row[f"{arm}_hi"] = pt[j], lo, hi
            if arm != "hard":
                d = dr[:, j] - dr[:, ARMS.index("hard")]
                row[f"{arm}_minus_hard"] = pt[j] - pt[ARMS.index("hard")]
                row[f"{arm}_minus_hard_lo"], row[f"{arm}_minus_hard_hi"] = ci(d)
        row["hard_recovered_pct"] = 100 * pt[ARMS.index("hard")] / hd if hd else np.nan
        main_rows.append(row)
        for f_ in sorted(set(fam)):
            m = fam == f_
            pf, df = boot(G[:, :, m][..., keep], 1000)
            fam_rows.append(dict(toolbox=tb, family=f_, n_conditions=int(m.sum()),
                                 hard_db=pf[ARMS.index("hard")],
                                 hard_lo=ci(df[:, ARMS.index("hard")])[0],
                                 hard_hi=ci(df[:, ARMS.index("hard")])[1],
                                 oracle_headroom_db=float(head[:, :, m].mean())))
        pn, dn = boot(G[:, :, ~imp][..., keep], a.n_boot)
        lo, hi = ci(dn[:, ARMS.index("hard")])
        main_rows[-1]["hard_no_impulse_db"] = pn[ARMS.index("hard")]
        main_rows[-1]["hard_no_impulse_lo"], main_rows[-1]["hard_no_impulse_hi"] = lo, hi
        log(f"{tb}: hard {pt[ARMS.index('hard')]:+.3f} dB, headroom {hd:.3f}, "
            f"without impulse {pn[ARMS.index('hard')]:+.3f}")
    M = pd.DataFrame(main_rows); M.to_csv(os.path.join(a.out, "main.csv"), index=False)
    pd.DataFrame(fam_rows).to_csv(os.path.join(a.out, "per_family.csv"), index=False)
    pd.DataFrame(Cs, columns=["toolbox","test_domain","mode","selected_C"]).to_csv(
        os.path.join(a.out, "lr_inner_selection.csv"), index=False)

    L = ["Discrete suite under Z13 - final numbers", f"scale correction: {a.scale}", "",
         f"descriptor: Z13 = {D['coord_names']}",
         f"paired bootstrap over content domains and image identities, {a.n_boot} replicates", "",
         f"{'toolbox':24s}{'headroom':>10s}{'hard':>22s}{'recovered':>11s}{'no impulse':>12s}"]
    for r in main_rows:
        L.append(f"{r['toolbox']:24s}{r['oracle_headroom_db']:10.3f}"
                 f"  {r['hard_db']:+7.3f}[{r['hard_lo']:+6.3f},{r['hard_hi']:+6.3f}]"
                 f"{r['hard_recovered_pct']:10.0f}%{r['hard_no_impulse_db']:+12.3f}")
    L += ["", "paired against one-call routing  (inference cost in brackets)"]
    for r in main_rows:
        for arm in ("lr_condition", "lr_direct", "nr_niqe"):
            if f"{arm}_minus_hard" not in r or not np.isfinite(r[f"{arm}_db"]): continue
            L.append(f"   {r['toolbox']:24s}{arm:16s}[{CALLS[arm]:>1s} call(s)]"
                     f"{r[arm+'_minus_hard']:+8.3f} "
                     f"[{r[arm+'_minus_hard_lo']:+7.3f}, {r[arm+'_minus_hard_hi']:+7.3f}]")
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(L) + "\n")
    log("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
