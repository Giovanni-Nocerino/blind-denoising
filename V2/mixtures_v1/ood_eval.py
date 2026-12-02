#!/usr/bin/env python3
"""The OOD suites routed against the 60-level parametric bank, with D13 and with the frozen dscon.

    python ood_eval.py build [--nproc 10]     # regenerate the images, compute both descriptors
    python ood_eval.py route                  # routing, flag, bootstrap

Suites (existing PSNR of the 36 candidates; images regenerated with their own single definitions):
  jpeg      noise + JPEG, 9 conditions (tools/jpeg_conditions.corrupt), photographs 1-30
  jclean    JPEG alone, 5 qualities (tools/jpeg_clean.corrupt)
  pg        Poisson + read noise, 6 conditions (tools/poisson_gaussian_conditions.corrupt)
  jstrong   JPEG alone at quality 20/10/5, the paper's Appendix O study (jpeg_clean.corrupt;
            tensors in experiments/jpeg_specialist/strong; added 1 December 2026)
  sidd      1,280 SIDD sRGB validation blocks (real camera noise)
Gate: on every regenerated synthetic cell, D13's Z17 must equal the stored Z17 to 1e-9.

Routing (as route_mixtures.py): references = bank cells of the other nine domains (synthetic
suites) or of all ten (SIDD); standardisation on the references; condition -> best candidate and the
calibration-fixed candidate from the references; 1-NN. Flag: s_out over the 60 bank conditions,
threshold = 99th percentile of the bank's own held-out cells (route_mixtures.py). Bootstrap:
stats.boot over domains and photographs (synthetic), image clusters (SIDD, 40 scenes).
"""
from __future__ import annotations
import argparse, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent; SUB = EXP.parent / "submission"
sys.path[:0] = [str(HERE), str(SUB / "lib"), str(SUB / "src"), str(SUB / "tools"), str(EXP / "descriptor")]
import mixture_design as MD                                          # noqa: E402

IMN = str(EXP / "zerotrain_zoo" / "data" / "imagenette")
SIDD_MAT = EXP / "data" / "SIDD_Validation_sRGB" / "ValidationNoisyBlocksSrgb.mat"
R = HERE / "results"
T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)

SUITES = {
    "jpeg": dict(files=["experiments/jpeg/jpeg_classical.npz", "experiments/jpeg/jpeg_general_gpu.npz",
                        "experiments/jpeg/jpeg_specialists_v2.npz"]),
    "jclean": dict(files=["experiments/jpeg_clean/jc_classical.npz", "experiments/jpeg_clean/jc_general_gpu.npz",
                          "experiments/jpeg_clean/jc_specialists_v2.npz"]),
    "jstrong": dict(files=["experiments/jpeg_specialist/strong/jc_classical.npz",
                           "experiments/jpeg_specialist/strong/jc_general_gpu.npz",
                           "experiments/jpeg_specialist/strong/jc_specialists_v2.npz"]),
    "pg": dict(files=["experiments/poisson_gaussian/pg_classical.npz", "experiments/poisson_gaussian/pg_general_gpu.npz",
                      "experiments/poisson_gaussian/pg_specialists_v2.npz"]),
}


def _desc(y):
    import d13_final as Dz, stats_lib as SL, dscon
    z17 = Dz.z17(y); z13 = Dz.z13_from_z17(z17[None], "log")[0]
    from d13_final import NAMES13
    return z17, z13, dscon.from_parts(SL.stats(y), float(z13[list(NAMES13).index("marg_var")]))


def _job(args):
    suite, di, dname, conds_disc = args
    os.chdir(SUB)
    import jpeg_conditions as J, jpeg_clean as JC, poisson_gaussian_conditions as PG
    imgs = J.load_domain(IMN, dname)
    if suite == "jpeg":
        cells = [(k, lambda im, ii, b=b, q=q: J.corrupt(im, di, conds_disc.index(b), ii, q)) for k, (b, q) in enumerate(J.CONDITIONS)]
    elif suite == "jclean":
        cells = [(k, lambda im, ii, q=q: JC.corrupt(im, q)) for k, q in enumerate(JC.QUALITIES)]
    elif suite == "jstrong":
        cells = [(k, lambda im, ii, q=q: JC.corrupt(im, q)) for k, q in enumerate((20, 10, 5))]
    else:
        cells = [(k, lambda im, ii, b=b, s=s: PG.corrupt(im, di, conds_disc.index(b), ii, s)) for k, (b, s) in enumerate(PG.CONDITIONS)]
    out = []
    for k, f in cells:
        for ii, im in enumerate(imgs):
            out.append((k, ii) + _desc(f(im, ii)))
    return suite, di, out


def _sidd_job(blocks):
    return [_desc(np.asarray(b, float)) for b in blocks]


def build(a):
    os.chdir(SUB)
    import loaders as L
    D = L.load_discrete(); conds_disc = list(D["conds"]); doms = list(D["domains"])
    want = a.suites.split(",") if a.suites else list(SUITES) + ["sidd"]
    jobs = [(s, di, d, conds_disc) for s in SUITES if s in want for di, d in enumerate(doms)]
    store = {}
    with ProcessPoolExecutor(a.nproc) as ex:
        for suite, di, out in ex.map(_job, jobs):
            z = np.load(SUB / SUITES[suite]["files"][0], allow_pickle=True)
            nc = z["P"].shape[1]
            S = store.setdefault(suite, dict(Z17=np.empty((10, nc, 30, 17)), Z13=np.empty((10, nc, 30, 13)), DS=np.empty((10, nc, 30, 7))))
            for k, ii, z17, z13, ds in out:
                S["Z17"][di, k, ii] = z17; S["Z13"][di, k, ii] = z13; S["DS"][di, k, ii] = ds
            gap = np.abs(S["Z17"][di] - z["Z17"][di]).max()
            if gap > 1e-9:
                raise SystemExit(f"gate failed: {suite} domain {di}: regenerated Z17 differs by {gap:.2e}")
            log(f"{suite} {doms[di]}: gate ok")
    for s, S in store.items():
        np.savez(R / f"ood_{s}_desc.npz", Z13=S["Z13"], DS=S["DS"], domains=np.array(doms))
    if "sidd" not in want:
        return
    import scipy.io as sio
    blocks = sio.loadmat(SIDD_MAT)["ValidationNoisyBlocksSrgb"]
    z = np.load(SUB / "raw" / "sidd" / "validation_cache" / "validation_z17.npz", allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    imgs = [blocks[int(i.split("_")[1]), int(i.split("_block_")[1])] for i in ids]
    chunks = [imgs[i::a.nproc] for i in range(a.nproc)]
    res = [None] * len(imgs)
    with ProcessPoolExecutor(a.nproc) as ex:
        for c, out in enumerate(ex.map(_sidd_job, chunks)):
            for j, o in enumerate(out):
                res[c + j * a.nproc] = o
    Z17 = np.array([o[0] for o in res])
    gap = np.abs(Z17 - z["Z17"]).max(); log(f"SIDD gate: max |dZ17| {gap:.2e}")
    if gap > 1e-6:
        raise SystemExit("SIDD gate failed")
    np.savez(R / "ood_sidd_desc.npz", Z13=np.array([o[1] for o in res]), DS=np.array([o[2] for o in res]), ids=np.array(ids))
    log("wrote ood_*_desc.npz")


def _p36_synthetic(suite):
    names = []
    cols = []
    for f in SUITES[suite]["files"]:
        z = np.load(SUB / f, allow_pickle=True)
        for j, n in enumerate(map(str, z["names"])):
            if n in MD.UNION36 and n not in names:
                names.append(n); cols.append(np.asarray(z["P"], float)[..., j])
    assert sorted(names) == sorted(MD.UNION36), set(MD.UNION36) - set(names)
    return np.stack([cols[names.index(n)] for n in MD.UNION36], -1)         # (dom, cond, img, 36)


def _p36_sidd(ids):
    V = SUB / "raw" / "sidd" / "validation_cache"; h = str(np.load(V / "validation_z17.npz")["hash"])
    v = np.load(SUB / "raw" / "sidd" / "sidd_validation.npz", allow_pickle=True)
    assert [str(x) for x in v["ids"]] == ids
    spec = {str(n): np.asarray(v["P"], float)[:, j] for j, n in enumerate(v["names"])}
    cols = []
    for n in MD.UNION36:
        if n in spec:
            cols.append(spec[n]); continue
        for cand in (n, {"S_SwinIR": "S_SwinIR_s15"}.get(n, n)):
            p = V / f"metrics_{cand}_{h}.npz"
            if p.exists():
                cols.append(np.load(p)["psnr"]); break
        else:
            raise SystemExit(f"SIDD: no PSNR for {n}")
    return np.stack(cols, 1)


def route(a):
    import stats as S
    from route_mixtures import load_bank, qda
    Pb, Zb13, cond, dom = load_bank(MD.UNION36)
    Zbds = np.load(R / "bank_dscon.npz")["Z"]
    bc = sorted(set(cond)); ci = np.array([bc.index(c) for c in cond])
    doms = sorted(set(dom))
    rows = []
    for desc, Zb in (("D13", np.asarray(Zb13, float)), ("dscon", Zbds)):
        key = "Z13" if desc == "D13" else "DS"
        # flag threshold from the bank's own held-out cells
        thr_s = []
        fits = {}
        for dn in doms + ["ALL"]:
            tr = dom != dn
            Rz = Zb[tr]; mu = Rz.mean(0); sd = Rz.std(0); sd = np.where(sd < 1e-12, 1, sd)
            Rs = (Rz - mu) / sd; lab = ci[tr]
            fits[dn] = dict(mu=mu, sd=sd, Rs=Rs, lab=lab, s_out=qda(Rs, lab, len(bc)),
                            best=np.array([Pb[tr][lab == l].mean(0).argmax() for l in range(len(bc))]),
                            fixed=int(Pb[tr].mean(0).argmax()))
            if dn != "ALL":
                thr_s.append(fits[dn]["s_out"]((Zb[~tr] - mu) / sd))
        thr = float(np.percentile(np.concatenate(thr_s), 99))
        for suite in list(SUITES) + ["sidd"]:
            d = np.load(R / f"ood_{suite}_desc.npz", allow_pickle=True)
            if suite == "sidd":
                ids = [str(x) for x in d["ids"]]; P = _p36_sidd(ids); Q = d[key]
                F = fits["ALL"]; Qs = (Q - F["mu"]) / F["sd"]
                D2 = (Qs ** 2).sum(1)[:, None] - 2 * Qs @ F["Rs"].T + (F["Rs"] ** 2).sum(1)[None]
                ch = F["best"][F["lab"][D2.argmin(1)]]; ar = np.arange(len(P))
                g = P[ar, ch] - P[:, F["fixed"]]; o = P.max(1) - P[:, F["fixed"]]
                flag = F["s_out"](Qs) > thr
                scene = np.array([int(i.split("_")[1]) for i in ids])
                rng = np.random.default_rng(S.SEED); us = np.unique(scene)
                draws = []
                for _ in range(S.N_BOOT):
                    pick = rng.choice(us, len(us)); m = np.concatenate([np.where(scene == u)[0] for u in pick])
                    draws.append(g[m].mean())
                lo, hi = np.percentile(draws, [2.5, 97.5])
                rows.append(dict(descriptor=desc, suite="sidd", condition="all", gain=g.mean(), lo=lo, hi=hi,
                                 gain_flag_fallback=(g * ~flag).mean(),
                                 oracle=o.mean(), flagged=flag.mean(), fixed=MD.UNION36[F["fixed"]], n=len(g)))
                continue
            P = _p36_synthetic(suite); Q = d[key]; dn_s = [str(x) for x in d["domains"]]
            nc = P.shape[1]
            G = np.empty((10, 30, nc, 2)); FL = np.empty((10, 30, nc))
            for di, dn in enumerate(dn_s):
                F = fits[dn]; q = Q[di].reshape(-1, Q.shape[-1]); qs = (q - F["mu"]) / F["sd"]
                D2 = (qs ** 2).sum(1)[:, None] - 2 * qs @ F["Rs"].T + (F["Rs"] ** 2).sum(1)[None]
                ch = F["best"][F["lab"][D2.argmin(1)]].reshape(nc, 30)
                Pd = P[di]                                                   # (cond, img, 36)
                for k in range(nc):
                    G[di, :, k, 0] = Pd[k, np.arange(30), ch[k]] - Pd[k, :, F["fixed"]]
                    G[di, :, k, 1] = Pd[k].max(-1) - Pd[k, :, F["fixed"]]
                FL[di] = (F["s_out"](qs) > thr).reshape(nc, 30).T
            pt, dr = S.boot(G)
            z = np.load(SUB / SUITES[suite]["files"][0], allow_pickle=True)
            rows.append(dict(descriptor=desc, suite=suite, condition="all", gain=pt[0], lo=np.percentile(dr[:, 0], 2.5),
                             hi=np.percentile(dr[:, 0], 97.5), oracle=pt[1], flagged=FL.mean(), n=G[..., 0].size,
                             gain_flag_fallback=(G[..., 0] * (1 - FL)).mean(),
                             fixed=MD.UNION36[fits[dn_s[0]]["fixed"]]))
            for k, cn in enumerate(map(str, z["conditions"])):
                rows.append(dict(descriptor=desc, suite=suite, condition=cn, gain=G[:, :, k, 0].mean(),
                                 oracle=G[:, :, k, 1].mean(), flagged=FL[:, :, k].mean()))
    df = pd.DataFrame(rows); df.to_csv(R / "ood_eval.csv", index=False)
    pd.set_option("display.width", 200)
    a_ = df[df.condition == "all"].copy()
    a_["gain [CI]"] = [f"{g:+.2f} [{l:+.2f}, {h:+.2f}]" for g, l, h in zip(a_.gain, a_.lo, a_.hi)]
    print(a_.pivot(index="suite", columns="descriptor", values="gain [CI]").to_string())
    print(a_.pivot(index="suite", columns="descriptor", values="flagged").round(3).to_string())
    print("gain when flagged queries fall back to the calibration-fixed candidate:")
    print(a_.pivot(index="suite", columns="descriptor", values="gain_flag_fallback").round(2).to_string())
    print(a_[a_.descriptor == "D13"].set_index("suite")[["oracle", "fixed"]].round(2).to_string())
    c = df[df.condition != "all"].pivot_table(index=["suite", "condition"], columns="descriptor", values="gain")
    c["oracle"] = df[(df.condition != "all") & (df.descriptor == "D13")].set_index(["suite", "condition"]).oracle
    print(c.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["build", "route"])
    ap.add_argument("--nproc", type=int, default=10)
    ap.add_argument("--suites", default="", help="comma list of suites (and sidd); default all")
    a = ap.parse_args(); {"build": build, "route": route}[a.stage](a)
