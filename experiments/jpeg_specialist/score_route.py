#!/usr/bin/env python3
"""Score M_jpeg on the benchmark, then route clean-JPEG queries with JPEG in the calibration bank.

    python score_route.py score          # gates, then M_jpeg PSNR on the 40 frozen + 5 clean-JPEG conditions
    python score_route.py analyze        # routing, controls, CSVs in results/

POST-FREEZE DIAGNOSTIC (9 November 2026), companion of train_jpeg.py. Nothing frozen is modified:
the clean-JPEG cells, their descriptors and the PSNR of every published candidate are read from
experiments/jpeg_clean (tools/jpeg_clean.py); only the M_jpeg column is new.

POOLS. Specialists (14) and Union (36), each with and without M_jpeg (15 and 37 columns).

BANK, leave-one-domain-out as loaders.fold: the 14 synthetic calibration conditions of the nine
training domains plus, when covered, the clean-JPEG cells of the same nine domains under ONE label
"JPEG" (the five qualities pooled, as M_jpeg pools them). Each label maps to the candidate with the
best mean PSNR on its references in the training domains. 1-NN on the bank z-scored on itself
(jpeg_covering.route). Queries: the held-out domain's clean-JPEG cells, i.e. ImageNette photographs
of a domain whose JPEG references were never in the bank, through a network trained on DIV2K only.

PROTOCOLS: synthetic only (no JPEG reference); all covered (references of all five qualities);
quality out (references of the other four qualities, the fifth queried).

CONTROLS with all five qualities covered: the 26 withheld frozen conditions and the 14 calibration
conditions of the held-out domain are routed again; reported: share captured by the JPEG label and
the change in PSNR against the synthetic-only routing of the same pool, paired bootstrap.

GATES before scoring: (1) the clean-JPEG cells are rebuilt here and gauss_s1.2 reproduces the frozen
PSNR to 1e-9; (2) the fourteen v2 specialists on this device reproduce the frozen PSNR of three
synthetic cells and of one clean-JPEG domain to within 0.01 dB.
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NF = HERE.parent.parent
# paths default to the Mac layout; run.sbatch overrides them on the cluster
SUB = Path(os.environ.get("JPEG_SPEC_BUNDLE", NF))
IMAGENETTE = Path(os.environ.get("IMAGENETTE_ROOT", NF / "experiments" / "zerotrain_zoo" / "data" / "imagenette"))
SPEC_WEIGHTS = Path(os.environ.get("SPECIALISTS", NF / "experiments" / "specialists_v2" / "results" / "weights"))
RES = HERE / "results"
# JPEG_VARIANT=all scores M_jpeg_v2.pt (five qualities); =low scores M_jpeg_low_v2.pt (q30, q10)
VARIANT = os.environ.get("JPEG_VARIANT", "all")
SUFFIX = "" if VARIANT == "all" else f"_{VARIANT}"
MJPEG = RES / f"M_jpeg{SUFFIX}_v2.pt"
SCORES = RES / f"m_jpeg{SUFFIX}_scores.npz"
# JPEG_VARIANT=fbcnn scores the public FBCNN colour model (Jiang, Zhang, Timofte, ICCV 2021;
# github.com/jiaxi-jiang/FBCNN, release v1.0 fbcnn_color.pth, sha256 8b0e4ef2...87e8, Apache-2.0),
# blind over the quality factor, in place of the UNet specialist; FBCNN_REPO points at the clone.
JNAME = "FBCNN" if VARIANT == "fbcnn" else "M_jpeg"
FBCNN_SHA256 = "8b0e4ef23d59cf7ac934a342cb31a17619e4fa4a0b3374a9d78c5174312387e8"


def load_fbcnn(dev):
    import hashlib, importlib.util, torch
    repo = Path(os.environ["FBCNN_REPO"]).expanduser()
    w = repo / "model_zoo" / "fbcnn_color.pth"
    h = hashlib.sha256(w.read_bytes()).hexdigest()
    if h != FBCNN_SHA256:
        raise SystemExit(f"fbcnn_color.pth sha256 {h} != {FBCNN_SHA256}")
    spec = importlib.util.spec_from_file_location("network_fbcnn", repo / "models" / "network_fbcnn.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    net = mod.FBCNN(in_nc=3, out_nc=3, nc=[64, 128, 256, 512], nb=4, act_mode="R")
    net.load_state_dict(torch.load(str(w), map_location="cpu", weights_only=True), strict=True)

    class Blind(torch.nn.Module):                 # (image, predicted 1-QF) -> image; QF left blind
        def __init__(self, n):
            super().__init__(); self.n = n

        def forward(self, x):
            return self.n(x)[0]
    return Blind(net).eval().to(dev)


LOW = [3, 4]                                     # indices of q30 and q10 in JCL.QUALITIES (asserted below)
sys.path.insert(0, str(SUB / "tools"))
os.chdir(SUB)                                    # jpeg_conditions resolves the bundle root from the cwd
import jpeg_conditions as J                     # noqa: E402  sets cwd to repository root and sys.path
import jpeg_clean as JCL                         # noqa: E402
import jpeg_covering as JC                       # noqa: E402
import specialists_new_conditions as SN          # noqa: E402
import loaders as L                              # noqa: E402
import stats as S                                # noqa: E402
import d13_final                                 # noqa: E402

log = J.log
NC, Q = JCL.NC, JCL.QUALITIES
assert [Q[k] for k in LOW] == [30, 10]


# ------------------------------------------------------------------ scoring
def score(a):
    import torch, rgbnoise, munet
    dev = torch.device(a.device)
    log(f"torch {torch.__version__}, device {dev}")
    D = L.load_discrete(); conds = list(D["conds"])
    imgs = {di: J.load_domain(str(IMAGENETTE), d) for di, d in enumerate(D["domains"])}
    g = np.load(JCL.OUT, allow_pickle=True); JCL._check(g, D)

    # gate 1: the clean-JPEG cells rebuilt here are the frozen ones
    ref = np.asarray(g["P"], float)[..., [str(x) for x in g["names"]].index(SN.CHECK_CANDIDATE)]
    check = J._zoo()[SN.CHECK_CANDIDATE]; worst = 0.0
    for di in imgs:
        for k, q in enumerate(Q):
            for ii, im in enumerate(imgs[di]):
                y = JCL.corrupt(im, q)
                worst = max(worst, abs(J.psnr(im, np.stack([check(y[..., c]) for c in range(3)], -1)) - ref[di, k, ii]))
    if worst > 1e-9:
        raise SystemExit(f"input gate failed: max |dPSNR| {worst:.3e}")
    log(f"input gate passed: max |dPSNR| {worst:.1e}")

    def frozen_cells(di, ci):
        return np.stack([rgbnoise.apply_rgb(im, conds[ci], np.random.default_rng(J.seed_of(di, ci, ii)))
                         for ii, im in enumerate(imgs[di])])

    # gate 2: the fourteen specialists on this device reproduce the frozen numbers
    spec_names = list(D["P"]["specialists_14"][1])
    models = SN.load_models(str(SPEC_WEIGHTS), dev, spec_names)
    worst = 0.0
    for di, cname in SN.NET_GATE:
        ci = conds.index(cname)
        Ps = SN.score_all(models, imgs[di], frozen_cells(di, ci), dev, a.batch)
        worst = max(worst, float(np.abs(Ps - D["P"]["specialists_14"][0][di, ci]).max()))
    s = np.load(JCL.SPEC_OUT, allow_pickle=True); sn = [str(x) for x in s["names"]]
    Pjs = np.asarray(s["P"], float)[..., [sn.index(n) for n in spec_names]]
    for k, q in enumerate(Q):
        y = np.stack([JCL.corrupt(im, q) for im in imgs[0]])
        worst = max(worst, float(np.abs(SN.score_all(models, imgs[0], y, dev, a.batch) - Pjs[0, k]).max()))
    if worst > SN.NET_TOL:
        raise SystemExit(f"specialist gate failed: max |dPSNR| {worst:.4f} dB > {SN.NET_TOL}")
    log(f"specialist gate passed: max |dPSNR| {worst:.2e} dB")
    del models

    if VARIANT == "fbcnn":
        m = load_fbcnn(dev); log("FBCNN colour model loaded (sha256 checked)")
    else:
        m, meta = munet.load(str(MJPEG), dev); m.eval()
        log(f"M_jpeg: val {torch.load(str(MJPEG), map_location='cpu')['val_psnr']:.3f} dB")
    nd = len(imgs)
    Pf = np.empty((nd, len(conds), J.N_IMG)); Pj = np.empty((nd, NC, J.N_IMG))
    for di, dname in enumerate(D["domains"]):
        t0 = time.time()
        for ci in range(len(conds)):
            Pf[di, ci] = SN.score_all([m], imgs[di], frozen_cells(di, ci), dev, a.batch)[:, 0]
        for k, q in enumerate(Q):
            y = np.stack([JCL.corrupt(im, q) for im in imgs[di]])
            Pj[di, k] = SN.score_all([m], imgs[di], y, dev, a.batch)[:, 0]
        log(f"{dname} scored in {(time.time() - t0) / 60:.1f} min")
    if not (np.isfinite(Pf).all() and np.isfinite(Pj).all()):
        raise SystemExit("non-finite PSNR")
    np.savez_compressed(SCORES, P_frozen=Pf, P_jpeg=Pj, conditions=np.array(conds),
                        jpeg_conditions=np.array(JCL.NAMES), domains=np.array(D["domains"]),
                        device=str(dev), torch=torch.__version__)
    log(f"wrote {SCORES}")


# ------------------------------------------------------------------ analysis
def bank(D, pool, td, Pj, Zj, covered, per_quality=False):
    P = D["P"][pool][0]
    tr = [d for d in range(P.shape[0]) if d != td]
    A = D["Z"][tr][:, D["lib"]]
    R = [A.transpose(1, 0, 2, 3).reshape(-1, A.shape[-1])]
    lib_names = [str(D["conds"][c]) for c in D["lib"]]
    lab = [np.repeat(np.array(lib_names, dtype=object), len(tr) * A.shape[2])]
    perf = P[tr][:, D["lib"]].mean(axis=(0, 2))
    table = {n: int(perf[i].argmax()) for i, n in enumerate(lib_names)}
    if covered and per_quality:                  # one label per quality, each with its own best candidate
        for k in covered:
            R.append(Zj[tr][:, k].reshape(-1, Zj.shape[-1]))
            lab.append(np.full(len(tr) * Zj.shape[2], f"jpeg{Q[k]}", dtype=object))
            table[f"jpeg{Q[k]}"] = int(Pj[tr][:, k].mean(axis=(0, 1)).argmax())
    elif covered:
        R.append(Zj[tr][:, covered].transpose(1, 0, 2, 3).reshape(-1, Zj.shape[-1]))
        lab.append(np.full(len(tr) * len(covered) * Zj.shape[2], "JPEG", dtype=object))
        table["JPEG"] = int(Pj[tr][:, covered].mean(axis=(0, 1, 2)).argmax())
    return np.concatenate(R), np.concatenate(lab), table


def route_jpeg(D, pool, Pj, Zj, protocol):
    """Per held-out domain and quality: routed / fixed / oracle PSNR, retrieved label, chosen column."""
    nd, _, ni, _ = Pj.shape
    allk = list(range(NC))
    splits = {"synthetic only": [(allk, [])], "all covered": [(allk, allk)],
              "q30+q10 covered": [(allk, LOW)],
              "per-quality labels": [(allk, allk)],
              "quality out": [([k], [x for x in allk if x != k]) for k in allk]}[protocol]
    out = {k: np.empty((nd, NC, ni)) for k in ("routed", "fixed", "fixed_informed", "oracle")}
    out["hit"] = np.zeros((nd, NC, ni), bool); out["choice"] = np.empty((nd, NC, ni), int)
    tables = []
    for qk, covered in splits:
        for td in range(nd):
            R, lab, table = bank(D, pool, td, Pj, Zj, covered, per_quality=protocol == "per-quality labels")
            f = L.fold(D, pool, td)
            ch, got = JC.route(Zj[td, qk].reshape(-1, Zj.shape[-1]), R, lab, table)
            ch = ch.reshape(len(qk), ni); Pq = Pj[td, qk]
            out["routed"][td, qk] = np.take_along_axis(Pq, ch[..., None], -1)[..., 0]
            out["fixed"][td, qk] = Pq[..., f["fixed"]]; out["oracle"][td, qk] = Pq.max(-1)
            # informed fixed: the single best candidate over the same references the bank holds
            # (the 3780 synthetic calibration cells plus the covered JPEG cells, all weighted equally)
            Pc = D["P"][pool][0]; tr = [d for d in range(nd) if d != td]
            cells = [Pc[tr][:, D["lib"]].reshape(-1, Pc.shape[-1])]
            if covered:
                cells.append(Pj[tr][:, covered].reshape(-1, Pj.shape[-1]))
            out["fixed_informed"][td, qk] = Pq[..., int(np.concatenate(cells).mean(0).argmax())]
            isj = np.array([str(g).lower().startswith("jpeg") for g in got])
            right = np.array([str(g) == f"jpeg{Q[k]}" for g, k in zip(got, np.repeat(qk, ni))])
            out["hit"][td, qk] = isj.reshape(len(qk), ni); out["choice"][td, qk] = ch
            out.setdefault("right_quality", np.zeros((nd, NC, ni), bool))[td, qk] = right.reshape(len(qk), ni)
            out.setdefault("tables", []).append({k: v for k, v in table.items() if k.lower().startswith("jpeg")})
            tables.append(table.get("JPEG", -1))
    out["jpeg_table"] = tables
    return out


def control(D, pool, cover, per_quality=False):
    """Frozen held-out cells (26 withheld and 14 calibration) routed without and with JPEG references."""
    P = D["P"][pool][0]; nd, ni = P.shape[0], P.shape[2]
    res = {}
    for name, idx in (("withheld_26", D["novel"]), ("calibration_14", D["lib"])):
        r = {a: np.empty((nd, len(idx), ni)) for a in ("synthetic", "covered")}
        fixed = np.empty((nd, len(idx), ni)); capt = np.zeros((nd, len(idx), ni), bool)
        for td in range(nd):
            f = L.fold(D, pool, td); Pq = P[td][idx]; fixed[td] = Pq[..., f["fixed"]]
            Qz = D["Z"][td, idx].reshape(-1, D["Z"].shape[-1])
            for a, cov in (("synthetic", []), ("covered", cover)):
                R, lab, table = bank(D, pool, td, POOL_JPEG[pool], ZJ, cov, per_quality and bool(cov))
                ch, got = JC.route(Qz, R, lab, table)
                if a == "synthetic" and name == "withheld_26" and not np.array_equal(ch, f["hard"]):
                    raise RuntimeError(f"{pool} fold {td}: synthetic bank does not reproduce loaders.fold")
                if a == "covered":
                    capt[td] = np.array([str(g).lower().startswith("jpeg") for g in got]).reshape(len(idx), ni)
                r[a][td] = np.take_along_axis(Pq, ch.reshape(len(idx), ni)[..., None], -1)[..., 0]
        T = lambda x: x.transpose(0, 2, 1)[..., None]
        pt, dr = S.boot(np.concatenate([T(r["synthetic"] - fixed), T(r["covered"] - fixed),
                                        T(r["covered"] - r["synthetic"])], -1))
        lo, hi = S.ci(dr[:, 2])
        res[name] = dict(gain_synthetic=float(pt[0]), gain_covered=float(pt[1]), change=float(pt[2]),
                         change_lo=lo, change_hi=hi, captured_by_jpeg=float(capt.mean()),
                         capture_cost_db=float((r["covered"] - r["synthetic"])[capt].mean()) if capt.any() else 0.0)
    return res


POOL_JPEG, ZJ = {}, None


def analyze():
    global ZJ
    import merged_pool as MP, merged_pool_new_conditions as MPN
    D = L.load_discrete()
    g = np.load(JCL.OUT, allow_pickle=True); JCL._check(g, D)
    ZJ = d13_final.z13_from_z17(np.asarray(g["Z17"], float), D["scale"])
    I = np.asarray(g["input_psnr"], float)
    sc = np.load(SCORES, allow_pickle=True)
    if [str(x) for x in sc["conditions"]] != list(D["conds"]):
        raise RuntimeError("M_jpeg scores indexed on a different condition order")
    mf, mj = np.asarray(sc["P_frozen"], float)[..., None], np.asarray(sc["P_jpeg"], float)[..., None]

    Pn = {p: JCL.pool_tensor(D, p, g) for p in JCL.POOLS}
    Pu, un = MP.build_union(D)
    Pn["union_36"] = MPN.union_new(D, Pn, un)
    sp, sn = D["P"]["specialists_14"]
    P = {**D["P"], "union_36": (Pu, un),
         "specialists_15": (np.concatenate([sp, mf], -1), sn + [JNAME]),
         "union_37": (np.concatenate([Pu, mf], -1), un + [JNAME])}
    D = dict(D, P=P)
    POOL_JPEG.update({"specialists_14": Pn["specialists_14"], "union_36": Pn["union_36"],
                      "specialists_15": np.concatenate([Pn["specialists_14"], mj], -1),
                      "union_37": np.concatenate([Pn["union_36"], mj], -1)})

    rows, qrows, crows = [], [], []
    for base, new in (("specialists_14", "specialists_15"), ("union_36", "union_37")):
        names_new = P[new][1]; jcol = names_new.index(JNAME)
        for prot in ("synthetic only", "all covered", "q30+q10 covered", "per-quality labels", "quality out"):
            o = route_jpeg(D, base, POOL_JPEG[base], ZJ, prot)
            n = route_jpeg(D, new, POOL_JPEG[new], ZJ, prot)
            T = lambda x: x.transpose(0, 2, 1)[..., None]
            pt, dr = S.boot(np.concatenate([T(n["routed"] - n["fixed"]), T(n["routed"] - o["routed"]),
                                            T(n["oracle"] - n["fixed"]), T(n["routed"] - I),
                                            T(n["routed"] - n["fixed_informed"])], -1))
            ci = lambda c: S.ci(dr[:, c])
            mj_is_oracle = (POOL_JPEG[new].argmax(-1) == jcol)
            row = dict(pool=new, protocol=prot,
                       retrieves_jpeg=float(n["hit"].mean()), chooses_m_jpeg=float((n["choice"] == jcol).mean()),
                       jpeg_label_maps_to=" / ".join(sorted({names_new[t] for t in n["jpeg_table"] if t >= 0})) or "-",
                       m_jpeg_is_oracle=float(mj_is_oracle.mean()),
                       input=float(I.mean()), fixed=float(n["fixed"].mean()), routed_without=float(o["routed"].mean()),
                       routed=float(n["routed"].mean()), oracle=float(n["oracle"].mean()),
                       gain=float(pt[0]), gain_lo=ci(0)[0], gain_hi=ci(0)[1],
                       added_value=float(pt[1]), added_lo=ci(1)[0], added_hi=ci(1)[1],
                       fixed_informed=float(n["fixed_informed"].mean()),
                       gain_informed=float(pt[4]), gain_informed_lo=ci(4)[0], gain_informed_hi=ci(4)[1],
                       oracle_gap=float(pt[2]), routed_vs_input=float(pt[3]),
                       rv_input_lo=ci(3)[0], rv_input_hi=ci(3)[1])
            rows.append(row)
            log(f"{new:15s} {prot:14s} JPEG ref {row['retrieves_jpeg']:.2f}  M_jpeg chosen {row['chooses_m_jpeg']:.2f} "
                f"(label->{row['jpeg_label_maps_to']}) | routed {row['routed']:.2f} (without M_jpeg {row['routed_without']:.2f}, "
                f"fixed {row['fixed']:.2f}, informed fixed {row['fixed_informed']:.2f}, oracle {row['oracle']:.2f}, "
                f"input {row['input']:.2f}) | vs informed {pt[4]:+.3f} [{ci(4)[0]:+.3f}, {ci(4)[1]:+.3f}] | "
                f"added {pt[1]:+.3f} [{ci(1)[0]:+.3f}, {ci(1)[1]:+.3f}]")
            for k, q in enumerate(Q):
                lt = [names_new[t[f"jpeg{q}"]] for t in n["tables"] if f"jpeg{q}" in t]
                qrows.append(dict(pool=new, protocol=prot, quality=q, retrieves_jpeg=float(n["hit"][:, k].mean()),
                                  right_quality=float(n["right_quality"][:, k].mean()),
                                  own_label_maps_to=" / ".join(sorted(set(lt))) or "-",
                                  chooses_m_jpeg=float((n["choice"][:, k] == jcol).mean()),
                                  m_jpeg_is_oracle=float(mj_is_oracle[:, k].mean()),
                                  input=float(I[:, k].mean()), m_jpeg=float(POOL_JPEG[new][:, k, :, jcol].mean()),
                                  routed_without=float(o["routed"][:, k].mean()), routed=float(n["routed"][:, k].mean()),
                                  fixed_informed=float(n["fixed_informed"][:, k].mean()),
                                  oracle=float(n["oracle"][:, k].mean())))
        for pool in (base, new):
          for cname, cover, pq in (("all covered", list(range(NC)), False), ("q30+q10 covered", LOW, False),
                                   ("per-quality labels", list(range(NC)), True)):
            c = control(D, pool, cover, pq)
            for name, v in c.items():
                crows.append(dict(pool=pool, cover=cname, queries=name, **v))
                log(f"{pool:15s} {cname:15s} control {name:14s} gain {v['gain_synthetic']:+.3f} -> {v['gain_covered']:+.3f} "
                    f"change {v['change']:+.4f} [{v['change_lo']:+.4f}, {v['change_hi']:+.4f}] "
                    f"captured {v['captured_by_jpeg']:.3f} (cost when captured {v['capture_cost_db']:+.2f} dB)")
    RES.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / f"routing{SUFFIX}.csv", index=False)
    pd.DataFrame(qrows).to_csv(RES / f"routing_by_quality{SUFFIX}.csv", index=False)
    pd.DataFrame(crows).to_csv(RES / f"controls{SUFFIX}.csv", index=False)
    log(f"wrote {RES}/routing.csv, routing_by_quality.csv, controls.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--device", default="cuda"); s.add_argument("--batch", type=int, default=30)
    sub.add_parser("analyze")
    a = ap.parse_args()
    score(a) if a.cmd == "score" else analyze()
