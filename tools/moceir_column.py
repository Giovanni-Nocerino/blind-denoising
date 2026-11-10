"""MoCE-IR (Zamfir et al., CVPR 2025) as a fixed all-in-one baseline and as one more candidate column.

    python tools/moceir_column.py score --weights <state.pt> --imagenette <root> --cbsd68 <dir> [--device cuda]
    python tools/moceir_column.py score ... --check-only        # the gates, no scoring
    python tools/moceir_column.py analyze

POST-FREEZE ANALYSIS, declared as such. Written on 7 November 2026, in answer to reviewer eBVG
(Q3), who named MoCE-IR among recent degradation-aware expert-selection methods. MoCE-IR routes
between sub-blocks inside one network trained end to end on its degradations; it does not select
among frozen denoisers. It therefore enters in the two roles that make sense next to a fixed pool of
frozen candidates:

    (a) fixed baseline   one all-in-one model applied to every image, against each pool's routing;
    (b) candidate        one more column in the General-purpose, Hybrid and union pools, routed by
                         the unchanged procedure (loaders.fold: condition -> best-candidate table
                         and calibration-fixed candidate from the 14 calibration conditions).

Both are evaluated on the 26 held-out frozen conditions and on the held-out JPEG (9) and
Poisson-Gaussian (6) conditions of tools/jpeg_conditions.py and tools/poisson_gaussian_conditions.py.

MODEL. The public MoCE-IR checkpoint, heavy configuration (25.35M parameters), all-in-one with three
degradations (AIO-3: Gaussian noise sigma 15/25/50 on BSD400+WED, Rain100L, SOTS). The model code is
the authors' repository (github.com/eduardzamfir/MoCE-IR, commit 94203ce); point MOCEIR_SRC at its
src/ folder. --weights is the state_dict of the `net` submodule of the released Lightning
checkpoint (last.ckpt, sha256 d36ffb2b...e0), re-saved with torch.save so that it loads with
weights_only=True (sha256 cbdb7780...47286). Neither is redistributed. Construction follows
src/options.moce_ir and src/test.PLTestModel; fvcore is imported by the model module only to count
FLOPs and is stubbed.

Inference: float32 RGB in [0, 1], NCHW, one image per forward pass, output clamped to [0, 1] and
times 255, PSNR in float64 against the clean 256 x 256 crop, as for every other candidate. The
router adds Gaussian noise to its logits also at inference (RoutingFunction.forward), so the output
is stochastic; the torch generator is reseeded before every image from (suite, domain, condition,
image), so every number is reproducible on the same hardware.

GATES run before anything is scored; the run stops if any fails:

    reproduction  CBSD68 (68 images, cropped to a multiple of 16) with Gaussian noise of sigma 15,
                  25 and 50 drawn as the authors' src/test.py draws it (np.random.seed(0) and
                  torch seed 0 once, uint8 clipping, the three levels in that order): the mean PSNR
                  must be within 0.05 dB of their Table 1 (34.11, 31.45, 28.18). This also
                  identifies the checkpoint as AIO-3 (their AIO-5 model reports 31.34 at sigma 25).
    inputs        the frozen cells (40 conditions) are rebuilt with rgbnoise.apply_rgb and the seed
                  of src/run_all and denoised by gauss_s1.2; the PSNR must equal the frozen
                  Classical tensor to 1e-6 dB. The JPEG and Poisson-Gaussian cells are rebuilt with
                  the corrupt() of their scripts and checked against the generated tensors to 1e-9.

Resumable: one file per (suite, domain) under experiments/moceir/cache. Writes
experiments/moceir/moceir_{frozen,jpeg,pg}.npz (score) and csv/moceir_column.csv,
csv/moceir_column_conditions.csv with tables/*.tex (analyze). Statistics: cell mean, stats.boot
(5000 draws, seed 20260915), paired within each suite.
"""
from __future__ import annotations

import argparse, glob, os, sys, time, types
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpeg_conditions as J                                    # sets the working directory and paths
import specialists_new_conditions as SN
import merged_pool as MP
import merged_pool_new_conditions as MPN

import loaders as L
import stats as S
import d13_final

NAME = "S_MoCE_IR"
SUITE_ID = {"frozen": 0, "jpeg": 1, "pg": 2}
OUT_DIR = os.path.join(J.FINAL, "experiments", "moceir")
CACHE = os.path.join(OUT_DIR, "cache")
OUT = {k: os.path.join(OUT_DIR, f"moceir_{k}.npz") for k in SUITE_ID}
TABLE1 = {15: 34.11, 25: 31.45, 50: 28.18}                       # MoCE-IR, AIO-3, CBSD68, Table 1
REPRO_TOL = 0.05
FROZEN_TOL = 1e-6
CHECK = "gauss_s1.2"
PUBLISHED_GAIN = {"classical_11": 1.3634517756881428, "specialists_14": 1.5772829581195444,
                  "sota_8": 0.14239858933676872, "mixed_best_18": 0.9857558722818381,
                  "union_36": 1.2017359941194066}
BASE_POOLS = ("classical_11", "specialists_14", "sota_8", "mixed_best_18", "union_36")
AUGMENTED = ("sota_8", "mixed_best_18", "union_36")
LABEL = dict(L.POOL_LABEL, union_36="Union (36)")


# ------------------------------------------------------------------ model
def build(weights, dev):
    import torch
    src = os.environ.get("MOCEIR_SRC")
    if not src or not os.path.isfile(os.path.join(src, "net", "moce_ir.py")):
        raise SystemExit("set MOCEIR_SRC to the src/ folder of the MoCE-IR repository")
    fv, fvn = types.ModuleType("fvcore"), types.ModuleType("fvcore.nn")
    fvn.FlopCountAnalysis = fvn.flop_count_table = None
    sys.modules.setdefault("fvcore", fv); sys.modules.setdefault("fvcore.nn", fvn)
    if src not in sys.path:
        sys.path.append(src)
    from net.moce_ir import MoCEIR
    net = MoCEIR(dim=48, num_blocks=[4, 6, 6, 8], num_dec_blocks=[2, 4, 4], levels=4, heads=[1, 2, 4, 8],
                 num_refinement_blocks=4, topk=1, num_experts=4, rank=2, with_complexity=False,
                 depth_type="constant", stage_depth=[1, 1, 1], rank_type="spread", complexity_scale="max")
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return net.to(dev).eval()


def run(net, x01, dev, seed):
    """x01: HxWx3 float in [0, 1] -> HxWx3 float in [0, 1]."""
    import torch
    torch.manual_seed(int(seed))
    t = torch.as_tensor(np.ascontiguousarray(x01, dtype=np.float32)).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        o = net(t)
    if isinstance(o, (list, tuple)):
        o = o[0]
    return o.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)


def seed_of(key, di, k, ii):
    return np.random.SeedSequence([SUITE_ID[key], di, k, ii]).generate_state(1)[0]


def denoise255(net, y, dev, seed):
    return np.clip(run(net, np.asarray(y, float) / 255.0, dev, seed) * 255.0, 0, 255)


# ------------------------------------------------------------------ gates
def reproduction_gate(net, cbsd68, dev):
    import torch
    from PIL import Image
    files = sorted(glob.glob(os.path.join(cbsd68, "*.png")))
    if len(files) != 68:
        raise SystemExit(f"{cbsd68}: expected 68 png files, found {len(files)}")
    np.random.seed(0); torch.manual_seed(0)                    # once, as src/test.main
    out = {}
    for sigma in (15, 25, 50):
        v = []
        for f in files:
            hr = np.array(Image.open(f).convert("RGB"))
            h, w = hr.shape[:2]; ch, cw = h % 16, w % 16       # utils.image_utils.crop_img, base 16
            hr = hr[ch // 2:h - ch + ch // 2, cw // 2:w - cw + cw // 2]
            lr = np.clip(hr + np.random.randn(*hr.shape) * sigma, 0, 255).astype(np.uint8)
            t = torch.as_tensor(lr.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(dev)
            with torch.no_grad():
                o = net(t)
            o = (o[0] if isinstance(o, (list, tuple)) else o).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
            e = np.mean((hr.astype(np.float64) / 255.0 - o.astype(np.float64)) ** 2)
            v.append(10 * np.log10(1.0 / e))
        out[sigma] = float(np.mean(v))
    J.log("reproduction gate, CBSD68 mean PSNR: " + ", ".join(
        f"sigma {s}: {out[s]:.3f} (paper {TABLE1[s]:.2f})" for s in out))
    bad = {s: out[s] - TABLE1[s] for s in out if abs(out[s] - TABLE1[s]) > REPRO_TOL}
    if bad:
        raise SystemExit(f"reproduction gate failed (tol {REPRO_TOL} dB): {bad}")
    return out


def input_gates(D, imgs, suites):
    import rgbnoise
    check = J._zoo()[CHECK]
    conds = list(D["conds"])
    for key in suites:
        worst = 0.0
        if key == "frozen":
            P, names = D["P"]["classical_11"]
            ref = P[..., list(names).index(CHECK)]
            for di in imgs:
                for ci, cname in enumerate(conds):
                    for ii, im in enumerate(imgs[di]):
                        y = rgbnoise.apply_rgb(im, cname, np.random.default_rng(J.seed_of(di, ci, ii)))
                        v = J.psnr(im, np.stack([check(y[..., c]) for c in range(3)], -1))
                        worst = max(worst, abs(v - ref[di, ci, ii]))
            tol = FROZEN_TOL
        else:
            s = SN.SUITES[key]
            g = np.load(s["gen"], allow_pickle=True)
            ref = np.asarray(g["P"], float)[..., [str(x) for x in g["names"]].index(CHECK)]
            for di in imgs:
                for k, (base, p) in enumerate(s["conditions"]):
                    ci = conds.index(base)
                    for ii, im in enumerate(imgs[di]):
                        y = s["mod"].corrupt(im, di, ci, ii, p)
                        v = J.psnr(im, np.stack([check(y[..., c]) for c in range(3)], -1))
                        worst = max(worst, abs(v - ref[di, k, ii]))
            tol = 1e-9
        if worst > tol:
            raise SystemExit(f"input gate failed on {key}: max |dPSNR| {worst:.3e} > {tol}")
        J.log(f"input gate passed on {key}: max |dPSNR| {worst:.1e}")


# ------------------------------------------------------------------ scoring
def cells(D, key):
    """[(condition label, builder(im, di, ii) -> noisy)] for one suite."""
    import rgbnoise
    conds = list(D["conds"])
    if key == "frozen":
        return [(c, (lambda im, di, ii, ci=ci, c=c:
                     rgbnoise.apply_rgb(im, c, np.random.default_rng(J.seed_of(di, ci, ii)))))
                for ci, c in enumerate(conds)]
    s = SN.SUITES[key]
    return [(n, (lambda im, di, ii, base=base, p=p, s=s: s["mod"].corrupt(im, di, conds.index(base), ii, p)))
            for n, (base, p) in zip(s["names"], s["conditions"])]


def score(a):
    import torch
    J.log(f"torch {torch.__version__}, device {a.device}")
    D = L.load_discrete()
    suites = [s.strip() for s in a.suites.split(",")]
    net = build(a.weights, a.device)
    J.log(f"{NAME} built: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M parameters")
    repro = reproduction_gate(net, a.cbsd68, a.device)
    imgs = {di: J.load_domain(a.imagenette, d) for di, d in enumerate(D["domains"])}
    input_gates(D, imgs, suites)
    if a.check_only:
        return

    os.makedirs(CACHE, exist_ok=True)
    for key in suites:
        cl = cells(D, key); names = [c for c, _ in cl]
        P = np.empty((len(imgs), len(cl), J.N_IMG))
        for di, dname in enumerate(D["domains"]):
            cp = os.path.join(CACHE, f"{key}_{dname}.npz")
            if os.path.exists(cp):
                c = np.load(cp, allow_pickle=True)
                if [str(x) for x in c["conditions"]] == names and c["P"].shape == P.shape[1:] and np.isfinite(c["P"]).all():
                    P[di] = c["P"]; J.log(f"{key}: {dname} cached"); continue
                raise SystemExit(f"{cp} is inconsistent; move it away deliberately before resuming")
            t0 = time.time()
            for k, (_, make) in enumerate(cl):
                for ii, im in enumerate(imgs[di]):
                    P[di, k, ii] = J.psnr(im, denoise255(net, make(im, di, ii), a.device, seed_of(key, di, k, ii)))
            tmp = cp.replace(".npz", ".tmp.npz")
            np.savez_compressed(tmp, P=P[di], conditions=np.array(names))
            os.replace(tmp, cp)
            J.log(f"{key}: {dname} done in {(time.time() - t0) / 60:.1f} min, mean {P[di].mean():.2f} dB")
        tmp = OUT[key].replace(".npz", ".tmp.npz")
        np.savez_compressed(tmp, P=P, conditions=np.array(names), domains=np.array(D["domains"]),
                            torch=torch.__version__, device=a.device,
                            cbsd68=np.array([repro[s] for s in (15, 25, 50)]))
        os.replace(tmp, OUT[key])
        J.log(f"wrote {os.path.relpath(OUT[key], J.FINAL)}  P {P.shape}")


# ------------------------------------------------------------------ analysis
def load_scores(D, key, names):
    z = np.load(OUT[key], allow_pickle=True)
    if [str(x) for x in z["conditions"]] != list(names) or [str(x) for x in z["domains"]] != list(D["domains"]):
        raise RuntimeError(f"{OUT[key]} is indexed differently from the {key} cells")
    return np.asarray(z["P"], float)                                    # (dom, cond, img)


def frozen_pools(D, Pm):
    pools = {tb: (D["P"][tb][0], list(D["P"][tb][1])) for tb in BASE_POOLS if tb != "union_36"}
    Pu, un = MP.build_union(D)
    pools["union_36"] = (Pu, list(un))
    for tb in AUGMENTED:
        P, n = pools[tb]
        pools[tb + "+moce"] = (np.concatenate([P, Pm[..., None]], -1), n + [NAME])
    return pools


def route_frozen(DD, tb):
    """(fixed, routed, oracle, choice, fixed name) on the 26 held-out conditions, (dom, cond, img)."""
    nd, ni, nc = DD["Z"].shape[0], DD["Z"].shape[2], len(DD["novel"])
    fixed = np.empty((nd, nc, ni)); routed = np.empty_like(fixed); oracle = np.empty_like(fixed)
    ch = np.empty((nd, nc, ni), int); names = set()
    for td in range(nd):
        f = L.fold(DD, tb, td)
        Pq = f["Pq"].reshape(nc, ni, -1); h = f["hard"].reshape(nc, ni)
        fixed[td] = Pq[..., f["fixed"]]; routed[td] = np.take_along_axis(Pq, h[..., None], -1)[..., 0]
        oracle[td] = Pq.max(-1); ch[td] = h; names.add(f["fixed_name"])
    return fixed, routed, oracle, ch, " ".join(sorted(names))


def suite_rows(suite, order, res, moce, pools, published):
    """One bootstrap over all arms of a suite: per pool fixed / routed / oracle, plus MoCE-IR fixed."""
    arms = [moce] + [a for tb in order for a in res[tb][:3]]
    A = np.stack([x.transpose(0, 2, 1) for x in arms], -1)               # (dom, img, cond, arms)
    pt, dr = S.boot(A)
    idx = {tb: 1 + 3 * i for i, tb in enumerate(order)}
    rows = []
    for tb in order:
        k = idx[tb]; base = tb.replace("+moce", "")
        gain = pt[k + 1] - pt[k]
        if tb in published and abs(gain - published[tb]) > 1e-9:
            raise RuntimeError(f"{suite} {tb}: gain {gain:.9f}, published {published[tb]:.9f}")
        names = pools[tb][1]; ch = res[tb][3]
        row = dict(suite=suite, pool=tb, pool_label=LABEL[base] + (" + MoCE-IR" if tb != base else ""),
                   n_candidates=len(names), fixed_candidate=res[tb][4],
                   fixed=pt[k], routed=pt[k + 1], oracle=pt[k + 2], gain=gain,
                   lo=S.ci(dr[:, k + 1] - dr[:, k])[0], hi=S.ci(dr[:, k + 1] - dr[:, k])[1],
                   moce_fixed=pt[0], routed_vs_moce=pt[k + 1] - pt[0],
                   routed_vs_moce_lo=S.ci(dr[:, k + 1] - dr[:, 0])[0],
                   routed_vs_moce_hi=S.ci(dr[:, k + 1] - dr[:, 0])[1],
                   moce_chosen=float((np.array(names)[ch] == NAME).mean()) if NAME in names else np.nan)
        if tb != base:
            b = idx[base]
            d = dr[:, k + 1] - dr[:, b + 1]; o = dr[:, k + 2] - dr[:, b + 2]
            row.update(routed_vs_base=pt[k + 1] - pt[b + 1], routed_vs_base_lo=S.ci(d)[0],
                       routed_vs_base_hi=S.ci(d)[1], oracle_vs_base=pt[k + 2] - pt[b + 2],
                       oracle_vs_base_lo=S.ci(o)[0], oracle_vs_base_hi=S.ci(o)[1])
        rows.append(row)
        J.log(f"{suite:6s} {row['pool_label']:28s} K={len(names):2d} fixed {row['fixed']:.2f} ({res[tb][4]}) "
              f"routed {row['routed']:.2f} gain {gain:+.3f} [{row['lo']:+.3f}, {row['hi']:+.3f}]  "
              f"vs MoCE fixed {row['routed_vs_moce']:+.3f} [{row['routed_vs_moce_lo']:+.3f}, {row['routed_vs_moce_hi']:+.3f}]"
              + (f"  vs base {row['routed_vs_base']:+.3f} [{row['routed_vs_base_lo']:+.3f}, {row['routed_vs_base_hi']:+.3f}]"
                 f"  MoCE chosen {row['moce_chosen']:.2f}" if tb != base else ""))
    return rows


def condition_rows(suite, cond_names, moce, union, union_names):
    """Per condition: MoCE-IR fixed, the union's best single candidate on that condition, and MoCE-IR's rank."""
    out = []
    for c, cn in enumerate(cond_names):
        m = moce[:, c].mean(); u = union[:, c].mean(axis=(0, 1))
        out.append(dict(suite=suite, condition=cn, moce=m, scunet=u[union_names.index("S_SCUNet_real")],
                        best_candidate=union_names[int(u.argmax())], best=u.max(),
                        moce_rank=int((u > m).sum()) + 1, n_candidates=len(union_names) + 1))
    return out


def analyze():
    D = L.load_discrete()
    conds = list(D["conds"])
    Pm = load_scores(D, "frozen", conds)
    pools = frozen_pools(D, Pm)
    DD = dict(D, P=pools)
    order = [x for tb in BASE_POOLS for x in ([tb, tb + "+moce"] if tb in AUGMENTED else [tb])]
    res = {tb: route_frozen(DD, tb) for tb in order}
    novel = np.asarray(D["novel"])
    rows = suite_rows("frozen (26)", order, res, Pm[:, novel], pools, PUBLISHED_GAIN)
    crow = condition_rows("frozen (26)", [conds[i] for i in novel], Pm[:, novel],
                          pools["union_36"][0][:, novel], pools["union_36"][1])

    for key in ("jpeg", "pg"):
        s = SN.SUITES[key]
        Pn = MPN.pool_tensors(D, key)
        Pn["union_36"] = MPN.union_new(D, Pn, pools["union_36"][1])
        Pmk = load_scores(D, key, s["names"])
        for tb in AUGMENTED:
            Pn[tb + "+moce"] = np.concatenate([Pn[tb], Pmk[..., None]], -1)
        Zq = d13_final.z13_from_z17(np.asarray(np.load(s["gen"])["Z17"], float), D["scale"])
        resk = {tb: MPN.route(DD, tb, Zq, Pn[tb]) for tb in order}
        resk = {tb: (f, r, o, ch, fx) for tb, (f, r, o, ch, fx) in resk.items()}
        pub = {}
        for tb in BASE_POOLS:
            if tb == "union_36":
                ref = pd.read_csv(os.path.join(J.FINAL, "csv", "merged_pool_new_conditions.csv"))
                pub[tb] = float(ref.loc[(ref.suite == ("JPEG" if key == "jpeg" else "Poisson-Gaussian"))
                                        & (ref.pool == "union_36"), "gain"].iloc[0])
            else:
                ref = pd.read_csv(os.path.join(J.FINAL, "csv", MPN.CSV_OF[tb].format(base=MPN.BASE[key]) + ".csv"))
                pub[tb] = float(ref.loc[ref.condition.str.startswith("all"), "gain"].iloc[0])
        suite = "JPEG (9)" if key == "jpeg" else "Poisson-Gaussian (6)"
        rows += suite_rows(suite, order, resk, Pmk, pools, pub)
        crow += condition_rows(suite, list(s["names"]), Pmk, Pn["union_36"], pools["union_36"][1])

    S.write(pd.DataFrame(rows), "moceir_column")
    S.write(pd.DataFrame(crow), "moceir_column_conditions")
    J.log("wrote csv/moceir_column.csv, csv/moceir_column_conditions.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score")
    sc.add_argument("--weights", required=True, help="MoCE-IR AIO-3 state_dict saved with torch.save")
    sc.add_argument("--imagenette", required=True, help="root holding the ten ImageNette domain folders")
    sc.add_argument("--cbsd68", required=True, help="folder holding the 68 CBSD68 png files")
    sc.add_argument("--suites", default="frozen,jpeg,pg")
    sc.add_argument("--device", default="cuda")
    sc.add_argument("--check-only", action="store_true")
    sub.add_parser("analyze")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a)
    else:
        analyze()
