#!/usr/bin/env python3
"""One bank for every benchmark: the 60 parametric levels plus covering references, with the flag.

    python cover_ood.py small        # descriptors of the 320 SIDD Small patches (gate on Z17)
    python cover_ood.py run          # every benchmark, bank alone vs covered bank, flag fallback
    TIP=1 EXTRA=gamma,nlf python cover_ood.py run   # dscon + a signal-dependence coordinate (each separately)
    TIP=1 EXTRA=gamma KNN=5 python cover_ood.py run # the same with 5-NN (mean label PSNR over 5 references)
    TIP=1 python cover_ood.py run    # the journal scope (1 December 2026): singles, mixtures, JPEG alone
                                     # at quality 20/10/5 (the paper's Appendix O study, with FBCNN) and
                                     # SIDD; pool 37; bank alone vs calibration references (seen/unseen);
                                     # no noise + JPEG and no Poisson + read, as queries or references

POST-FREEZE (30 November 2026), dscon frozen. Covering as in the paper (tools/jpeg_covering.py,
lib/sidd.py covering): labelled references of the new corruption are appended to the bank, each label
maps to the candidate with the best mean PSNR on its references, the router is otherwise unchanged.

COVERED BANK, labels = what a user can know:
  parametric   60 conditions, bank photographs 31-60                         (as before)
  mixtures     45 pairs, mixture cells                                         label: the pair
  JPEG         noise + JPEG and JPEG alone cells                               label: "jpeg q<Q>" (the
               encoder quality, read from the file's quantisation tables; noise unknown)
  SIDD Small   320 real patches (disjoint from the validation blocks)          label: the ISO band
QUERIES and what each never sees among the references:
  singles      bank cells: own domain, own condition (unseen level)
  mixtures     own domain, own pair (LOPO)
  noise+JPEG, JPEG alone   own domain, own quality (quality out: the stricter protocol)
  Poisson+read own domain (not covered by any label)
  SIDD val     nothing to remove (references are disjoint SIDD Small patches)
Standardisation on the parametric references of the fold; calibration-fixed = best mean PSNR on
those (S_SCUNet_real). Flag: s_out (Ledoit-Wolf Gaussian per label over the fold's references),
threshold = 99th percentile of the parametric bank's own held-out cells; flagged -> fixed.
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

HERE = Path(__file__).resolve().parent
EXP = HERE.parent; SUB = EXP.parent / "submission"
sys.path[:0] = [str(HERE), str(SUB / "lib"), str(SUB / "src"), str(SUB / "tools"), str(EXP / "descriptor")]
import mixture_design as MD                                          # noqa: E402
R = HERE / "results"
T0 = time.time()
def log(m): print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def small():
    import d13_final as Dz, stats_lib as SL, dscon
    from d13_final import NAMES13
    z = np.load(EXP / "sidd_val" / "sidd_small_patches.npz", allow_pickle=True)
    s17 = np.load(SUB / "raw" / "sidd" / "sidd_z17.npz", allow_pickle=True)
    assert [str(x) for x in z["ids"]] == [str(x) for x in s17["ids"]]
    Z13, DS, gap = [], [], 0.0
    for y, ref in zip(z["noisy"].astype(float), s17["Z17"]):
        z17 = Dz.z17(y); gap = max(gap, float(np.abs(z17 - ref).max()))
        z13 = Dz.z13_from_z17(z17[None], "log")[0]; Z13.append(z13)
        DS.append(dscon.from_parts(SL.stats(y), float(z13[list(NAMES13).index("marg_var")])))
    log(f"SIDD Small gate: max |dZ17| {gap:.2e}")
    if gap > 1e-6:
        raise SystemExit("SIDD Small gate failed")
    np.savez(R / "ood_siddsmall_desc.npz", Z13=np.array(Z13), DS=np.array(DS), ids=z["ids"])


def _p36_small(ids):
    c = SUB / "raw" / "sidd" / "small_cache"; h = "07383e83774f"
    v = np.load(SUB / "raw" / "pending" / "sidd_small_v2" / "sidd_small_v2.npz", allow_pickle=True)
    assert [str(x) for x in v["ids"]] == ids
    spec = {str(n): np.asarray(v["P"], float)[:, j] for j, n in enumerate(v["names"])}
    return np.stack([spec[n] if n in spec else np.load(c / f"metrics_{n}_{h}.npz")["psnr"] for n in MD.UNION36], 1)


def assemble():
    """Every cell set: dict(Z13, DS, P, dom (name or ''), label, img, cond, scene)."""
    from route_mixtures import load_bank
    import ood_eval as OE
    sets = {}
    Pb, Zb13, cond, dom = load_bank(MD.UNION36)
    cwd = os.getcwd(); os.chdir(SUB)
    import parametric as PR, sidd as SD, loaders as L
    rows = PR.assemble()[0]; D = L.load_discrete(); Sm = SD.load_small(D, "v2"); os.chdir(cwd)
    img = pd.DataFrame(dict(d=dom, i=[r["image_id"] for r in rows])).groupby("d").i.rank(method="dense").astype(int).values - 1
    sets["singles"] = dict(Z13=np.asarray(Zb13, float), DS=np.load(R / "bank_dscon.npz")["Z"], P=Pb, dom=np.asarray(dom),
                           label=np.asarray(cond), img=img, cond=np.asarray(cond),
                           photo=np.array([r["image_id"] for r in rows]))
    m = pd.DataFrame(MD.load_manifest())
    sets["mixtures"] = dict(Z13=np.load(R / "desc_d13.npz")["Z"], DS=np.load(R / "desc_dscon.npz")["Z"],
                            P=np.load(R / "mixtures_scores36.npz", allow_pickle=True)["P"], dom=m.domain_name.values,
                            label=m.pair.values, img=(m.groupby("domain_name").image_id.rank(method="dense").astype(int) - 1).values,
                            cond=m.pair.values)
    for suite, lab in (("jpeg", "noise+JPEG"), ("jclean", "JPEG alone"), ("pg", "Poisson+read")):
        d = np.load(R / f"ood_{suite}_desc.npz", allow_pickle=True); P = OE._p36_synthetic(suite)
        z = np.load(SUB / OE.SUITES[suite]["files"][0], allow_pickle=True)
        conds = [str(c) for c in z["conditions"]]; doms = [str(x) for x in d["domains"]]
        nd, nc, ni = P.shape[:3]
        di, ci, ii = np.meshgrid(np.arange(nd), np.arange(nc), np.arange(ni), indexing="ij")
        di, ci, ii = di.ravel(), ci.ravel(), ii.ravel()
        q = [c.split("jpeg")[1] for c in conds] if suite != "pg" else conds
        sets[lab] = dict(Z13=d["Z13"].reshape(-1, 13), DS=d["DS"].reshape(-1, 7), P=P.reshape(-1, 36),
                         dom=np.array(doms)[di], img=ii, cond=np.array(conds)[ci],
                         label=np.array([f"jpeg q{q[c]}" if suite != "pg" else conds[c] for c in ci]))
    d = np.load(R / "ood_sidd_desc.npz", allow_pickle=True); ids = [str(x) for x in d["ids"]]
    sets["SIDD val"] = dict(Z13=d["Z13"], DS=d["DS"], P=OE._p36_sidd(ids), dom=np.array([""] * len(ids)),
                            img=np.arange(len(ids)), cond=np.array(["sidd"] * len(ids)), label=np.array(["sidd"] * len(ids)),
                            scene=np.array([int(i.split("_")[1]) for i in ids]), ids=ids)
    d = np.load(R / "ood_siddsmall_desc.npz", allow_pickle=True); ids = [str(x) for x in d["ids"]]
    sets["SIDD Small"] = dict(Z13=d["Z13"], DS=d["DS"], P=_p36_small(ids), dom=np.array([""] * len(ids)),
                              img=np.arange(len(ids)), cond=np.array(["small"] * len(ids)),
                              label=np.array(["SIDD " + b for b in Sm["band"]]), ids=ids)
    return sets


FBCNN = SUB / "experiments" / "jpeg_specialist" / "results" / "m_jpeg_fbcnn_scores.npz"


def jclean37():
    """JPEG alone with FBCNN as a 37th candidate: the only cells where it was scored. References:
    the parametric bank (FBCNN never selectable there: no PSNR) plus JPEG-alone cells of the other
    domains and the other qualities. Fixed stays the parametric one (S_SCUNet_real)."""
    import stats as S_
    S = assemble(); f = np.load(FBCNN, allow_pickle=True)
    J = S["JPEG alone"]
    doms = [str(x) for x in f["domains"]]; qs = [str(x) for x in f["jpeg_conditions"]]
    fb = np.array([f["P_jpeg"][doms.index(d), qs.index(c), i] for d, c, i in zip(J["dom"], J["cond"], J["img"])])
    P37 = np.concatenate([J["P"], fb[:, None]], 1)
    Pb37 = np.concatenate([S["singles"]["P"], np.full((len(S["singles"]["P"]), 1), -np.inf)], 1)
    out = []
    for desc, key in (("D13", "Z13"), ("dscon", "DS")):
        for bank in ("bank", "covered"):
            g = np.empty(len(P37)); o = np.empty(len(P37)); pick = np.empty(len(P37), object)
            for fold in sorted(set(J["dom"])):
                pr = np.where(S["singles"]["dom"] != fold)[0]
                mu = S["singles"][key][pr].mean(0); sd = S["singles"][key][pr].std(0); sd = np.where(sd < 1e-12, 1, sd)
                fixed = int(S["singles"]["P"][pr].mean(0).argmax())
                Rz = [(S["singles"][key][pr] - mu) / sd]; Rl = [S["singles"]["label"][pr]]; Rp = [Pb37[pr]]
                jr = np.where(J["dom"] != fold)[0]
                if bank == "covered":
                    Rz.append((J[key][jr] - mu) / sd); Rl.append(J["label"][jr]); Rp.append(P37[jr])
                Rz = np.concatenate(Rz); Rl = np.concatenate(Rl); Rp = np.concatenate(Rp)
                labs = sorted(set(Rl)); li = np.array([labs.index(l) for l in Rl])
                best = np.array([Rp[li == l].mean(0).argmax() for l in range(len(labs))])
                qi = np.where(J["dom"] == fold)[0]; Qs = (J[key][qi] - mu) / sd
                D2 = (Rz ** 2).sum(1)[None] - 2 * Qs @ Rz.T
                D2[J["label"][qi][:, None] == Rl[None, :]] = np.inf          # quality out
                ch = best[li[D2.argmin(1)]]
                g[qi] = P37[qi, ch] - P37[qi, fixed]; o[qi] = P37[qi].max(1) - P37[qi, fixed]
                pick[qi] = [(MD.UNION36 + ["FBCNN"])[c] for c in ch]
            doms_ = sorted(set(J["dom"])); di = np.array([doms_.index(x) for x in J["dom"]])
            cs = sorted(set(J["cond"])); ci = np.array([cs.index(x) for x in J["cond"]])
            G = np.full((10, 30, len(cs), 2), np.nan); G[di, J["img"], ci, 0] = g; G[di, J["img"], ci, 1] = o
            pt, dr = S_.boot(G)
            out.append(dict(descriptor=desc, bank=bank, gain=pt[0], lo=np.percentile(dr[:, 0], 2.5), hi=np.percentile(dr[:, 0], 97.5),
                            oracle=pt[1], fbcnn_share=float(np.mean(pick == "FBCNN")),
                            per_quality={c: round(float(g[J["cond"] == c].mean()), 2) for c in cs}))
    df = pd.DataFrame(out); pd.set_option("display.width", 250); print(df.round(2).to_string(index=False))
    df.to_csv(R / "cover_ood_jclean37.csv", index=False)


def add_fbcnn(S):
    """Append FBCNN as the 37th column of every set (results/fbcnn/*.npz from fbcnn_all.py)."""
    import fbcnn_all as FA
    F = R / "fbcnn"
    def by_key(name):
        z = np.load(F / f"{name}.npz", allow_pickle=True)
        return dict(zip(map(str, z["keys"]), z["P"]))
    doms, photos = FA.test_photos()
    col = {}
    b = by_key("bank"); s_ = S["singles"]
    col["singles"] = np.array([b[f"{c}|{d}|{photo}"] for c, d, photo in zip(s_["cond"], s_["dom"], s_["photo"])])
    m = by_key("mixtures"); col["mixtures"] = np.array([m[k] for k in pd.DataFrame(MD.load_manifest()).row_key])
    for name, f in (("noise+JPEG", "jpeg"), ("Poisson+read", "pg")):
        t = by_key(f); s_ = S[name]
        col[name] = np.array([t[f"{c}|{d}|{photos[d][i]}"] for c, d, i in zip(s_["cond"], s_["dom"], s_["img"])])
    jz = np.load(FBCNN, allow_pickle=True); jd = [str(x) for x in jz["domains"]]; jq = [str(x) for x in jz["jpeg_conditions"]]
    s_ = S["JPEG alone"]
    col["JPEG alone"] = np.array([jz["P_jpeg"][jd.index(d), jq.index(c), i] for c, d, i in zip(s_["cond"], s_["dom"], s_["img"])])
    for name, f in (("SIDD val", "sidd"), ("SIDD Small", "small")):
        t = by_key(f); col[name] = np.array([t[k] for k in S[name]["ids"]])
    for name in S:
        S[name]["P"] = np.concatenate([S[name]["P"], col[name][:, None]], 1)
        assert np.isfinite(S[name]["P"]).all(), name
    return S


REF_SETS = {"bank": ["singles"], "covered": ["singles", "mixtures", "noise+JPEG", "JPEG alone", "SIDD Small"],
            # calibration references (calibration.py): built once on the bank photographs 31-60
            "cal seen": ["singles", "mix cal", "noise+JPEG cal", "JPEG alone cal", "SIDD Small"],
            "cal unseen": ["singles", "mix cal", "noise+JPEG cal", "JPEG alone cal", "SIDD Small"]}
JPEG_SETS = ("noise+JPEG", "JPEG alone", "noise+JPEG cal", "JPEG alone cal")
JPEG_QUERIES = ("noise+JPEG", "JPEG alone", "JPEG q20/10/5")
TIP_REF_SETS = {"bank": ["singles"],
                "cal seen": ["singles", "mix cal", "JPEG alone cal", "SIDD Small"],
                "cal unseen": ["singles", "mix cal", "JPEG alone cal", "SIDD Small"]}
TIP_QUERIES = ["singles", "mixtures", "JPEG q20/10/5", "SIDD val"]


def add_jstrong(S):
    """JPEG alone at quality 20/10/5 (experiments/jpeg_specialist/strong), 36 candidates + FBCNN."""
    import ood_eval as OE
    d = np.load(R / "ood_jstrong_desc.npz", allow_pickle=True); P = OE._p36_synthetic("jstrong")
    f = np.load(SUB / "experiments" / "jpeg_specialist" / "strong" / "fbcnn_scores.npz", allow_pickle=True)
    z = np.load(SUB / OE.SUITES["jstrong"]["files"][0], allow_pickle=True)
    conds = [str(c) for c in z["conditions"]]; doms = [str(x) for x in d["domains"]]
    assert conds == [str(c) for c in f["jpeg_conditions"]] == ["jpeg20", "jpeg10", "jpeg5"]
    assert doms == [str(x) for x in f["domains"]] == [str(x) for x in z["domains"]]
    P = np.concatenate([P, np.asarray(f["P_jpeg"], float)[..., None]], -1)
    nd, nc, ni = P.shape[:3]
    di, ci, ii = [a.ravel() for a in np.meshgrid(np.arange(nd), np.arange(nc), np.arange(ni), indexing="ij")]
    S["JPEG q20/10/5"] = dict(Z13=d["Z13"].reshape(-1, 13), DS=d["DS"].reshape(-1, 7), P=P.reshape(-1, 37),
                              dom=np.array(doms)[di], img=ii, cond=np.array(conds)[ci],
                              label=np.array([f"jpeg q{conds[c][4:]}" for c in ci]))
    return S


def _jlow():
    """The quality 20 and 5 calibration part (CAL_PART=jlow): rows, P (37), Z13, DS, hash-checked."""
    import json
    import calibration as C
    proto = json.loads((C.CAL / "cal_protocol_jlow.json").read_text())
    assert MD.sha256_file(C.CAL / "cal_inputs_jlow.npz") == proto["inputs_sha256"]
    sc = np.load(C.RES / "cal_scores37_jlow.npz"); d = np.load(C.CAL / "cal_desc_jlow.npz")
    assert str(sc["inputs_sha256"]) == proto["inputs_sha256"] == str(d["inputs_sha256"])
    assert [str(n) for n in sc["names"]] == C.NAMES37
    z = np.load(C.CAL / "cal_inputs_jlow.npz", allow_pickle=False)
    rs = [(str(a), str(b), int(c), str(e), str(g)) for a, b, c, e, g in zip(z["set"], z["cond"], z["dom_idx"], z["dom"], z["fname"])]
    return rs, sc["P"], d["Z13"], d["DS"]


def add_calibration(S):
    """The calibration references, pool of 37 (calibration.py merge / desc)."""
    import calibration as C
    rs = C.rows(); P = np.load(C.RES / "cal_scores37.npz")["P"]; d = np.load(C.CAL / "cal_desc.npz")
    want = __import__("json").loads(C.PROTO.read_text())["inputs_sha256"]
    assert str(np.load(C.RES / "cal_scores37.npz")["inputs_sha256"]) == want == str(d["inputs_sha256"])
    d = dict(Z13=d["Z13"], DS=d["DS"])
    if os.environ.get("TIP") == "1":                     # quality 20 and 5 join "JPEG alone cal"
        rj, Pj, Zj, Dj = _jlow()
        rs = rs + rj; P = np.concatenate([P, Pj]); d = dict(Z13=np.concatenate([d["Z13"], Zj]), DS=np.concatenate([d["DS"], Dj]))
    st = np.array([r[0] for r in rs]); cond = np.array([r[1] for r in rs]); dom = np.array([r[3] for r in rs])
    img = pd.Series([r[4] for r in rs]).groupby(dom).rank(method="dense").astype(int).values - 1
    for name, key in (("mix cal", "mixcal"), ("noise+JPEG cal", "jpegcal"), ("JPEG alone cal", "jcleancal")):
        m = st == key
        lab = cond[m] if key == "mixcal" else np.array([f"jpeg q{c.split('jpeg')[1]}" for c in cond[m]])
        S[name] = dict(Z13=d["Z13"][m], DS=d["DS"][m], P=P[m], dom=dom[m], img=img[m], cond=cond[m], label=lab)
    return S
EXTRA_STATS = ("sig_slope", "nlf_lin", "nlf_quad", "nlf", "gamma")     # nlf = nlf_lin and nlf_quad together


def add_extra(S, extra):
    """dscon plus one signal-dependence coordinate (EXTRA=sig_slope,nlf_lin,...; 1 Dec 2026, post-freeze,
    exploratory). sig_slope is D13's (column of Z13, every set); nlf_lin / nlf_quad come from the full
    stats_lib table (lib_bank, lib_mix, lib_ood). Each becomes key DS_<name>."""
    import stats_lib as SL
    from d13_final import NAMES13
    # every table: the 22 stats_lib columns, then gamma (dscon_gamma.gamma) as column 23
    fb, fm = np.load(R / "fixstats_bank.npz", allow_pickle=True), np.load(R / "fixstats_mix.npz", allow_pickle=True)
    assert list(fb["names"])[0] == "gamma"
    lib = {"singles": np.c_[np.load(R / "lib_bank.npz")["T"], fb["T"][:, 0]],
           "mixtures": np.c_[np.load(R / "lib_mix.npz")["T"], fm["T"][:, 0]]}
    assert (fb["keys"] == np.load(R / "bank_dscon.npz")["keys"]).all()
    assert (fm["row_keys"] == np.load(R / "desc_dscon.npz")["row_keys"]).all()
    NM = list(SL.NAMES) + ["gamma"]
    o = np.load(R / "lib_ood.npz")
    if [str(n) for n in o["names"]] == NM:
        lib["JPEG q20/10/5"] = o["jstrong"].reshape(-1, len(NM)); lib["SIDD val"] = o["sidd"]; lib["SIDD Small"] = o["siddsmall"]
    else:                                     # gamma only (gamma_ood.npz), until the full table exists
        assert extra == ["gamma"], "the full lib_ood.npz is needed for " + str(extra)
        go = np.load(R / "gamma_ood.npz"); pad = lambda v: np.c_[np.full((len(v), len(SL.NAMES)), np.nan), v]
        lib["JPEG q20/10/5"] = pad(go["jstrong"].ravel()); lib["SIDD val"] = pad(go["sidd"]); lib["SIDD Small"] = pad(go["siddsmall"])
    if "mix cal" in S:
        import calibration as C
        cm, cj = np.load(C.CAL / "cal_lib.npz"), np.load(C.CAL / "cal_lib_jlow.npz")
        assert [str(n) for n in cm["names"]] == NM == [str(n) for n in cj["names"]]
        st = np.array([r[0] for r in C.rows()])
        lib["mix cal"] = cm["T"][st == "mixcal"]; lib["noise+JPEG cal"] = cm["T"][st == "jpegcal"]
        lib["JPEG alone cal"] = cm["T"][st == "jcleancal"]
        if os.environ.get("TIP") == "1":
            lib["JPEG alone cal"] = np.concatenate([lib["JPEG alone cal"], cj["T"]])
    for name, d in S.items():
        for x in extra:
            if x == "sig_slope":
                col = d["Z13"][:, list(NAMES13).index("sig_slope")]
            elif name in lib:
                assert len(lib[name]) == len(d["DS"]), name
                col = lib[name][:, [NM.index(n) for n in (("nlf_lin", "nlf_quad") if x == "nlf" else (x,))]]
            else:
                col = np.full(len(d["DS"]), np.nan)          # set not used in this scope
            d[f"DS_{x}"] = np.concatenate([d["DS"], col.reshape(len(d["DS"]), -1)], 1)
    return S


QUERIES = ["singles", "mixtures", "noise+JPEG", "JPEG alone", "Poisson+read", "SIDD val"]


def _exclude(qset, qi, rset, r_idx, S, bank="covered"):
    """Boolean (len(qi), len(r_idx)): references the query must not see. Singles never see their own
    level. Mixtures and JPEG queries never see their own pair / quality, except with "cal seen", where
    the calibration references of the query's own condition are the use case (other photographs)."""
    Q, Rf = S[qset], S[rset]
    ex = np.zeros((len(qi), len(r_idx)), bool)
    if qset == "singles" and rset == "singles":
        ex |= Q["cond"][qi][:, None] == Rf["cond"][r_idx][None, :]
    if bank == "cal seen":
        return ex
    if qset == "mixtures" and rset in ("mixtures", "mix cal"):
        ex |= Q["label"][qi][:, None] == Rf["label"][r_idx][None, :]
    if qset in JPEG_QUERIES and rset in JPEG_SETS:
        ex |= Q["label"][qi][:, None] == Rf["label"][r_idx][None, :]
    return ex


def run():
    import stats as S_
    S = assemble()
    tag = ""
    banks = ["bank", "covered"]
    QUERIES, REFS = globals()["QUERIES"], REF_SETS
    if os.environ.get("TIP") == "1":
        os.environ["CAL"] = "1"
    if os.environ.get("POOL") == "37" or os.environ.get("CAL") == "1":
        S = add_fbcnn(S); tag = "_37"; log("pool of 37 (FBCNN appended)")
    if os.environ.get("CAL") == "1":
        S = add_calibration(S); tag = "_37cal"; banks += ["cal seen", "cal unseen"]
        log("calibration references: " + ", ".join(f"{k} {len(S[k]['P'])}" for k in ("mix cal", "noise+JPEG cal", "JPEG alone cal")))
    if os.environ.get("TIP") == "1":
        S = add_jstrong(S); tag = "_tip"; banks = ["bank", "cal seen", "cal unseen"]
        QUERIES, REFS = TIP_QUERIES, TIP_REF_SETS
        log(f"TIP scope: queries {QUERIES}; JPEG q20/10/5 {len(S['JPEG q20/10/5']['P'])} cells")
    KNN = int(os.environ.get("KNN", "1"))                 # 1 = the paper's router
    if KNN > 1:
        tag += f"_k{KNN}"
    DESCS = [("D13", "Z13"), ("dscon", "DS")]
    if os.environ.get("EXTRA"):
        extra = os.environ["EXTRA"].split(","); assert set(extra) <= set(EXTRA_STATS), extra
        S = add_extra(S, extra); tag += "_extra"
        DESCS = [("dscon", "DS")] + [(f"dscon+{x}", f"DS_{x}") for x in extra]
        log(f"descriptors: {[d for d, _ in DESCS]}")
    domains = sorted(set(S["singles"]["dom"]))
    out = []; cells = {}
    for desc, key in DESCS:
        for bank in banks:
            res = {q: dict(g=np.full(len(S[q]["P"]), np.nan), gf=np.full(len(S[q]["P"]), np.nan), fl=np.zeros(len(S[q]["P"]), bool),
                           cov=np.zeros(len(S[q]["P"]), bool)) for q in QUERIES}
            thr_scores = []
            for fold in domains + ["ALL"]:
                # references of this fold
                parts = []
                for rs in REFS[bank]:
                    dm = S[rs]["dom"]
                    keep = np.where((dm != fold) if fold != "ALL" else np.ones(len(dm), bool))[0]
                    if fold == "ALL":
                        keep = np.arange(len(dm))
                    parts.append((rs, keep))
                pr = parts[0][1]                                      # parametric references
                mu = S["singles"][key][pr].mean(0); sd = S["singles"][key][pr].std(0); sd = np.where(sd < 1e-12, 1, sd)
                fixed = int(S["singles"]["P"][pr].mean(0).argmax())
                Rz = np.concatenate([(S[rs][key][k] - mu) / sd for rs, k in parts])
                Rlab = np.concatenate([S[rs]["label"][k] for rs, k in parts])
                Rset = np.concatenate([[rs] * len(k) for rs, k in parts]); Ridx = np.concatenate([k for _, k in parts])
                labs = sorted(set(Rlab)); li = np.array([labs.index(l) for l in Rlab])
                Pref = np.concatenate([S[rs]["P"][k] for rs, k in parts])
                Lmean = np.array([Pref[li == l].mean(0) for l in range(len(labs))]); best = Lmean.argmax(1)
                fits = []
                for l in range(len(labs)):
                    X = Rz[li == l]
                    fits.append((X.mean(0), np.linalg.cholesky(LedoitWolf().fit(X).covariance_ + 1e-9 * np.eye(X.shape[1]))))
                def s_out(Qs):
                    ll = np.empty((len(Qs), len(fits)))
                    for j, (mm, Lc) in enumerate(fits):
                        zz = np.linalg.solve(Lc, (Qs - mm).T)
                        ll[:, j] = -0.5 * (zz ** 2).sum(0) - np.log(np.diag(Lc)).sum()
                    return -ll.max(1)
                r2 = (Rz ** 2).sum(1)
                for q in QUERIES:
                    dm = S[q]["dom"]
                    qi = np.where(dm == fold)[0] if fold != "ALL" else np.where(dm == "")[0]
                    if fold == "ALL" and q != "SIDD val":
                        continue
                    if len(qi) == 0:
                        continue
                    for a in range(0, len(qi), 600):
                        sub = qi[a:a + 600]
                        Qs = (S[q][key][sub] - mu) / sd
                        D2 = r2[None] - 2 * Qs @ Rz.T
                        for rs in REFS[bank]:
                            cols = np.where(Rset == rs)[0]
                            D2[:, cols] = np.where(_exclude(q, sub, rs, Ridx[cols], S, bank), np.inf, D2[:, cols])
                        nn = D2.argmin(1); ch = best[li[nn]]
                        if KNN > 1:                       # mean label PSNR over the KNN nearest references
                            nk = np.argpartition(D2, KNN - 1, 1)[:, :KNN]; ch = Lmean[li[nk]].mean(1).argmax(1)
                        P = S[q]["P"][sub]; ar = np.arange(len(sub))
                        g = P[ar, ch] - P[:, fixed]
                        so = s_out(Qs)
                        res[q]["g"][sub] = g; res[q]["so"] = res[q].get("so", np.full(len(S[q]["P"]), np.nan)); res[q]["so"][sub] = so
                        res[q]["cov"][sub] = Rset[nn] != "singles"
                        res[q].setdefault("ch", np.full(len(S[q]["P"]), -1)); res[q]["ch"][sub] = ch
                        res[q].setdefault("fx", np.full(len(S[q]["P"]), -1)); res[q]["fx"][sub] = fixed
                        res[q]["o"] = res[q].get("o", np.full(len(S[q]["P"]), np.nan)); res[q]["o"][sub] = P.max(1) - P[:, fixed]
                    if q == "singles" and fold != "ALL":
                        thr_scores.append(res[q]["so"][qi])
            thr = float(np.percentile(np.concatenate(thr_scores), 99))
            for q in QUERIES:
                r = res[q]; fl = r["so"] > thr; gf = np.where(fl, 0.0, r["g"])
                cells[f"{desc}|{bank}|{q}"] = dict(g=r["g"], gf=gf, ch=r["ch"], fixed=r["fx"], flag=fl)
                if q == "SIDD val":
                    sc = S[q]["scene"]; us = np.unique(sc); rng = np.random.default_rng(S_.SEED); dr = []
                    for _ in range(S_.N_BOOT):
                        pick = rng.choice(us, len(us)); mm = np.concatenate([np.where(sc == u)[0] for u in pick])
                        dr.append([r["g"][mm].mean(), gf[mm].mean()])
                    dr = np.array(dr); pt = [r["g"].mean(), gf.mean()]
                else:
                    doms = sorted(set(S[q]["dom"])); di = np.array([doms.index(x) for x in S[q]["dom"]])
                    cs = sorted(set(S[q]["cond"])); ci = np.array([cs.index(x) for x in S[q]["cond"]])
                    G = np.full((len(doms), S[q]["img"].max() + 1, len(cs), 2), np.nan)
                    G[di, S[q]["img"], ci, 0] = r["g"]; G[di, S[q]["img"], ci, 1] = gf
                    assert np.isfinite(G).all(), q
                    pt, dr = S_.boot(G)
                out.append(dict(descriptor=desc, bank=bank, query=q, oracle=np.nanmean(r["o"]), gain=pt[0],
                                lo=np.percentile(dr[:, 0], 2.5), hi=np.percentile(dr[:, 0], 97.5),
                                flagged=fl.mean(), gain_flag=pt[1], lo_f=np.percentile(dr[:, 1], 2.5),
                                hi_f=np.percentile(dr[:, 1], 97.5), nn_covering_ref=r["cov"].mean()))
            log(f"{desc} {bank} done")
    df = pd.DataFrame(out); df.to_csv(R / f"cover_ood{tag}.csv", index=False)
    np.savez(R / f"cover_ood{tag}_cells.npz", **{f"{k}|{f}": v[f] for k, v in cells.items() for f in v},
             **{f"cond|{q}": S[q]["cond"] for q in QUERIES}, **{f"dom|{q}": S[q]["dom"] for q in QUERIES},
             **{f"img|{q}": S[q]["img"] for q in QUERIES}, **{f"P|{q}": S[q]["P"] for q in QUERIES},
             names=np.array(MD.UNION36 + (["FBCNN"] if S["singles"]["P"].shape[1] == 37 else [])))
    df["g"] = [f"{a:+.2f} [{b:+.2f},{c:+.2f}]" for a, b, c in zip(df.gain, df.lo, df.hi)]
    df["g+flag"] = [f"{a:+.2f} [{b:+.2f},{c:+.2f}]" for a, b, c in zip(df.gain_flag, df.lo_f, df.hi_f)]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    for col in ("g", "g+flag", "flagged", "nn_covering_ref"):
        t = df.pivot_table(index="query", columns=["descriptor", "bank"], values=col, aggfunc="first").reindex(QUERIES)
        print(f"\n{col}:"); print(t.round(3).to_string() if col in ("flagged", "nn_covering_ref") else t.to_string())
    print("\noracle:", df[(df.descriptor == "D13") & (df.bank == "bank")].set_index("query").oracle.round(2).to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["small", "run", "jclean37"])
    a = ap.parse_args(); {"small": small, "run": run, "jclean37": jclean37}[a.stage]()
