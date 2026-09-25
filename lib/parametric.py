"""The parametric suite: routing at severities inside and outside the calibrated range.

    S1  calibrate levels {1,3,5}, test {2,4}      E1 interpolation
    S2  calibrate {1,2,3}, test {4,5,6}           E2 extrapolation up
    S3  calibrate {4,5,6}, test {1,2,3}           E2 extrapolation down
    E3  gain(S1) - 0.5 * [gain(S2) + gain(S3)]    the cost of coverage, the primary endpoint

ONE CHANGE FROM THE FROZEN ANALYSIS, and it is a re-analysis of existing cells, not an experiment.
The frozen run split the thirty photograph identities of each domain into fifteen references and
fifteen queries, ON TOP OF leaving one content domain out. The two are redundant: references
already exclude the held-out domain (`b2v3_analysis.run_split`, `meta["domain"] != t`), and
photograph 7 of *tench* and photograph 7 of *church* are different photographs sharing an index.
The identity half-split therefore protects against nothing that the domain fold has not already
excluded, while halving three things at once:

    references per fold                 9 x 15  ->  9 x 30
    queries per held-out domain         15      ->  30
    cells behind each (family, level) -> best-candidate estimate   135 -> 270

Both are computed here. `use_halves=True` reproduces the frozen tables exactly and is reported as a
declared robustness line; `use_halves=False` is the unified protocol and is primary.

RESAMPLING, revised 22 Sept 2026. Both studies now resample CONTENT DOMAINS AND PHOTOGRAPH
IDENTITIES JOINTLY, `stats.N_BOOT` replicates, so the paper carries one resampling scheme and needs
no footnote. The frozen module's own bootstrap (`b2v3_analysis.bootstrap`) resamples domains only;
it is kept reachable as `scheme="domains"` so the published frozen line still reproduces, and it is
NOT the default any more.

The reason for the change is that the earlier justification did not survive being checked. It said
domains-only was the wider, more conservative of the two. It is the narrower: resampling
photographs as well ADDS a source of variance. Measured on this suite, the joint scheme widens the
interval by about 13 percent in the median (0.314 -> 0.355 dB) and moves no point estimate at all.
Nothing changes significance - all fifteen rows of the split table, E3 and S2-S3 included, exclude
zero under both schemes (`tools/parametric_joint_bootstrap.py`, `csv/parametric_bootstrap_scheme.csv`).
The suite has the same ten domains and the same thirty photographs per domain as the discrete study,
so there was never a structural reason for the two to differ; the difference was inherited from the
order in which the modules were frozen.

LEVEL ORDERING, revised 22 Sept 2026. The six levels of a family are numbered by the value of the
varied parameter. For eight families that runs with severity; for POISSON and ANNULAR it runs
against it. A lower Poisson peak count is noisier, so its level 1 is the most severe; annular noise
gains energy as its centre frequency rises but becomes easier to remove, so its level 6 is the
mildest. Measured both ways, from the per-image oracle PSNR - poisson 28.42 -> 31.99 and annular
26.14 -> 32.30 across levels 1 to 6, where every other family falls - and from the median residual
variance (`tools/parametric_severity_order.py`, `csv/parametric_level_severity.csv`).

The splits are therefore re-formed on the SEVERITY index: `SEVERITY_ORDER = True` flips the level
index of those two families, so that "S2, extrapolation up" and "S3, extrapolation down" mean the
same thing in all ten families, which is what the paper claims. `SEVERITY_ORDER = False` reproduces
the parameter ordering, and the roles it rebuilds are checked against the frozen ones on every run.
Nothing is regenerated: the splits are a relabelling of which levels calibrate and which are
queried, and the per-candidate PSNR of all 18,000 rows is cached.

Every gain rises under the severity ordering and E3, which is a cost, falls by about 0.04 dB in
each pool. The one narrative change is that S3 stops being the weaker split for the general-purpose
pool.

What is NOT resampled, in either study: conditions, levels and families. They are the declared
benchmark, not a sample from a population, and resampling them would silently change the estimand.

The binding limit is the number of clusters, not the number of replicates: ten domains is a coarse
bootstrap and no replicate count repairs that. Raising the replicates only reduces Monte Carlo noise
in the percentile itself.

The assembly, the integrity gates and the bootstrap are the frozen module's own
(`rewrite/src/noisefp/b2v3_analysis.py`, hash recorded in the protocol table): only `run_split` is
reimplemented here, because it is the function the half-split lives in.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import loaders as L
import stats as S

_SRC = L.src_dir("rewrite/src")
if _SRC is None:
    raise SystemExit(f"cannot find rewrite/src/noisefp under {L.REPO} or {L.REPO}/Experiments")
for _p in (_SRC, L.src_dir("zerotrain_zoo/src")):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)
from noisefp import b2v3_analysis as A            # noqa: E402
from noisefp import b2v3_design as G              # noqa: E402

RAW = os.path.join(L.RAW, "parametric")


def assemble(scale="log"):
    """rows, PSNR (18000, 23), Z13 (18000, 13), meta, candidate union - every join on keys."""
    return A.assemble(RAW, scale=scale)


def run_split(P, Z13, meta, split, toolbox_idx, use_halves: bool, photo=None):
    """Per-domain query records for one split. `use_halves=False` drops the identity half-split.

    A copy of `b2v3_analysis.run_split` with the `meta["half"]` filter made optional and the
    counts returned rather than printed. Nothing else differs, deliberately.
    """
    role = meta["split"][split]
    fam_index = {f: i for i, f in enumerate(G.FAMILY_ORDER)}
    domains = sorted(set(meta["domain"].tolist()))

    is_ref = (role == "calibration")
    is_qry = (role == "test")
    if use_halves:
        is_ref = is_ref & (meta["half"] == "calibration")
        is_qry = is_qry & (meta["half"] == "test")
    if not is_ref.any() or not is_qry.any():
        raise RuntimeError(f"{split}: empty reference or query side")

    out = {tb: [] for tb in toolbox_idx}
    counts = {"references_per_fold": set(), "queries_per_fold": set(),
              "calibration_cells_per_condition": set()}
    for t in domains:
        ref_i = np.flatnonzero(is_ref & (meta["domain"] != t))
        qry_i = np.flatnonzero(is_qry & (meta["domain"] == t))
        counts["references_per_fold"].add(len(ref_i))
        counts["queries_per_fold"].add(len(qry_i))
        ref_cond = meta["condition"][ref_i]
        retrieved = ref_cond[A.nearest_reference(Z13, ref_i, qry_i)]
        for tb, idx in toolbox_idx.items():
            Pc = P[:, idx]
            best_of = {}
            for c in sorted(set(ref_cond.tolist())):
                m = ref_i[ref_cond == c]
                counts["calibration_cells_per_condition"].add(len(m))
                best_of[c] = int(Pc[m].mean(0).argmax())
            fixed = int(Pc[ref_i].mean(0).argmax())
            routed = np.array([best_of[c] for c in retrieved])
            block = Pc[qry_i]
            p_fixed = block[:, fixed]
            p_routed = block[np.arange(len(qry_i)), routed]
            p_oracle = block.max(1)
            fam = np.array([fam_index[f] for f in meta["family"][qry_i]])
            cols = [fam, p_routed - p_fixed, p_oracle - p_fixed,
                    p_fixed, p_routed, p_oracle]
            if photo is not None:
                cols.append(np.asarray(photo)[qry_i])    # column 6, the resampling unit
            out[tb].append(np.stack(cols, axis=1))
    return out, {k: sorted(v) for k, v in counts.items()}


def _without_excluded(tbx, union):
    """Drop `loaders.EXCLUDED_CANDIDATES` from every toolbox's column index list.

    The upstream design module is frozen and still describes the pools as they were assembled, so
    the exclusion is applied here, by name, against the union order. See the note on
    `loaders.EXCLUDED_CANDIDATES` for why `wavelet` is not a denoiser in these tensors.
    """
    drop = {i for i, n in enumerate(union) if str(n) in L.EXCLUDED_CANDIDATES}
    if not drop:
        return tbx
    out = {tb: [i for i in idx if i not in drop] for tb, idx in tbx.items()}
    for tb, idx in out.items():
        if not idx:
            raise RuntimeError(f"{tb}: every candidate excluded")
        if len(idx) == len(tbx[tb]):
            continue
    print(f"[parametric] excluded {sorted(str(union[i]) for i in drop)}; pool sizes now "
          + ", ".join(f"{tb} {len(idx)}" for tb, idx in out.items()))
    return out


SEVERITY_ORDER = True            #: False reproduces the parameter ordering of the frozen run
#: families whose level index runs against severity; see the module docstring for the measurement
REVERSED_FAMILIES = ("annular", "poisson")
N_LEVELS = 6


def level_roles(meta, split, severity=None):
    """calibration / test / unused per row, rebuilt from the level index.

    With `severity` the index of `REVERSED_FAMILIES` is flipped first, so the level number means
    the same thing everywhere. Without it the result must equal the frozen `meta["split"]`, which
    `apply_level_ordering` checks on every run.
    """
    severity = SEVERITY_ORDER if severity is None else severity
    lvl = np.asarray(meta["level"], int)
    fam = np.asarray(meta["family"])
    eff = np.where(np.isin(fam, REVERSED_FAMILIES), N_LEVELS + 1 - lvl, lvl) if severity else lvl
    cal, test = G.SPLITS[split]["calibration"], G.SPLITS[split]["test"]
    return np.where(np.isin(eff, cal), "calibration",
                    np.where(np.isin(eff, test), "test", "unused"))


def apply_level_ordering(meta, severity=None):
    """A copy of `meta` whose split roles follow the chosen ordering.

    The parameter ordering is rebuilt and compared with the frozen roles first: if the rebuild ever
    stops reproducing them, the flip below is meaningless and the run must stop.
    """
    severity = SEVERITY_ORDER if severity is None else severity
    for split in G.SPLIT_ORDER:
        if not (level_roles(meta, split, severity=False) == np.asarray(meta["split"][split])).all():
            raise RuntimeError(f"{split}: roles rebuilt from the level index do not reproduce the "
                               "frozen split; the level ordering cannot be changed safely")
    if not severity:
        return meta, "parameter"
    out = dict(meta)
    out["split"] = {s: level_roles(meta, s, severity=True) for s in G.SPLIT_ORDER}
    return out, "severity"


def photo_positions(rows, meta):
    """Position of each row's photograph inside its own domain, 0..n_photo-1.

    Mirrors `stats.boot`, which resamples the photograph POSITION shared across domains rather
    than a global identity: the suite is balanced, thirty photographs per domain, and the position
    is stable because the identities are sorted.
    """
    img = np.array([r["image_id"] for r in rows])
    dom = np.asarray(meta["domain"])
    pos = np.empty(len(img), int)
    for d in sorted(set(dom.tolist())):
        m = dom == d
        order = {n: i for i, n in enumerate(sorted(set(img[m].tolist())))}
        pos[m] = [order[n] for n in img[m]]
    n_photo = int(pos.max()) + 1
    counts = {int((dom == d).sum() // 1) for d in sorted(set(dom.tolist()))}
    if len(set(pos[dom == 0].tolist())) != n_photo:
        raise RuntimeError("the photograph grid is not balanced across domains")
    return pos, n_photo


def _joint_sufficient(per_dom, n_photo, n_fam=10):
    """(n_dom, n_photo, n_fam) sums of gain and headroom and their counts.

    Any mean over a resampled (domain, photograph) grid is a ratio of sums of these, so the
    bootstrap never re-touches the query rows.
    """
    nd = len(per_dom)
    sg = np.zeros((nd, n_photo, n_fam)); sh = np.zeros((nd, n_photo, n_fam))
    c = np.zeros((nd, n_photo, n_fam))
    for d, B in enumerate(per_dom):
        if B.shape[1] < 7:
            raise RuntimeError("records carry no photograph column; run_split needs `photo`")
        fam = B[:, 0].astype(int); ph = B[:, 6].astype(int)
        np.add.at(sg, (d, ph, fam), B[:, 1])
        np.add.at(sh, (d, ph, fam), B[:, 2])
        np.add.at(c, (d, ph, fam), 1.0)
    if (c.sum((0, 1)) == 0).any():
        raise RuntimeError("a family has no query in any domain; the design is not balanced")
    return sg, sh, c


def bootstrap_joint(arms, n_photo, n_boot=None, seed=None, n_fam=10, block=500):
    """Paired bootstrap over content domains AND photograph positions, jointly.

    Same return shape as `b2v3_analysis.bootstrap`, so every caller downstream is unchanged. One
    resampled (domain, photograph) grid per replicate is shared by EVERY arm, so E3 and S2-S3 keep
    their own paired intervals rather than a difference of two independent ones. The random numbers
    are consumed in the order `stats.boot` consumes them: domains first, then photographs.
    """
    n_boot = n_boot or S.N_BOOT
    labels = list(arms)
    n_dom = len(arms[labels[0]])
    for k in labels:
        if len(arms[k]) != n_dom:
            raise RuntimeError(f"{k}: {len(arms[k])} domains, expected {n_dom}")
    rng = np.random.default_rng(S.SEED if seed is None else seed)
    di = rng.integers(0, n_dom, size=(n_boot, n_dom))
    ii = rng.integers(0, n_photo, size=(n_boot, n_photo))
    draws = {}
    for k in labels:
        sg, sh, c = _joint_sufficient(arms[k], n_photo, n_fam)
        Gs = np.empty((n_boot, n_fam)); Hs = np.empty((n_boot, n_fam))
        Cs = np.empty((n_boot, n_fam))
        for a in range(0, n_boot, block):
            b = min(a + block, n_boot)
            idx = (di[a:b][:, :, None], ii[a:b][:, None, :])
            Gs[a:b] = sg[idx].sum((1, 2)); Hs[a:b] = sh[idx].sum((1, 2))
            Cs[a:b] = c[idx].sum((1, 2))
        per_family = Gs / np.maximum(Cs, 1)
        draws[k] = {"gain_macro": per_family.mean(1),
                    "headroom_macro": (Hs / np.maximum(Cs, 1)).mean(1),
                    "gain_micro": Gs.sum(1) / Cs.sum(1),
                    "headroom_micro": Hs.sum(1) / Cs.sum(1),
                    "per_family": per_family,
                    "per_family_headroom": Hs / np.maximum(Cs, 1)}
    return draws


SCHEME = "joint"        #: "joint" = domains and photographs (default); "domains" = frozen line


def run(use_halves: bool, scale="log", n_boot=None, seed=None, scheme=None):
    """Every split and toolbox, with one paired bootstrap so E3 carries its own interval.

    `scheme="joint"` (the default) resamples content domains and photograph identities jointly,
    as the discrete study does. `scheme="domains"` calls the frozen module's own bootstrap and
    reproduces the published domains-only line.
    """
    scheme = scheme or SCHEME
    rows, P, Z13, meta, union = assemble(scale)
    meta, ordering = apply_level_ordering(meta)
    tbx = _without_excluded(G.toolbox_indices(), union)
    photo, n_photo = photo_positions(rows, meta)
    records, counts = {}, {}
    for split in G.SPLIT_ORDER:
        per_tb, c = run_split(P, Z13, meta, split, tbx, use_halves, photo=photo)
        counts[split] = c
        for tb, blocks in per_tb.items():
            records[(split, tb)] = blocks

    problems = A.integrity(P, records, tbx, min_headroom=0.0)
    if problems:
        raise RuntimeError("parametric integrity gates failed:\n  " + "\n  ".join(problems))

    arms = {f"{s}|{tb}": records[(s, tb)] for (s, tb) in records}
    if scheme == "joint":
        draws = bootstrap_joint(arms, n_photo, n_boot=n_boot or S.N_BOOT, seed=seed)
    elif scheme == "domains":
        draws = A.bootstrap(arms, n_boot=n_boot or G.N_BOOT,
                            seed=seed or G.BOOTSTRAP_SEED)
    else:
        raise ValueError(f"unknown resampling scheme {scheme!r}")
    return records, draws, counts, tbx, dict(scheme=scheme, n_photo=n_photo, ordering=ordering,
                                             n_boot=n_boot or (S.N_BOOT if scheme == "joint"
                                                               else G.N_BOOT),
                                             seed=(S.SEED if seed is None and scheme == "joint"
                                                   else seed or G.BOOTSTRAP_SEED))


def tables(use_halves: bool, scale="log", n_boot=None, seed=None, scheme=None):
    """(splits table, per-family table) from ONE run - the assembly is the expensive part."""
    got = run(use_halves, scale, n_boot, seed, scheme)
    return _table(use_halves, *got), _per_family(use_halves, got[0], got[4])


def table(use_halves: bool, scale="log", n_boot=None, seed=None, scheme=None):
    return _table(use_halves, *run(use_halves, scale, n_boot, seed, scheme))


def _table(use_halves, records, draws, counts, tbx, boot=None):
    """One row per (toolbox, split) plus the E3 row, with paired intervals.

    `gain` and `headroom` are the mean over cells, the aggregation the paper reports everywhere.
    `gain_macro` and `headroom_macro` weight the ten families equally; on this suite the families
    are exactly balanced, so they agree with the cell mean to floating-point precision and are
    kept only as a check. The columns used to be called `gain_micro` and `headroom_micro`, which
    named a distinction the paper does not make.
    """
    out = []
    for tb in G.TOOLBOX_ORDER:
        for split in G.SPLIT_ORDER:
            d = draws[f"{split}|{tb}"]
            A_ = np.concatenate(records[(split, tb)])
            micro = float(A_[:, 1].mean()); head = float(A_[:, 2].mean())
            macro, _ = A.macro_micro(records[(split, tb)], col=1)[::-1], None
            lo, hi = A.ci(d["gain_micro"]); hlo, hhi = A.ci(d["headroom_macro"])
            out.append(dict(protocol="halves" if use_halves else "unified", toolbox=tb,
                            split=split, serves=G.SPLITS[split]["serves"],
                            calibration_levels=str(G.SPLITS[split]["calibration"]),
                            test_levels=str(G.SPLITS[split]["test"]),
                            gain=micro, lo=lo, hi=hi,
                            gain_macro=float(A.macro_micro(records[(split, tb)], col=1)[1]),
                            headroom_macro=float(A.macro_micro(records[(split, tb)], col=2)[1]),
                            headroom=head,
                            recovered=micro / head if head else np.nan,
                            n_queries=int(len(A_)),
                            queries_per_fold=counts[split]["queries_per_fold"][0],
                            references_per_fold=counts[split]["references_per_fold"][0],
                            cells_per_calibration_condition=
                            counts[split]["calibration_cells_per_condition"][0]))
        e3 = (draws[f"S1|{tb}"]["gain_micro"]
              - 0.5 * (draws[f"S2|{tb}"]["gain_micro"] + draws[f"S3|{tb}"]["gain_micro"]))
        g = {s: float(np.concatenate(records[(s, tb)])[:, 1].mean()) for s in G.SPLIT_ORDER}
        lo, hi = A.ci(e3)
        out.append(dict(protocol="halves" if use_halves else "unified", toolbox=tb, split="E3",
                        serves="cost of coverage, interpolation against extrapolation",
                        gain=g["S1"] - 0.5 * (g["S2"] + g["S3"]), lo=lo, hi=hi,
                        n_queries=int(sum(len(np.concatenate(records[(s, tb)]))
                                          for s in G.SPLIT_ORDER))))
        s23 = draws[f"S2|{tb}"]["gain_micro"] - draws[f"S3|{tb}"]["gain_micro"]
        lo, hi = A.ci(s23)
        out.append(dict(protocol="halves" if use_halves else "unified", toolbox=tb, split="S2-S3",
                        serves="asymmetry of extrapolation", gain=g["S2"] - g["S3"],
                        lo=lo, hi=hi))
    df = pd.DataFrame(out)
    b = boot or {}
    df["bootstrap"] = ("domains and photographs jointly" if b.get("scheme", "joint") == "joint"
                       else "content domains only (frozen line)")
    df["bootstrap_n"] = b.get("n_boot", S.N_BOOT)
    df["bootstrap_seed"] = b.get("seed", S.SEED)
    df["level_ordering"] = b.get("ordering", "severity" if SEVERITY_ORDER else "parameter")
    return df


def per_family(use_halves: bool, scale="log", n_boot=None, seed=None, scheme=None):
    got = run(use_halves, scale, n_boot, seed, scheme)
    return _per_family(use_halves, got[0], got[4])


def _per_family(use_halves, records, boot=None, n_boot=None, seed=None):
    """Gain and headroom by family and split, the unit of the family figure.

    Intervals use the SAME resampling scheme as the split table - content domains and photograph
    identities jointly - so a family's interval and the pool's interval are comparable. A family
    with fewer cells gets a wider interval rather than a hidden one. Columns added, none changed.
    """
    b = boot or {}
    scheme = b.get("scheme", SCHEME)
    n_boot = n_boot or b.get("n_boot") or (S.N_BOOT if scheme == "joint" else G.N_BOOT)
    seed = b.get("seed") if seed is None else seed
    n_photo = b.get("n_photo")
    rows = []

    if scheme == "joint":
        if not n_photo:
            n_photo = int(max(blk[:, 6].max() for per in records.values() for blk in per)) + 1
        rng = np.random.default_rng(S.SEED if seed is None else seed)
        nd = len(next(iter(records.values())))
        di = rng.integers(0, nd, size=(n_boot, nd))
        ii = rng.integers(0, n_photo, size=(n_boot, n_photo))
    else:
        rng = np.random.default_rng(seed or G.BOOTSTRAP_SEED)

    for (split, tb), per_dom in records.items():
        Aall = np.concatenate(per_dom)
        if scheme == "joint":
            sg, sh, c = _joint_sufficient(per_dom, n_photo, len(G.FAMILY_ORDER))
            idx = (di[:, :, None], ii[:, None, :])
            Gs = sg[idx].sum((1, 2)); Hs = sh[idx].sum((1, 2)); Cs = sg[idx].shape and c[idx].sum((1, 2))
        for i, f in enumerate(G.FAMILY_ORDER):
            m = Aall[:, 0] == i
            if not m.any():
                continue
            if scheme == "joint":
                ok = Cs[:, i] > 0
                dg = Gs[ok, i] / Cs[ok, i]
                dh = Hs[ok, i] / Cs[ok, i]
                n_units = int(len(per_dom) * n_photo)
            else:
                per_domain = np.array([[blk[blk[:, 0] == i, 1].mean(),
                                        blk[blk[:, 0] == i, 2].mean()]
                                       for blk in per_dom if (blk[:, 0] == i).any()])
                j = rng.integers(0, len(per_domain), size=(n_boot, len(per_domain)))
                dg = per_domain[j, 0].mean(1); dh = per_domain[j, 1].mean(1)
                n_units = int(len(per_domain))
            glo, ghi = A.ci(dg); hlo, hhi = A.ci(dh)
            rows.append(dict(protocol="halves" if use_halves else "unified", toolbox=tb,
                             split=split, family=f, gain=float(Aall[m, 1].mean()),
                             lo=glo, hi=ghi,
                             headroom=float(Aall[m, 2].mean()),
                             headroom_lo=hlo, headroom_hi=hhi,
                             recovered=float(Aall[m, 1].mean() / Aall[m, 2].mean())
                             if Aall[m, 2].mean() != 0 else float("nan"),
                             n_domains=int(len(per_dom)), n_resampling_units=n_units,
                             n=int(m.sum()),
                             bootstrap=("domains and photographs jointly" if scheme == "joint"
                                        else "content domains only (frozen line)"),
                             level_ordering=b.get("ordering",
                                                  "severity" if SEVERITY_ORDER else "parameter"),
                             bootstrap_n=int(n_boot),
                             bootstrap_seed=int(S.SEED if (seed is None and scheme == "joint")
                                                else (seed or G.BOOTSTRAP_SEED))))
    return pd.DataFrame(rows)
