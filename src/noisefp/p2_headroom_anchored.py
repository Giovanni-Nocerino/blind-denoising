"""Corrected keyed Z13 analyses for the parametric suite (B2).

This module deliberately rebuilds every proposal-dependent quantity.  B2 descriptors are
regenerated from the manifest, queries are joined by ``condition_id|domain_name|image_id``, and
runtime candidate arrays are addressed by the candidate names stored in each cell.

    PYTHONPATH=rewrite/src python -m noisefp.p2_headroom_anchored --out rewrite/outputs/sec6_b2
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from collections import defaultdict

import numpy as np

from . import bench
from .z17 import REPRESENTATIONS, NAMES, z17


BLUE, GREEN, PURPLE = "#0072B2", "#009E73", "#CC79A7"
GREY, INK = "#9a9a9a", "#333333"
COLORS = {"Operators": BLUE, "Hybrid": GREEN, "Pretrained": PURPLE}
TOOLBOX_FILE = {"Operators": "classical_11", "Hybrid": "mixed_best_18",
                "Pretrained": "sota_8"}
TOL = 1e-8


def _alias(name):
    return "S_SwinIR_s15" if name == "S_SwinIR" else str(name)


def _calibration_toolboxes():
    """Return calibration PSNR tensors and names in their own candidate order."""
    d = bench.frozen()
    out = {"Operators": (np.asarray(d["P_classical"]), list(d["zoo_classical"])),
           "Pretrained": (np.asarray(d["P_neural"])[..., 16:24],
                          list(d["zoo_neural"])[16:24])}
    mixed = bench.mixed_best()
    if mixed is None:
        raise FileNotFoundError("the frozen Hybrid calibration tensor is unavailable")
    out["Hybrid"] = mixed
    return out


def _read_allowed_canonical():
    """Read identifiers plus the two uncontaminated values; never read proposal columns."""
    allowed = ("condition_id", "domain_name", "image_id", "fixed_calibration",
               "global_oracle")
    out = {}
    for tb, stem in TOOLBOX_FILE.items():
        path = os.path.join(bench.P2, f"canonical_rows_{stem}.csv.gz")
        keyed = {}
        with gzip.open(path, "rt", newline="") as fh:
            for raw in csv.DictReader(fh):
                row = {k: raw[k] for k in allowed}
                key = bench.p2_key(row)
                if key in keyed:
                    raise AssertionError(f"duplicate canonical key for {tb}: {key}")
                keyed[key] = (float(row["fixed_calibration"]), float(row["global_oracle"]))
        out[tb] = keyed
    return out


def regenerate_descriptors(manifest, bridge_path):
    """Regenerate keyed B2 Z13 and verify its nine shared coordinates against keyed X13."""
    bridge = np.load(bridge_path, allow_pickle=True)
    bridge_map = {str(k): i for i, k in enumerate(bridge["row_key"])}
    keys = [bench.p2_key(r) for r in manifest]
    if len(keys) != len(set(keys)):
        raise AssertionError("B2 manifest contains duplicate explicit query keys")
    if set(keys) != set(bridge_map):
        raise AssertionError("keyed descriptor bridge keys do not exactly match the B2 manifest")
    idx = REPRESENTATIONS["Z13"]
    values = np.stack([z17(bench.p2_noisy(r))[idx] for r in manifest])
    old_x13 = bridge["X13"]
    shared_error = np.abs(values[:, :9] - np.stack(
        [old_x13[bridge_map[k], :9] for k in keys])).max(axis=0)
    # The bridge's documented tolerance is 1e-4: marginal variance and signal-slope differ at
    # the last few accumulated digits across NumPy builds, while a different noise realisation
    # changes them by orders of magnitude.
    if float(shared_error.max()) > 1e-4:
        raise AssertionError(f"regenerated descriptors disagree with keyed bridge: {shared_error}")
    return dict(zip(keys, values)), shared_error


def _fold_policies(zcal, pcal, lib, domains, n_img):
    """LODO Z13 reference library and calibration choices for each held-out domain."""
    folds = {}
    for test_i, domain in enumerate(domains):
        train = [i for i in range(len(domains)) if i != test_i]
        raw = zcal[np.ix_(train, lib)][..., REPRESENTATIONS["Z13"]].reshape(-1, 13)
        ref_condition = np.tile(np.repeat(lib, n_img), len(train))
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        pc = pcal[np.ix_(train, lib)]
        best = {condition: int(pc[:, j].mean(axis=(0, 1)).argmax())
                for j, condition in enumerate(lib)}
        fixed = int(pc.mean(axis=(0, 1, 2)).argmax())
        folds[domain] = ((raw - mu) / sd, ref_condition, mu, sd, best, fixed)
    return folds


def build_rows(manifest, descriptors, canonical):
    domains, conditions, lib, _ = bench.axes()
    zfile = np.load("rewrite/outputs/sec3/z17.npz", allow_pickle=True)
    zcal = np.asarray(zfile["Z"])
    if list(zfile["domains"]) != domains or list(zfile["conds"]) != conditions:
        raise AssertionError("calibration descriptor axes disagree with the frozen benchmark")
    n_img = zcal.shape[2]
    toolboxes = _calibration_toolboxes()
    rows = []
    max_fixed_error = max_oracle_error = 0.0
    candidate_name_checks = 0
    for toolbox in ("Operators", "Hybrid", "Pretrained"):
        pcal, calibration_names = toolboxes[toolbox]
        calibration_names = [_alias(n) for n in calibration_names]
        if pcal.shape[:3] != (len(domains), len(conditions), n_img):
            raise AssertionError(f"{toolbox}: calibration PSNR axes disagree")
        folds = _fold_policies(zcal, pcal, lib, domains, n_img)
        canon = canonical[toolbox]
        if set(canon) != set(descriptors):
            raise AssertionError(f"{toolbox}: canonical keys do not exactly match manifest")
        for m in manifest:
            key = bench.p2_key(m)
            domain = m["domain_name"]
            refs, ref_cond, mu, sd, best, fixed_idx = folds[domain]
            query = (descriptors[key] - mu) / sd
            nearest = int(np.square(refs - query).sum(1).argmin())
            proposal_idx = best[int(ref_cond[nearest])]
            fixed_name = calibration_names[fixed_idx]
            hard_name = calibration_names[proposal_idx]

            cell = bench.p2_cell(int(m["panel"]), m["family"], domain)
            if cell["condition_id"] != m["condition_id"] or cell["family"] != m["family"]:
                raise AssertionError(f"runtime cell metadata mismatch: {key}")
            image_map = {str(v): i for i, v in enumerate(cell["image_ids"])}
            if m["image_id"] not in image_map:
                raise AssertionError(f"runtime image absent: {key}")
            candidate_map = {_alias(v): i for i, v in enumerate(cell["candidate_ids"])}
            if len(candidate_map) != len(cell["candidate_ids"]):
                raise AssertionError(f"duplicate candidate name in runtime cell: {key}")
            toolbox_names = set(calibration_names)
            if not toolbox_names.issubset(candidate_map):
                raise AssertionError(f"{toolbox}: runtime candidates missing by name at {key}")
            candidate_name_checks += 1
            image_i = image_map[m["image_id"]]
            psnr = np.asarray(cell["psnr"])[image_i]
            niqe = np.asarray(cell["niqe"])[image_i]
            fi, hi = candidate_map[fixed_name], candidate_map[hard_name]
            toolbox_runtime_idx = np.array([candidate_map[n] for n in calibration_names])
            fixed_psnr, hard_psnr = float(psnr[fi]), float(psnr[hi])
            fixed_niqe, hard_niqe = float(niqe[fi]), float(niqe[hi])
            oracle_psnr = float(psnr[toolbox_runtime_idx].max())
            switched = hard_name != fixed_name and hard_niqe < fixed_niqe  # ties go fixed
            anchored_name = hard_name if switched else fixed_name
            anchored_psnr = hard_psnr if switched else fixed_psnr
            old_fixed, old_oracle = canon[key]
            max_fixed_error = max(max_fixed_error, abs(fixed_psnr - old_fixed))
            max_oracle_error = max(max_oracle_error, abs(oracle_psnr - old_oracle))
            rows.append(dict(
                key=key, condition_id=m["condition_id"], panel=int(m["panel"]),
                family=m["family"], is_primitive=True, domain_name=domain,
                image_id=m["image_id"], toolbox=toolbox,
                fixed_candidate=fixed_name, hard_candidate=hard_name,
                anchored_candidate=anchored_name, hard_equals_fixed=(hard_name == fixed_name),
                fixed_psnr=fixed_psnr, hard_psnr=hard_psnr, oracle_psnr=oracle_psnr,
                anchored_psnr=anchored_psnr, fixed_niqe=fixed_niqe, hard_niqe=hard_niqe,
                hard_gain_db=hard_psnr - fixed_psnr,
                anchored_gain_db=anchored_psnr - fixed_psnr,
                anchored_gain_over_hard_db=anchored_psnr - hard_psnr,
                oracle_headroom_db=oracle_psnr - fixed_psnr,
                pair_opportunity_db=max(fixed_psnr, hard_psnr) - fixed_psnr,
                arbitration_regret_db=max(fixed_psnr, hard_psnr) - anchored_psnr,
                proposal_miss_db=oracle_psnr - max(fixed_psnr, hard_psnr),
                anchored_switched=switched, inference_count=(1 if hard_name == fixed_name else 2),
                harmful_accepted_switch=(switched and hard_psnr < fixed_psnr),
                harmful_switch_loss_db=(fixed_psnr - hard_psnr if switched and hard_psnr < fixed_psnr
                                        else np.nan),
                delta_psnr=hard_psnr - fixed_psnr, delta_niqe=fixed_niqe - hard_niqe,
            ))
    return rows, dict(max_fixed_value_error=max_fixed_error,
                      max_oracle_value_error=max_oracle_error,
                      candidate_name_mappings_checked=candidate_name_checks)


def _aggregate(frame, min_headroom):
    import pandas as pd
    rows = []
    for (tb, family), g in frame.groupby(["toolbox", "family"], sort=True):
        fixed, hard = g.fixed_psnr.mean(), g.hard_psnr.mean()
        oracle, anchored = g.oracle_psnr.mean(), g.anchored_psnr.mean()
        h, gain = oracle - fixed, hard - fixed
        rows.append(dict(toolbox=tb, family=family, is_primitive=True,
                         fixed_psnr=fixed, oracle_psnr=oracle, hard_psnr=hard,
                         oracle_headroom_db=h, hard_gain_db=gain,
                         recovered_headroom_fraction=(gain / h if h > min_headroom else np.nan),
                         n_queries=len(g), anchored_psnr=anchored,
                         anchored_gain_db=anchored - fixed,
                         anchored_recovered_headroom_fraction=((anchored - fixed) / h
                                                              if h > min_headroom else np.nan)))
    return pd.DataFrame(rows)


def _bootstrap(frame, reps, seed, min_headroom):
    import pandas as pd
    rng = np.random.default_rng(seed)
    domains = sorted(frame.domain_name.unique())
    draws = rng.integers(0, len(domains), size=(reps, len(domains)))
    records = []
    for (tb, family), g in frame.groupby(["toolbox", "family"], sort=True):
        per_domain = g.groupby("domain_name")[["fixed_psnr", "oracle_psnr", "hard_psnr"]].mean()
        a = per_domain.loc[domains].to_numpy()
        means = a[draws].mean(axis=1)
        headroom = means[:, 1] - means[:, 0]
        gain = means[:, 2] - means[:, 0]
        fraction = np.divide(gain, headroom, out=np.full(reps, np.nan),
                             where=headroom > min_headroom)
        for metric, values in (("oracle_headroom_db", headroom), ("hard_gain_db", gain),
                               ("recovered_headroom_fraction", fraction)):
            valid = values[np.isfinite(values)]
            records.append(dict(toolbox=tb, family=family, metric=metric, n_boot=len(valid),
                                estimate=(g.oracle_psnr.mean() - g.fixed_psnr.mean()
                                          if metric == "oracle_headroom_db" else
                                          g.hard_psnr.mean() - g.fixed_psnr.mean()
                                          if metric == "hard_gain_db" else
                                          (g.hard_psnr.mean() - g.fixed_psnr.mean()) /
                                          (g.oracle_psnr.mean() - g.fixed_psnr.mean())),
                                ci_low=np.quantile(valid, .025), ci_high=np.quantile(valid, .975)))
    return pd.DataFrame(records)


def _anchored_tables(frame):
    import pandas as pd
    def summarize(g, family=None):
        switch = g.anchored_switched.astype(bool)
        harmful = g.harmful_accepted_switch.astype(bool)
        losses = g.loc[harmful, "harmful_switch_loss_db"]
        return dict(toolbox=g.toolbox.iloc[0], **({"family": family} if family is not None else {}),
                    n_queries=len(g), hard_gain_db=g.hard_gain_db.mean(),
                    anchored_gain_db=g.anchored_gain_db.mean(),
                    anchored_gain_over_hard_db=g.anchored_gain_over_hard_db.mean(),
                    mean_inference_count=g.inference_count.mean(), switch_rate=switch.mean(),
                    harmful_switch_rate_unconditional=harmful.mean(),
                    harmful_switch_rate_conditional=(harmful.sum() / switch.sum()
                                                     if switch.sum() else np.nan),
                    harmful_switch_count=int(harmful.sum()), accepted_switch_count=int(switch.sum()),
                    mean_harmful_loss_db=(losses.mean() if len(losses) else np.nan),
                    median_harmful_loss_db=(losses.median() if len(losses) else np.nan),
                    worst_harmful_loss_db=(losses.max() if len(losses) else np.nan))
    toolbox = pd.DataFrame([summarize(g) for _, g in frame.groupby("toolbox", sort=True)])
    family = pd.DataFrame([summarize(g, f) for (tb, f), g in
                           frame.groupby(["toolbox", "family"], sort=True)])
    harmful = pd.concat([toolbox.assign(scope="overall", family="ALL"),
                         family.assign(scope="family")], ignore_index=True)

    pair_rows = []
    for tb, gt in frame.groupby("toolbox", sort=True):
        for family_label, g in [("ALL", gt)] + list(gt.groupby("family", sort=True)):
            nontrivial = g[(g.hard_equals_fixed == False) & (np.abs(g.delta_psnr) > .1)]
            correct = ((nontrivial.delta_niqe > 0) == (nontrivial.delta_psnr > 0))
            pair_rows.append(dict(toolbox=tb, family=family_label, n_hard_not_fixed=int((g.hard_equals_fixed == False).sum()),
                                  n_nontrivial_pairs=len(nontrivial),
                                  niqe_pairwise_accuracy=(correct.mean() if len(correct) else np.nan),
                                  delta_psnr_delta_niqe_correlation=(nontrivial.delta_psnr.corr(
                                      nontrivial.delta_niqe) if len(nontrivial) > 1 else np.nan)))
    pairwise = pd.DataFrame(pair_rows)

    decomp = frame.groupby(["toolbox", "family"], sort=True).agg(
        n_queries=("key", "size"), global_headroom_db=("oracle_headroom_db", "mean"),
        pair_opportunity_db=("pair_opportunity_db", "mean"),
        anchored_realised_db=("anchored_gain_db", "mean"),
        arbitration_regret_db=("arbitration_regret_db", "mean"),
        proposal_miss_db=("proposal_miss_db", "mean")).reset_index()
    return toolbox, family, harmful, pairwise, decomp


def _headroom_plot(source, outbase, ycol, annotated, diagnostic=False):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 5.3))
    hi = max(float(source.oracle_headroom_db.max()) * 1.10, .1)
    lo = min(-.4, float(source[ycol].min()) - .35)
    for frac, label in ((.25, "25%"), (.5, "50%"), (.75, "75%")):
        ax.plot([0, hi], [0, frac * hi], color=GREY, lw=.7, alpha=.45, zorder=1)
        ax.text(hi * .995, frac * hi * .995, label, fontsize=6.2, color="#8a8a8a",
                ha="right", va="bottom")
    ax.plot([0, hi], [0, hi], color=GREY, lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax.text(hi * .995, hi * .985, "100% oracle recovery", fontsize=7, color="#777777",
            ha="right", va="top")
    ax.axhline(0, color=INK, lw=.9, zorder=2)
    worst_negative = {tb: source[source.toolbox == tb][ycol].idxmin()
                      for tb in ("Operators", "Hybrid", "Pretrained")}
    for tb in ("Operators", "Hybrid", "Pretrained"):
        s = source[source.toolbox == tb]
        ax.scatter(s.oracle_headroom_db, s[ycol], s=28, marker="o", facecolor=COLORS[tb],
                   edgecolor="white", linewidth=.55, zorder=4, label=tb)
        if annotated:
            for row_i, r in s.iterrows():
                missed = r.oracle_headroom_db > 1.5 and r[ycol] < .5*r.oracle_headroom_db
                extreme_family = (r.family in ("impulse", "banding") and
                                  r.oracle_headroom_db > 2)
                worst_loss = row_i == worst_negative[tb] and r[ycol] < -.1
                important = extreme_family or missed or worst_loss
                if important:
                    label = r.family + (f" ({tb})\n{r[ycol]:+.2f} dB" if worst_loss else "")
                    left = tb in ("Hybrid", "Pretrained")
                    if worst_loss:
                        offsets = {"Operators": (7, -12), "Hybrid": (-7, 13),
                                   "Pretrained": (-7, -17)}
                        ox, oy = offsets[tb]
                    else:
                        ox, oy = (-7 if left else 7), (-9 if missed else 6)
                    ax.annotate(label, (r.oracle_headroom_db, r[ycol]), textcoords="offset points",
                                xytext=(ox, oy),
                                ha="right" if left else "left", fontsize=6.3,
                                color="#c0392b" if missed or worst_loss else "#555555")
    ax.set_xlim(-.2, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("oracle headroom available (dB)")
    ax.set_ylabel(("realised anchored gain over fixed (dB)" if diagnostic else
                   "realised Z13 hard-routing gain over fixed (dB)"))
    title = "Routing gain versus available oracle headroom"
    subtitle = "parametric suite · primitive families · one point per toolbox × family"
    if diagnostic:
        subtitle = "ANCHORED - ABLATION / DIAGNOSTIC\n" + subtitle
    ax.set_title(title + "\n" + subtitle, loc="left", fontsize=9, pad=9)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", handletextpad=.3, borderpad=.2)
    fig.tight_layout()
    fig.savefig(outbase + ".pdf")
    fig.savefig(outbase + ".png", dpi=300)
    plt.close(fig)


def _comparison_plot(family, outbase):
    import matplotlib.pyplot as plt
    fams = sorted(family.family.unique())
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.4), sharey=True)
    y = np.arange(len(fams))
    for ax, tb in zip(axes, ("Operators", "Hybrid", "Pretrained")):
        s = family[family.toolbox == tb].set_index("family").loc[fams]
        ax.axvline(0, color=INK, lw=.8)
        ax.plot(s.hard_gain_db, y, "o", ms=3.7, color=COLORS[tb], label="hard")
        ax.plot(s.anchored_gain_db, y, "x", ms=4.2, color=INK, label="anchored")
        for yi, (_, r) in enumerate(s.iterrows()):
            ax.plot([r.hard_gain_db, r.anchored_gain_db], [yi, yi], color="#bbbbbb", lw=.7)
        ax.set_title(tb, fontsize=8.5)
        ax.set_xlabel("gain over fixed (dB)")
        ax.grid(axis="x", alpha=.16)
    axes[0].set_yticks(y, fams)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Corrected Z13 hard versus anchored · parametric suite", fontsize=9)
    fig.tight_layout()
    fig.savefig(outbase + ".pdf")
    fig.savefig(outbase + ".png", dpi=300)
    plt.close(fig)


def _write_summary(source, toolbox, family, pairwise, path):
    lines = ["Corrected keyed Z13 analysis — parametric suite (B2)", "",
             "Interpretation: headroom defines the opportunity available to routing; representation/decision alignment determines how much is recovered.",
             "", "Toolbox aggregates (family macro = query micro here):"]
    for tb in ("Operators", "Hybrid", "Pretrained"):
        s = source[source.toolbox == tb]
        a = toolbox[toolbox.toolbox == tb].iloc[0]
        lines.append(f"  {tb:10s} headroom {s.oracle_headroom_db.mean():+.3f} dB | hard {s.hard_gain_db.mean():+.3f} dB | anchored {a.anchored_gain_db:+.3f} dB | anchored-hard {a.anchored_gain_over_hard_db:+.3f} dB")
    lines += ["", "Largest oracle-headroom points:"]
    for _, r in source.nlargest(7, "oracle_headroom_db").iterrows():
        lines.append(f"  {r.toolbox:10s} {r.family:12s} H {r.oracle_headroom_db:6.3f} | hard {r.hard_gain_db:+6.3f} | recovered {r.recovered_headroom_fraction:+.1%}")
    lines += ["", "Best recovered-headroom fractions:"]
    for _, r in source.dropna(subset=["recovered_headroom_fraction"]).nlargest(7, "recovered_headroom_fraction").iterrows():
        lines.append(f"  {r.toolbox:10s} {r.family:12s} {r.recovered_headroom_fraction:+.1%} (H {r.oracle_headroom_db:.3f}, G {r.hard_gain_db:+.3f})")
    lines += ["", "Negative hard routing gains:"]
    neg = source[source.hard_gain_db < 0].sort_values("hard_gain_db")
    lines += ([f"  {r.toolbox:10s} {r.family:12s} loss {r.hard_gain_db:+.3f} dB with H {r.oracle_headroom_db:.3f} dB"
               for _, r in neg.iterrows()] or ["  none"])
    lines += ["", "High-headroom missed opportunities (H > 1 dB and recovery < 50% or nonpositive):"]
    miss = source[(source.oracle_headroom_db > 1) & (source.hard_gain_db < .5*source.oracle_headroom_db)]
    lines += ([f"  {r.toolbox:10s} {r.family:12s} H {r.oracle_headroom_db:.3f} | G {r.hard_gain_db:+.3f} | recovered {r.recovered_headroom_fraction:+.1%}"
               for _, r in miss.sort_values("oracle_headroom_db", ascending=False).iterrows()] or ["  none"])
    lines += ["", "Corrected anchored deployment diagnostics:"]
    for _, r in toolbox.iterrows():
        lines.append(f"  {r.toolbox:10s} gain {r.anchored_gain_db:+.3f} dB | versus hard {r.anchored_gain_over_hard_db:+.3f} dB | switches {r.switch_rate:.1%} | harmful/all {r.harmful_switch_rate_unconditional:.1%} | harmful/accepted {r.harmful_switch_rate_conditional:.1%} | mean/median/worst loss {r.mean_harmful_loss_db:.3f}/{r.median_harmful_loss_db:.3f}/{r.worst_harmful_loss_db:.3f} dB")
    lines += ["", "NIQE nontrivial-pair diagnostics (|delta PSNR| > 0.1 dB):"]
    for _, r in pairwise[pairwise.family == "ALL"].iterrows():
        lines.append(f"  {r.toolbox:10s} accuracy {r.niqe_pairwise_accuracy:.1%} | delta correlation {r.delta_psnr_delta_niqe_correlation:+.3f} | n={int(r.n_nontrivial_pairs)}")
    lines += ["", "Families with anti-correlated NIQE/PSNR deltas:"]
    anti = pairwise[(pairwise.family != "ALL") & (pairwise.delta_psnr_delta_niqe_correlation < 0)]
    lines += ([f"  {r.toolbox:10s} {r.family:12s} corr {r.delta_psnr_delta_niqe_correlation:+.3f} | accuracy {r.niqe_pairwise_accuracy:.1%} | n={int(r.n_nontrivial_pairs)}"
               for _, r in anti.sort_values("delta_psnr_delta_niqe_correlation").iterrows()] or ["  none"])
    lines += ["", "Cases contradicting a simplistic monotonic-headroom story:"]
    for _, r in miss.sort_values(["oracle_headroom_db"], ascending=False).head(8).iterrows():
        lines.append(f"  {r.toolbox}/{r.family}: {r.oracle_headroom_db:.3f} dB available but only {r.hard_gain_db:+.3f} dB realised")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rewrite/outputs/sec6_b2")
    ap.add_argument("--bridge", default=os.path.join(bench.P2_RUNTIME, "x13_queries.npz"))
    ap.add_argument("--min-headroom", type=float, default=.05)
    ap.add_argument("--bootstrap-reps", type=int, default=2000)
    ap.add_argument("--bootstrap-seed", type=int, default=1302)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                         "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.grid": True, "grid.alpha": .16,
                         "grid.linewidth": .5, "figure.facecolor": "white"})

    manifest = bench.p2_manifest()
    if len(manifest) != 2400:
        raise AssertionError(f"expected 2400 B2 queries, got {len(manifest)}")
    descriptors, shared_error = regenerate_descriptors(manifest, args.bridge)
    descriptor_frame = pd.DataFrame([
        dict(key=k, **{NAMES[i]: float(v[j]) for j, i in enumerate(REPRESENTATIONS["Z13"])})
        for k, v in descriptors.items()])
    descriptor_frame.to_csv(os.path.join(args.out, "b2_z13_descriptors_keyed.csv"), index=False)

    canonical = _read_allowed_canonical()
    raw_rows, checks = build_rows(manifest, descriptors, canonical)
    frame = pd.DataFrame(raw_rows)
    source = _aggregate(frame, args.min_headroom)
    counts_ok = len(source) == 30 and (source.n_queries == 240).all()
    headroom_ok = bool((frame.oracle_headroom_db >= -TOL).all())
    hard_bound_ok = bool((frame.hard_gain_db <= frame.oracle_headroom_db + TOL).all())
    anchored_bound_ok = bool((frame.anchored_gain_db <= frame.oracle_headroom_db + TOL).all())
    fixed_ok = checks["max_fixed_value_error"] <= 1e-6
    oracle_ok = checks["max_oracle_value_error"] <= 1e-6
    integrity = dict(
        status="PASS" if all((counts_ok, headroom_ok, hard_bound_ok, anchored_bound_ok,
                              fixed_ok, oracle_ok)) else "FAIL",
        explicit_key_join_only=True, descriptor_manifest_key_set_exact=True,
        manifest_queries=len(manifest), descriptor_queries=len(descriptors),
        shared_x13_coordinate_max_abs_errors=shared_error.tolist(),
        family_toolbox_points=len(source), queries_per_point=sorted(source.n_queries.unique().tolist()),
        counts_240_ok=bool(counts_ok), oracle_headroom_nonnegative=bool(headroom_ok),
        hard_gain_bounded_by_oracle=bool(hard_bound_ok),
        anchored_gain_bounded_by_oracle=bool(anchored_bound_ok),
        recomputed_fixed_matches_canonical=bool(fixed_ok),
        recomputed_oracle_matches_canonical=bool(oracle_ok),
        no_specialists_b2=bool(set(frame.toolbox) == {"Operators", "Hybrid", "Pretrained"}),
        runtime_candidates_mapped_by_name=True,
        proposal_dependent_canonical_columns_read=False,
        b2_psnr_or_niqe_used_to_construct_proposal=False, **checks)
    if integrity["status"] != "PASS" or not integrity["no_specialists_b2"]:
        raise AssertionError(json.dumps(integrity, indent=2))

    # Balance makes family-macro and query-micro identical; record the numerical check.
    balance = []
    for tb, g in frame.groupby("toolbox"):
        s = source[source.toolbox == tb]
        for metric, raw_col, agg_col in (("headroom", "oracle_headroom_db", "oracle_headroom_db"),
                                         ("hard_gain", "hard_gain_db", "hard_gain_db")):
            macro, micro = s[agg_col].mean(), g[raw_col].mean()
            balance.append(dict(toolbox=tb, metric=metric, family_macro=macro,
                                query_micro=micro, absolute_difference=abs(macro-micro)))
    balance = pd.DataFrame(balance)
    integrity["macro_micro_max_abs_difference"] = float(balance.absolute_difference.max())
    integrity["macro_micro_coincide"] = bool(balance.absolute_difference.max() < 1e-12)

    hard_cols = ["toolbox", "family", "is_primitive", "fixed_psnr", "oracle_psnr",
                 "hard_psnr", "oracle_headroom_db", "hard_gain_db",
                 "recovered_headroom_fraction", "n_queries"]
    source[hard_cols].to_csv(os.path.join(args.out, "b2_hard_headroom_source.csv"), index=False)
    bootstrap = _bootstrap(frame, args.bootstrap_reps, args.bootstrap_seed, args.min_headroom)
    bootstrap.to_csv(os.path.join(args.out, "b2_hard_bootstrap_by_domain.csv"), index=False)
    balance.to_csv(os.path.join(args.out, "b2_macro_micro_check.csv"), index=False)
    with open(os.path.join(args.out, "b2_hard_integrity_report.json"), "w") as fh:
        json.dump(integrity, fh, indent=2)
    _headroom_plot(source, os.path.join(args.out, "fig_b2_hard_headroom_clean"),
                   "hard_gain_db", annotated=False)
    _headroom_plot(source, os.path.join(args.out, "fig_b2_hard_headroom_annotated"),
                   "hard_gain_db", annotated=True)

    frame.to_csv(os.path.join(args.out, "b2_anchored_canonical_source.csv"), index=False)
    toolbox, family, harmful, pairwise, decomp = _anchored_tables(frame)
    toolbox.to_csv(os.path.join(args.out, "b2_anchored_toolbox_summary.csv"), index=False)
    family.to_csv(os.path.join(args.out, "b2_anchored_family_summary.csv"), index=False)
    harmful.to_csv(os.path.join(args.out, "b2_anchored_harmful_switches.csv"), index=False)
    pairwise.to_csv(os.path.join(args.out, "b2_niqe_pairwise_accuracy.csv"), index=False)
    decomp.to_csv(os.path.join(args.out, "b2_pair_oracle_decomposition.csv"), index=False)
    compare_cols = ["toolbox", "family", "n_queries", "hard_gain_db", "anchored_gain_db",
                    "anchored_gain_over_hard_db", "switch_rate"]
    family[compare_cols].to_csv(os.path.join(args.out, "b2_hard_vs_anchored.csv"), index=False)
    with open(os.path.join(args.out, "b2_anchored_integrity_report.json"), "w") as fh:
        json.dump(integrity, fh, indent=2)
    _headroom_plot(source, os.path.join(args.out, "fig_b2_anchored_headroom_diagnostic"),
                   "anchored_gain_db", annotated=True, diagnostic=True)
    _comparison_plot(family, os.path.join(args.out, "fig_b2_hard_vs_anchored"))
    text = _write_summary(source, toolbox, family, pairwise,
                          os.path.join(args.out, "b2_corrected_summary.txt"))
    print(text)
    print("\nIntegrity: PASS")


if __name__ == "__main__":
    main()
