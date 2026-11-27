"""The one aggregation and the one bootstrap. Every number in the paper comes through this file.

THE AGGREGATION, frozen 19 Sept 2026
    The unit is a CELL: one (content domain, photograph identity, condition). Every cell carries
    equal weight. A method's score is the mean of its PSNR over all cells of the evaluation set;
    a gain is the mean of the per-cell difference against the calibration-fixed candidate.
    No weighting by family, by condition count, or by anything else.

    The old draft carried three different aggregations for the same pool (+1.333 in the table,
    +1.083 "condition-micro", +1.95 "family-macro"). Only the cell mean above is reported.
    A family-macro average may still appear INSIDE the per-family figure, where each family is the
    unit by construction, and must be labelled there as such. It is never a headline number.

THE BOOTSTRAP
    Paired cluster bootstrap over content domains and photograph identities jointly: the 26-condition
    suite is held together inside a cell mean, then domains and image identities are resampled with
    replacement. Every arm is evaluated on the same resampled cells, so differences stay paired and
    the interval on a difference is the interval of the difference, never the overlap of two
    intervals. 5000 replicates, seed 20260915 - identical to the published discrete study, so the
    frozen numbers reproduce exactly.

    boot() consumes its random numbers in exactly the order z13_analysis.boot does. Do not
    "improve" the RNG usage: it would change every published interval by a few thousandths and make
    old and new tables silently incomparable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_BOOT = 5000
SEED = 20260915
CELL = ("domain", "image", "condition")


def boot(gains, n_boot: int = N_BOOT, seed: int = SEED, block: int = 500):
    """gains: (n_dom, n_img, n_cond, n_arm) -> (point estimate per arm, paired draws).

    The conditions are averaged first - they are the suite, not a resampling unit - and domains and
    image identities are then resampled jointly.
    """
    gains = np.asarray(gains, float)
    if gains.ndim != 4:
        raise ValueError(f"expected (n_dom, n_img, n_cond, n_arm), got {gains.shape}")
    rng = np.random.default_rng(seed)
    nd, ni = gains.shape[0], gains.shape[1]
    cell = gains.mean(2)                                      # (n_dom, n_img, n_arm)
    point = cell.mean(axis=(0, 1))
    di = rng.integers(0, nd, size=(n_boot, nd))
    ii = rng.integers(0, ni, size=(n_boot, ni))
    draws = np.empty((n_boot, gains.shape[-1]))
    for s in range(0, n_boot, block):                          # chunked only to bound memory
        e = min(s + block, n_boot)
        draws[s:e] = cell[di[s:e][:, :, None], ii[s:e][:, None, :]].mean(axis=(1, 2))
    return point, draws


def ci(d, lo: float = 2.5, hi: float = 97.5):
    """Percentile interval of a vector of bootstrap draws."""
    return float(np.percentile(d, lo)), float(np.percentile(d, hi))


def significant(d) -> bool:
    """True when the paired interval of a difference excludes zero."""
    lo, hi = ci(d)
    return not (lo <= 0.0 <= hi)


def compare(values, reference: str = "calibration-fixed", router: str | None = "Z13 1-NN routing",
            oracle: str | None = "oracle", calls: dict | None = None,
            n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """The standard arm table.

    values: {arm name -> array (n_dom, n_img, n_cond)} of PSNR, all on the same cells.
    Returns one row per arm: mean PSNR, gain over `reference`, its interval, the paired difference
    against `router` with its interval and whether it excludes zero, the share of cells where the
    arm equals the oracle, and the fraction of the oracle gap recovered.
    """
    names = list(values)
    if reference not in names:
        raise KeyError(f"the reference arm {reference!r} is not among {names}")
    A = np.stack([np.asarray(values[k], float) for k in names], -1)
    ref = A[..., names.index(reference)][..., None]
    point, draws = boot(A - ref, n_boot=n_boot, seed=seed)
    ri = names.index(router) if router in names else None
    oi = names.index(oracle) if oracle in names else None
    orc = A[..., oi] if oi is not None else None

    rows = []
    for i, k in enumerate(names):
        lo, hi = ci(draws[:, i]) if k != reference else (0.0, 0.0)
        row = dict(arm=k, calls=(calls or {}).get(k, ""), psnr=float(A[..., i].mean()),
                   gain=float(point[i]), lo=lo, hi=hi)
        if ri is not None and i != ri:
            d = draws[:, i] - draws[:, ri]
            dlo, dhi = ci(d)
            row.update(vs_router=float(d.mean()), vs_router_lo=dlo, vs_router_hi=dhi,
                       vs_router_sig=not (dlo <= 0 <= dhi))
        if orc is not None:
            row["equals_oracle"] = float((A[..., i] >= orc - 1e-9).mean())
            if point[oi] > 0:
                row["recovered"] = float(point[i] / point[oi])
        rows.append(row)
    return pd.DataFrame(rows)


def recovered_fraction(gain: float, oracle_gain: float) -> float:
    """Share of the oracle gap a method recovers. Reported beside the dB, never instead of it:
    a large share of a small gap (the general-purpose pool) is not a result."""
    return float(gain / oracle_gain) if oracle_gain else float("nan")


# ------------------------------------------------------------------ output
def _tex_escape(x: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        x = x.replace(a, b)
    return x


def _tex_cell(v, float_format: str) -> str:
    import numbers
    if v is None or (isinstance(v, float) and v != v):
        return "--"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, numbers.Number):
        return float_format % v
    return _tex_escape(str(v))


#: Presentation-layer coordinate names. The internal names are lookup keys - `NAMES13.index(...)`
#: is used in several places and a rename at the source breaks the run - so every rename lives
#: here and is applied once, on the way out, by `write()`. Both the CSV and the LaTeX table come
#: from the same call, and the figures read the CSV, so a figure and a table cannot disagree.
#:
#: `marg_skew` is displayed as `resid_skew` because it is the skewness of the four-phase residual,
#: not of the corruption: the residual is the difference of an exchangeable pair, so it is
#: symmetric and its expected skewness is zero for every noise law.
DISPLAY = {"marg_skew": "resid_skew"}


def _display(df: pd.DataFrame) -> pd.DataFrame:
    """Apply DISPLAY to column names and to the cells of every text column."""
    out = df.rename(columns=DISPLAY)
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].map(lambda v: DISPLAY.get(v, v) if isinstance(v, str) else v)
    return out


def write(df: pd.DataFrame, name: str, csv_dir="csv", tex_dir="tables", float_format="%.3f",
          caption: str | None = None, label: str | None = None) -> pd.DataFrame:
    """Write one table once, as CSV and as booktabs LaTeX, so no number is ever retyped.

    The LaTeX is built here rather than by pandas: `to_latex` pulls in a jinja2 version constraint
    that a scientific environment has no reason to satisfy, and a table that cannot be written is a
    number that gets retyped by hand.
    """
    import os
    os.makedirs(csv_dir, exist_ok=True); os.makedirs(tex_dir, exist_ok=True)
    df = _display(df)
    df.to_csv(os.path.join(csv_dir, f"{name}.csv"), index=False)

    num = [pd.api.types.is_numeric_dtype(df[c]) and df[c].dtype != bool for c in df.columns]
    lines = ["\\begin{tabular}{" + "".join("r" if n else "l" for n in num) + "}", "\\toprule",
             " & ".join(_tex_escape(str(c)) for c in df.columns) + " \\\\", "\\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(_tex_cell(v, float_format) for v in row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    body = "\n".join(lines) + "\n"
    if caption or label:
        head = "\\begin{table}[t]\n\\centering\n"
        if caption: head += f"\\caption{{{caption}}}\n"
        if label: head += f"\\label{{{label}}}\n"
        body = head + body + "\\end{table}\n"
    with open(os.path.join(tex_dir, f"{name}.tex"), "w") as fh:
        fh.write(body)
    return df


def fmt(point: float, lo: float, hi: float, digits: int = 3) -> str:
    """The paper's own notation for an estimate: +1.577 [+1.480, +1.671]."""
    return f"{point:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"
