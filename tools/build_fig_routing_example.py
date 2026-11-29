"""Routing example over all 36 candidates (POST-FREEZE): the old Figure 2, redrawn against SCUNet.

    python tools/build_fig_routing_example.py score --weights <dir> --imagenette <root> [--device cuda]
    python tools/build_fig_routing_example.py render --imagenette <root>

POST-FREEZE, declared as such. Written on 13 November 2026 after reviewer q5fo noted that the
best overall denoiser of the classical pool, total variation, is a weak baseline. The example is
redrawn on the merged pool of 36 candidates (tools/merged_pool.py), whose best overall denoiser is
S_SCUNet_real in every fold. Same layout as the published figure: clean, noisy, best overall
denoiser, D13 routing, PSNR under each panel, one enlarged region.

THE CELLS. Withheld conditions with impulse noise, which no classifier label describes as a
mixture: salt-and-pepper at 8% and Gaussian sigma 25 mixed with 5% impulse. For each condition the
candidate images were the frozen cells routed to M_sp_5pct (the modal choice) whose gain over SCUNet
is closest to the condition median, so the example is typical rather than the best case; CELLS
lists the ones kept as options. The PSNR printed in the figure is the frozen tensor value.

`score` (GPU) rebuilds each cell exactly as the frozen run did (rgbnoise.apply_rgb, run_all seed),
runs S_SCUNet_real and M_sp_5pct, and stores the outputs. Two gates first: the classical median 3x3
on the rebuilt cell must equal the frozen PSNR to 1e-9 (same input), and each network must
reproduce its frozen PSNR (SCUNet within 0.10 dB, as in tools/general_new_conditions.py; the
specialist within 0.01 dB, as in tools/specialists_new_conditions.py).

`render` (CPU) recomputes the routing decision and the best overall denoiser of each cell's fold
from the frozen protocol, checks them against the stored outputs, and draws the figure.

Writes experiments/routing_example/outputs.npz (score) and figures/fig_routing_example_36.{pdf,png}
plus one single-row file per condition (render).
"""
from __future__ import annotations

import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpeg_conditions as J                                    # sets the working directory and paths
import loaders as L
import merged_pool as MP

OUT_DIR = os.path.join(J.FINAL, "experiments", "routing_example")
OUT = os.path.join(OUT_DIR, "outputs.npz")
FIXED, ROUTED = "S_SCUNet_real", "M_sp_5pct"
#: (condition, domain index, image index); the first of each condition is the default panel.
CELLS = [("sp_8pct", 2, 28), ("sp_8pct", 5, 3), ("sp_8pct", 9, 10), ("sp_8pct", 0, 25),
         ("G25+SP5_p03", 6, 16), ("G25+SP5_p03", 5, 6), ("G25+SP5_p03", 4, 28), ("G25+SP5_p03", 7, 24),
         ("G25+SP5_p06", 4, 14), ("G25+SP5_p06", 3, 6), ("G25+SP5_p06", 6, 17), ("G25+SP5_p06", 2, 3)]
TOL = {FIXED: 0.10, ROUTED: 0.01}


def frozen(D):
    Pu, un = MP.build_union(D)
    return Pu, un


def noisy_cell(D, imgs, cond, di, ii):
    import rgbnoise
    ci = [str(c) for c in D["conds"]].index(cond)
    im = imgs[di][ii]
    return im, rgbnoise.apply_rgb(im, cond, np.random.default_rng(J.seed_of(di, ci, ii))), ci


def score(a):
    import torch, munet
    import general_new_conditions as GN
    import specialists_new_conditions as SN
    import fpcore as F
    dev = torch.device(a.device)
    J.log(f"torch {torch.__version__}, device {a.device}")
    D = L.load_discrete(specialists="v2")
    Pu, un = frozen(D)
    Pc, cn = D["P"]["classical_11"]
    med = F.build_zoo(fast=True)["median_3"]
    imgs = {di: J.load_domain(a.imagenette, D["domains"][di]) for di in sorted({c[1] for c in CELLS})}

    import deepinv.models as M
    scunet = M.SCUNet(pretrained="download").to(dev).eval()
    spec, _ = munet.load(os.path.join(a.weights, f"{ROUTED}_v2.pt"), dev)
    run = {FIXED: lambda y: GN.apply_neural(scunet, None, 255., y, dev),
           ROUTED: lambda y: SN.denoise(spec.eval(), y[None], dev, 1)[0]}

    clean, noisy, outs, ps = [], [], {k: [] for k in run}, {k: [] for k in run}
    for cond, di, ii in CELLS:
        im, y, ci = noisy_cell(D, imgs, cond, di, ii)
        d_in = abs(J.psnr(im, np.stack([med(y[..., c]) for c in range(3)], -1)) - Pc[di, ci, ii, cn.index("median_3")])
        if d_in > 1e-9:
            raise SystemExit(f"input gate failed at {(cond, di, ii)}: |dPSNR| {d_in:.2e}")
        for k, f in run.items():
            o = np.clip(np.asarray(f(y), float), 0, 255)
            p = J.psnr(im, o)
            d = abs(p - Pu[di, ci, ii, un.index(k)])
            if d > TOL[k]:
                raise SystemExit(f"network gate failed: {k} at {(cond, di, ii)}, |dPSNR| {d:.4f} dB")
            outs[k].append(np.round(o).astype(np.uint8)); ps[k].append(p)
        J.log(f"{cond} {D['domains'][di]} {ii}: SCUNet {ps[FIXED][-1]:.2f}  {ROUTED} {ps[ROUTED][-1]:.2f}")
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez_compressed(OUT, cells=np.array([f"{c}|{d}|{i}" for c, d, i in CELLS]),
                        fixed=np.stack(outs[FIXED]), routed=np.stack(outs[ROUTED]),
                        psnr_fixed=np.array(ps[FIXED]), psnr_routed=np.array(ps[ROUTED]),
                        torch=torch.__version__, device=a.device)
    J.log(f"wrote {os.path.relpath(OUT, J.FINAL)}")


# ------------------------------------------------------------------ figure
LABEL = {"sp_8pct": "Impulse 8%", "G25+SP5_p03": "Gaussian + impulse", "G25+SP5_p06": "Gaussian + impulse"}
NAME = {FIXED: "SCUNet", ROUTED: "impulse specialist"}
BLUE = "#1f5fae"


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                                "font.serif": ["Times New Roman", "Times", "DejaVu Serif"]})
    import matplotlib.pyplot as plt
    return plt


def box_of(im, s=64):
    """The s x s window with the most detail (gradient energy), away from the inset corner."""
    g = np.abs(np.diff(im.mean(-1), axis=0))[:, :-1] + np.abs(np.diff(im.mean(-1), axis=1))[:-1]
    best, arg = -1, (0, 0)
    for yy in range(0, 256 - s, 8):
        for xx in range(0, 256 - s, 8):
            if xx < 120 and yy > 110:                          # under the inset
                continue
            v = g[yy:yy + s, xx:xx + s].sum()
            if v > best:
                best, arg = v, (xx, yy)
    return (*arg, s)


def panel(ax, img, box, frame=None):
    from matplotlib.patches import Rectangle
    u = np.clip(img, 0, 255).astype(np.uint8)
    x0, y0, s = box
    ax.imshow(u, extent=(0, 256, 256, 0))
    ax.add_patch(Rectangle((x0, y0), s, s, fill=False, ec="white", lw=1.4))
    ins = ax.inset_axes([0.0, 0.0, 0.44, 0.44])
    ins.imshow(u[y0:y0 + s, x0:x0 + s], interpolation="nearest")
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_edgecolor("white"); sp.set_linewidth(1.6)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(frame or "black"); sp.set_linewidth(2.4 if frame else .6)


def draw(sel, path):
    """sel: rows with clean, noisy, fixed, routed images, their PSNR, label, name_fixed, name_routed."""
    plt = _mpl()
    n = len(sel)
    fig, axs = plt.subplots(n, 4, figsize=(8.6, 2.3 * n + .3), squeeze=False,
                            gridspec_kw=dict(wspace=.12, hspace=.30))
    for r, R in enumerate(sel):
        box = R.get("box") or box_of(R["clean"])
        ims = (R["clean"], R["noisy"], R["fixed"], R["routed"])
        caps = ("", f"{R['p_noisy']:.2f} dB", f"{R['name_fixed']}\n{R['p_fixed']:.2f} dB",
                f"{R['name_routed']}\n{R['p_routed']:.2f} dB  ({R['p_routed'] - R['p_fixed']:+.2f})")
        for c in range(4):
            ax = axs[r, c]
            panel(ax, ims[c], box, frame=BLUE if c == 3 else None)
            ax.set_xlabel(caps[c], fontsize=9.5, color=BLUE if c == 3 else "black",
                          fontweight="bold" if c == 3 else "normal", labelpad=3)
            if r == 0:
                ax.set_title(("Clean", "Noisy", "Best overall denoiser", "D13 routing")[c], fontsize=11,
                             color=BLUE if c == 3 else "black", fontweight="bold" if c == 3 else "normal")
        axs[r, 0].set_ylabel(R["label"], fontsize=10.5)
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    J.log(f"wrote {path}.pdf/.png")


def rows_36(a):
    """The cells of CELLS as figure rows, every number checked against the frozen protocol."""
    D = L.load_discrete(specialists="v2")
    Pu, un = frozen(D)
    DD = dict(D, P=dict(D["P"], union_36=(Pu, un)))
    conds = [str(c) for c in D["conds"]]; novel = [conds[i] for i in D["novel"]]
    ch = MP.routed_choices(DD, "union_36")
    z = np.load(OUT, allow_pickle=True)
    stored = [tuple(s.split("|")) for s in z["cells"]]
    imgs = {di: J.load_domain(a.imagenette, D["domains"][di]) for di in sorted({c[1] for c in CELLS})}
    rows = []
    for k, (cond, di, ii) in enumerate(CELLS):
        if stored[k] != (cond, str(di), str(ii)):
            raise RuntimeError(f"outputs.npz cell {k} is {stored[k]}, expected {(cond, di, ii)}")
        f = L.fold(DD, "union_36", di)
        if f["fixed_name"] != FIXED:
            raise RuntimeError(f"fold {di}: best overall is {f['fixed_name']}")
        r = un[ch[di, ii, novel.index(cond)]]
        if r != ROUTED:
            raise RuntimeError(f"{(cond, di, ii)} is routed to {r}, not {ROUTED}")
        im, y, ci = noisy_cell(D, imgs, cond, di, ii)
        pf, pr = Pu[di, ci, ii, un.index(FIXED)], Pu[di, ci, ii, un.index(ROUTED)]
        for key, p in (("psnr_fixed", pf), ("psnr_routed", pr)):
            if abs(z[key][k] - p) > TOL[FIXED if key == "psnr_fixed" else ROUTED]:
                raise RuntimeError(f"{(cond, di, ii)}: stored {key} {z[key][k]:.3f} vs frozen {p:.3f}")
        rows.append(dict(cond=cond, domain=D["domains"][di], ii=ii, clean=im, noisy=np.clip(y, 0, 255),
                         fixed=z["fixed"][k], routed=z["routed"][k], label=LABEL[cond],
                         name_fixed=NAME[FIXED], name_routed=NAME[ROUTED],
                         p_noisy=J.psnr(im, np.clip(y, 0, 255)), p_fixed=pf, p_routed=pr))
    return rows


def render(a):
    rows = rows_36(a)
    first = {}
    for R in rows:
        first.setdefault(R["cond"], R)
    figs = os.path.join(J.FINAL, "figures")
    draw([first["sp_8pct"], first["G25+SP5_p03"]], os.path.join(figs, "fig_routing_example_36"))
    alt = os.path.join(OUT_DIR, "options")
    os.makedirs(alt, exist_ok=True)
    for R in rows:
        draw([R], os.path.join(alt, f"{R['cond'].replace('+', '_')}_{R['domain']}_{R['ii']}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score")
    sc.add_argument("--weights", required=True, help="folder holding M_<condition>_v2.pt")
    sc.add_argument("--imagenette", required=True)
    sc.add_argument("--device", default="cuda")
    rd = sub.add_parser("render")
    rd.add_argument("--imagenette", required=True)
    a = ap.parse_args()
    score(a) if a.cmd == "score" else render(a)
