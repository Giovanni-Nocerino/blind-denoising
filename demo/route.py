"""Route one image to a denoiser and apply it: the method of the paper, on your own photograph.

WHAT IT DOES
    1. computes D13 on the image you give it, with no reference and no knowledge of the noise;
    2. standardises it with the deploy table's z-score and finds its nearest neighbour among the
       4,200 calibration cells (ten content domains x fourteen conditions x thirty photographs);
    3. reads off the candidate with the highest mean PSNR on the retrieved condition;
    4. runs that candidate, if the pool is one that needs no checkpoints, and writes the result.

    Routing itself is pool-independent and costs milliseconds: step 1 is a handful of FFTs, step 2
    a nearest neighbour in thirteen dimensions. Only step 4 needs the denoisers themselves, which
    is why `classical_11` runs out of the box and the other three pools report their choice and
    stop: their members are network checkpoints that this repository does not ship.

WHAT IT IS NOT
    Not the paper's protocol. The paper routes under leave-one-domain-out folds and reports gains
    over 26 conditions the router never saw; this script is the deployed form of the same rule,
    fitted on all ten domains (see tools/build_deploy_table.py). Treat its output as a prediction,
    not as evidence. The input must be a genuinely noisy image: on a clean one the descriptor
    measures whatever the compression and the camera pipeline left behind, and the nearest
    calibration condition is meaningless.

USAGE
    python demo/route.py noisy.png                              route and denoise, write noisy_routed.png
    python demo/route.py noisy.png --out clean.png --panel p.png
    python demo/route.py noisy.png --pool sota_8                report the choice only
    python demo/route.py noisy.png --clean truth.png --oracle   score the choice against the pool
    python demo/route.py noisy.png --json                       machine-readable report on stdout
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "lib"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import d13_final                                                               # noqa: E402

TABLE = os.path.join(ROOT, "deploy", "routing_table.npz")

#: The pools whose members this repository can actually run. The rest are network checkpoints.
RUNNABLE = ("classical_11",)

POOL_LABEL = {"classical_11": "Classical", "specialists_14": "Specialists",
              "sota_8": "General-purpose", "mixed_best_18": "Hybrid"}


# ------------------------------------------------------------------ images
def load_image(path: str) -> np.ndarray:
    """(H,W) or (H,W,3) float64 in [0,255]. Alpha is dropped; a palette is expanded."""
    from PIL import Image
    im = Image.open(path)
    if im.mode in ("P", "PA"):
        im = im.convert("RGBA" if "A" in im.mode else "RGB")
    if im.mode in ("RGBA", "LA"):
        im = im.convert("RGB" if im.mode == "RGBA" else "L")
    if im.mode == "I;16":
        a = np.asarray(im, dtype=np.float64) / 257.0
        return a
    if im.mode not in ("L", "RGB"):
        im = im.convert("RGB")
    return np.asarray(im, dtype=np.float64)


def save_image(path: str, a: np.ndarray) -> None:
    from PIL import Image
    Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8)).save(path)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2))
    return float("inf") if mse == 0 else 10.0 * float(np.log10(255.0 ** 2 / mse))


# ------------------------------------------------------------------ routing
def table(path: str = TABLE):
    if not os.path.exists(path):
        raise SystemExit("deploy/routing_table.npz is missing; run "
                         "`python tools/build_deploy_table.py` once to build it")
    return np.load(path, allow_pickle=True)


def route(img: np.ndarray, pool: str, T=None) -> dict:
    """Retrieve the nearest calibration condition and the candidate it selects."""
    T = table() if T is None else T
    pools = [k[len("names__"):] for k in T.files if k.startswith("names__")]
    if pool not in pools:
        raise SystemExit(f"unknown pool {pool!r}; choose one of {', '.join(sorted(pools))}")

    z = d13_final.z13(img, scale=str(T["scale"]))
    q = (z - T["mu"]) / T["sd"]
    d = np.sqrt(((T["refs"] - q) ** 2).sum(-1))

    conds, ref_cond = [str(c) for c in T["lib_conditions"]], T["ref_cond"]
    per_cond = np.array([d[ref_cond == i].min() for i in range(len(conds))])
    order = per_cond.argsort()
    nearest = int(order[0])

    names, best = [str(n) for n in T[f"names__{pool}"]], T[f"best__{pool}"]
    perf = T[f"perf__{pool}"]
    k = int(best[nearest])
    runner = int(np.argsort(perf[nearest])[-2]) if perf.shape[1] > 1 else k
    return dict(
        pool=pool, pool_label=POOL_LABEL.get(pool, pool),
        condition=conds[nearest], distance=float(per_cond[nearest]),
        runner_up_condition=conds[int(order[1])], runner_up_distance=float(per_cond[int(order[1])]),
        candidate=names[k],
        candidate_margin_db=float(perf[nearest, k] - perf[nearest, runner]),
        runner_up_candidate=names[runner],
        fixed_candidate=names[int(T[f"fixed__{pool}"])],
        expected_gain_over_fixed_db=float(perf[nearest, k]
                                          - perf[nearest, int(T[f"fixed__{pool}"])]),
        descriptor=dict(zip([str(n) for n in T["coord_names"]], (float(v) for v in z))),
        ranking=[(conds[int(i)], float(per_cond[int(i)])) for i in order[:5]],
        runnable=pool in RUNNABLE, candidates=names)


# ------------------------------------------------------------------ denoising
def zoo():
    import fpcore
    return fpcore.build_zoo(fast=True)


def apply_denoiser(img: np.ndarray, name: str, z=None) -> np.ndarray:
    """Run one classical candidate. Colour images are denoised channel by channel, which is the
    convention the benchmark's colour arm uses as well (src/rgbnoise.py)."""
    z = zoo() if z is None else z
    if name not in z:
        raise SystemExit(f"{name} is not a classical candidate this repository can run")
    fn = z[name]
    if img.ndim == 2:
        return np.clip(fn(img), 0, 255)
    return np.stack([np.clip(fn(img[..., c]), 0, 255) for c in range(img.shape[-1])], -1)


def oracle(img: np.ndarray, clean: np.ndarray, names) -> list:
    z = zoo()
    out = []
    for n in names:
        if n in z:
            out.append((n, psnr(clean, apply_denoiser(img, n, z))))
    return sorted(out, key=lambda t: -t[1])


# ------------------------------------------------------------------ panel
def panel(path: str, noisy: np.ndarray, routed: np.ndarray, r: dict, clean=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ims = [(noisy, "input")] + ([(clean, "reference")] if clean is not None else []) \
        + [(routed, f"routed: {r['candidate']}")]
    fig, ax = plt.subplots(1, len(ims), figsize=(4.2 * len(ims), 4.4))
    for a, (im, t) in zip(np.atleast_1d(ax), ims):
        a.imshow(np.clip(im, 0, 255).astype(np.uint8), cmap=None if im.ndim == 3 else "gray",
                 vmin=None if im.ndim == 3 else 0, vmax=None if im.ndim == 3 else 255)
        if clean is not None and t != "reference":
            t += f"   {psnr(clean, im):.2f} dB"
        a.set_title(t, fontsize=10)
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{r['pool_label']} pool - nearest calibration condition: {r['condition']} "
                 f"(d = {r['distance']:.2f})", fontsize=10)
    # tight_layout ignores the suptitle, which then lands on the axes titles whenever the panels
    # are tall relative to the figure, as they are for square images. Reserve the strip explicitly.
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ CLI
def main(argv=None):
    p = argparse.ArgumentParser(description="Blind denoiser selection without noise identification.")
    p.add_argument("image", help="the noisy image")
    p.add_argument("--pool", default="classical_11",
                   help="classical_11 (default, runnable) | specialists_14 | sota_8 | mixed_best_18")
    p.add_argument("--out", help="where to write the denoised image "
                                 "(default: <image>_routed.png; '-' to skip)")
    p.add_argument("--panel", help="also write a side-by-side panel to this path")
    p.add_argument("--clean", help="a reference image, if you have one, to score the choice")
    p.add_argument("--oracle", action="store_true",
                   help="with --clean, also run every candidate in the pool and report the best")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    a = p.parse_args(argv)

    img = load_image(a.image)
    r = route(img, a.pool)
    clean = load_image(a.clean) if a.clean else None
    if clean is not None and clean.shape != img.shape:
        raise SystemExit(f"the reference is {clean.shape} and the input {img.shape}")

    routed = None
    if r["runnable"]:
        routed = apply_denoiser(img, r["candidate"])
        out = a.out or os.path.splitext(a.image)[0] + "_routed.png"
        if out != "-":
            save_image(out, routed)
            r["written"] = out
        if a.panel:
            panel(a.panel, img, routed, r, clean)
            r["panel"] = a.panel

    if clean is not None:
        r["psnr_input_db"] = psnr(clean, img)
        if routed is not None:
            r["psnr_routed_db"] = psnr(clean, routed)
            r["psnr_fixed_db"] = psnr(clean, apply_denoiser(img, r["fixed_candidate"]))
            if a.oracle:
                o = oracle(img, clean, r["candidates"])
                r["oracle"] = o
                r["psnr_oracle_db"] = o[0][1]
                r["gap_to_oracle_db"] = o[0][1] - r["psnr_routed_db"]

    if a.json:
        print(json.dumps(r, indent=2))
        return r

    w = 26
    print(f"{'image':<{w}}{os.path.basename(a.image)}  {img.shape}")
    print(f"{'pool':<{w}}{r['pool_label']} ({r['pool']})")
    print(f"{'nearest condition':<{w}}{r['condition']}   d = {r['distance']:.3f}"
          f"   (next: {r['runner_up_condition']}, d = {r['runner_up_distance']:.3f})")
    print(f"{'selected denoiser':<{w}}{r['candidate']}"
          f"   +{r['candidate_margin_db']:.2f} dB over {r['runner_up_candidate']} on that condition")
    print(f"{'vs no routing':<{w}}{r['fixed_candidate']} would be the single fixed choice"
          f"   ({r['expected_gain_over_fixed_db']:+.2f} dB expected)")
    if "psnr_input_db" in r:
        print(f"{'PSNR input':<{w}}{r['psnr_input_db']:.2f} dB")
    if "psnr_routed_db" in r:
        print(f"{'PSNR routed':<{w}}{r['psnr_routed_db']:.2f} dB"
              f"   (fixed: {r['psnr_fixed_db']:.2f} dB)")
    if "psnr_oracle_db" in r:
        print(f"{'PSNR best in pool':<{w}}{r['psnr_oracle_db']:.2f} dB on {r['oracle'][0][0]}"
              f"   gap {r['gap_to_oracle_db']:.2f} dB")
    if "written" in r:
        print(f"{'written':<{w}}{r['written']}")
    if "panel" in r:
        print(f"{'panel':<{w}}{r['panel']}")
    if not r["runnable"]:
        print(f"\nThe {r['pool_label']} pool is a set of network checkpoints, which this "
              f"repository does not ship,\nso the choice above is reported and not applied. "
              f"Routing itself needed no checkpoint.")
    return r


if __name__ == "__main__":
    main()
