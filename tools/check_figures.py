#!/usr/bin/env python3
"""Rebuild every figure from scratch and check that the set is exactly the paper's.

    python tools/check_figures.py

Deletes figures/, reruns the four builders and the six figure notebooks, then compares what
landed against EXPECTED. Anything missing or unexpected is an error; the pipeline figure is
reported separately because it needs a photograph that is not redistributed with this bundle.
"""
from __future__ import annotations
import os, subprocess, sys, shutil

FINAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(FINAL)

EXPECTED = {
    "fig1_sensitivity.pdf":       "01_fig_sensitivity",
    "fig2_geometry.pdf":          "02_fig_geometry",
    "fig3_arms.pdf":              "03_fig_arms",
    "fig4b_families.pdf":         "04_fig_decomposition",
    "fig5_parametric_splits.pdf": "05_fig_parametric",
    "fig7b_sidd_covering.pdf":    "07_fig_sidd",
    "fig8_pca_families.pdf":             "08_fig_pca",
    "fig8b_pca_families_behind.pdf":     "08_fig_pca",
    "fig8c_pca_families_no_mixtures.pdf": "08_fig_pca",
}
PIPELINE = "fig1_pipeline.pdf"          # needs PIPELINE_SOURCE, see tools/build_pipeline_figure.py
BUILDERS = ["build_fig_0127", "build_fig_03", "build_fig_04", "build_fig_05",
            "build_fig_08"]


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, (r.stderr or r.stdout).strip().splitlines()[-1:] or [""]


def main():
    kept = None
    if os.path.exists(os.path.join("figures", PIPELINE)):
        kept = open(os.path.join("figures", PIPELINE), "rb").read()
    shutil.rmtree("figures", ignore_errors=True)
    os.makedirs("figures", exist_ok=True)

    fail = []
    for b in BUILDERS:
        code, tail = run([sys.executable, f"tools/{b}.py"])
        print(f"  {'ok  ' if code == 0 else 'FAIL'}  tools/{b}.py")
        if code:
            fail.append(b); print("        " + tail[0])

    for nb in sorted(set(EXPECTED.values())):
        code, tail = run([sys.executable, "tools/run_nb.py", f"notebooks/{nb}.ipynb"])
        print(f"  {'ok  ' if code == 0 else 'FAIL'}  notebooks/{nb}.ipynb")
        if code:
            fail.append(nb); print("        " + tail[0])

    got = {f for f in os.listdir("figures") if f.endswith(".pdf")}
    missing = set(EXPECTED) - got
    extra = got - set(EXPECTED) - {PIPELINE}

    print()
    for f in sorted(EXPECTED):
        print(f"  {'present' if f in got else 'MISSING'}  {f}")
    if extra:
        print("\n  UNEXPECTED, nothing in the paper uses these:")
        for f in sorted(extra):
            print(f"    {f}")

    if kept is not None:
        open(os.path.join("figures", PIPELINE), "wb").write(kept)
        print(f"\n  restored  {PIPELINE}  (not rebuilt: needs PIPELINE_SOURCE)")
    else:
        print(f"\n  absent    {PIPELINE}  (needs PIPELINE_SOURCE to be rebuilt)")

    bad = fail or missing or extra
    print("\n" + ("FAILED" if bad else "OK - every figure rebuilt and the set is exactly the expected one"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
