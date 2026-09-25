#!/usr/bin/env python3
"""Regression tests for the condition masks. Run directly or under pytest.

    python discrete_z13/test_condition_masks.py

Why this file exists: `has_impulse` was once implemented as a prefix match on the condition name
(`"sp_" in c or c.startswith("sp")`). That call classified `speckle_15` - signal-dependent noise -
as impulse, and missed the four impulse mixtures, whose display names carry `SP5` with no
underscore. The impulse ablation therefore dropped the wrong conditions, and nothing failed.
Masks are derived from the generator now; these tests are what keeps them there.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "zerotrain_zoo", "src"))

import fpcore as F                                                   # noqa: E402
import z13_analysis as Z                                             # noqa: E402

NOVEL_IMPULSE = ["sp_8pct", "G25+SP5_p03", "G25+SP5_p06",
                 "annular+SP5_p03", "annular+SP5_p06"]


def test_declaration_matches_generator():
    Z.check_condition_masks()


def test_impulse_set_over_all_conditions():
    got = sorted(c for c, m in zip(F.COND_NAMES, Z.has_impulse(F.COND_NAMES)) if m)
    assert got == sorted(NOVEL_IMPULSE + ["sp_5pct"]), got


def test_speckle_is_not_impulse():
    for c in ("speckle_10", "speckle_20", "speckle_15"):
        assert not Z.has_impulse([c])[0], c
        assert F.FAMILY[c] == "signal_dep", c


def test_every_impulse_mixture_is_caught():
    for c in NOVEL_IMPULSE:
        assert Z.has_impulse([c])[0], c


def test_the_ablation_drops_five_of_twenty_six():
    novel = [c for c in F.NOVEL_NAMES]
    assert len(novel) == 26, len(novel)
    assert int(Z.has_impulse(novel).sum()) == 5


def test_mixture_components_are_library_conditions():
    for name, parts in F.MIXTURE_COMPONENTS.items():
        assert name in F.MIXTURE, name
        for p in parts:
            assert p in F.LIBRARY, (name, p)


def test_unknown_condition_raises():
    try:
        Z.has_impulse(["not_a_condition"])
    except RuntimeError:
        return
    raise AssertionError("an unknown condition name must not be silently classified")


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"PASS {name}")
            except Exception as exc:
                failed += 1; print(f"FAIL {name}: {exc}")
    print("all masks verified" if not failed else f"{failed} FAILURES")
    sys.exit(1 if failed else 0)
