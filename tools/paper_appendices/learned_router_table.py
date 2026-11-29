"""LaTeX rows for the learned-router tables of manuscript tables (POST-FREEZE).

Reads csv/learned_router.csv and csv/learned_router_union.csv (all eight variants, five pools) and the
matching *_selection.csv (the hyperparameter chosen in each of the 50 outer folds).

    python3 tools/paper_appendices/learned_router_table.py      # from the bundle root
"""
import os
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
rd = lambda f: pd.concat([pd.read_csv(os.path.join(ROOT, "csv", f"{f}.csv")),
                          pd.read_csv(os.path.join(ROOT, "csv", f"{f.replace('router', 'router_union')}.csv"))],
                         ignore_index=True)
T, S = rd("learned_router"), rd("learned_router_selection")
POOLS = ["classical_11", "specialists_14", "sota_8", "mixed_best_18", "union_36"]
ARMS = ["lr_condition", "lr_direct", "gbm_direct", "ridge_psnr"]
NAME = {"lr_condition": "Logistic, to condition", "lr_direct": "Logistic, to candidate",
        "gbm_direct": "Boosted trees, to candidate", "ridge_psnr": "Ridge, PSNR of each candidate"}
GRID = {"lr_condition": r"$C \in \{10^{-4},\dots,10^{3}\}$", "lr_direct": r"$C \in \{10^{-4},\dots,10^{3}\}$",
        "gbm_direct": r"rate $\{0.03,0.1,0.3\}$ $\times$ leaves $\{7,31,63\}$",
        "ridge_psnr": r"$\alpha \in \{10^{-2},\dots,10^{4}\}$"}
m = lambda x: f"{x:+.2f}".replace("-", "$-$")
c = lambda lo, hi: "{\\scriptsize[" + f"{lo:.2f}, {hi:.2f}".replace("-", "$-$") + "]}"


def get(pool, arm):
    return T[(T.pool == pool) & (T.arm == arm)].iloc[0]


print("% --- table: every variant")
print("D13 + 1-NN (gain) & " + " & ".join(m(get(p, "D13 1-NN").gain) for p in POOLS) + r" \\ \midrule")
for rule in ("domain", "condition"):
    for a in ARMS:
        cells = []
        for p in POOLS:
            r = get(p, f"{a} [{rule}]")
            sig = not (r.vs_router_lo <= 0 <= r.vs_router_hi)
            cells.append(m(r.vs_router) + ("$^{*}$" if sig else "") + " " + c(r.vs_router_lo, r.vs_router_hi))
        print(f"{NAME[a]} & [{rule}] & " + " & ".join(cells) + r" \\")
    print(r"\midrule" if rule == "domain" else "")


def hp(r):
    if r.arm.startswith("lr"): return f"$C={r.C:g}$"
    if r.arm == "ridge_psnr": return f"$\\alpha={r.alpha:g}$"
    return f"{r.learning_rate:g}/{int(r.max_leaf_nodes)}"


print("% --- table: hyperparameters chosen in the 50 outer folds")
S["hp"] = S.apply(hp, axis=1)
for rule in ("domain", "condition"):
    for a in ARMS:
        g = S[(S.arm == a) & (S.rule == rule)]
        assert len(g) == 50, (a, rule, len(g))
        top = ", ".join(f"{k} ({v})" for k, v in g.hp.value_counts().head(3).items())
        print(f"{NAME[a]} & [{rule}] & {GRID[a]} & {top} & {100 * g.on_grid_edge.mean():.0f}\\% & "
              f"{100 * g.agrees_with_1nn.mean():.0f}\\% \\\\")
    print(r"\midrule" if rule == "domain" else "")
