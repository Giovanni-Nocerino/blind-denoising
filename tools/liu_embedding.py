"""Is a learned descriptor better than D13? Liu's network, retrained on the 14 calibration
conditions, read out as an embedding through the paper's own 1-NN router.

    python tools/liu_embedding.py train [--fold K]     # GPU; needs the Liu package inputs
    python tools/liu_embedding.py analyze              # anywhere, once the ten folds exist
    python tools/liu_embedding.py readouts --embeddings DIR   # post-result robustness, see below

On the cluster: experiments/liu_embedding/run.sbatch.

POST-FREEZE ANALYSIS, declared as such. Written on 8 November 2026 in answer to the ICLR 2027
reviewer q5fo, question 1 (would a learned descriptor do better than D13?). The design below was
fixed before any result was seen.

WHAT CHANGES AND WHAT DOES NOT. Only the space in which the 1-NN search runs changes. The bank
(14 calibration conditions x 9 training domains x 30 photographs), the condition -> best-candidate
table, the calibration-fixed baseline, the 26 held-out conditions, the leave-one-domain-out folds and
the paired bootstrap (stats.boot, 5000 replicates, seed 20260915) are those of the paper, taken from
loaders.fold.

THE NETWORK is the Liu et al. classifier of Appendix J (experiments/liu/liu_faithful.py: LiuNet,
crop input, its augmentation and optimiser), unchanged except for the output layer:

    labels      the 14 calibration conditions instead of Liu's four noise types
    input       the 128 x 128 native-resolution centre crop of each cell (the `crop` arm of App. J,
                the same cached cells), random 64 x 64 crops and flips in training
    training    100 epochs, Adam 1e-4, batch 128, seed = held-out domain index, as in App. J; one
                epoch is one pass over the 9 x 14 x 30 = 3780 training cells (the classes are
                balanced, so Liu's type balancing is not needed): 30 steps per epoch
    data        the training domains' calibration cells only; the held-out domain and the 26
                held-out conditions are never seen in training

There is no hyperparameter search: every setting is App. J's.

TWO READOUTS, both declared:

    CNN-14 embedding 1-NN   (primary) the 1024-d penultimate activation, averaged over the four
                            64 x 64 corners of the crop, z-scored with the statistics of the
                            training references, Euclidean 1-NN against the bank, then that
                            reference's condition -> best candidate. Identical to D13 routing in
                            every step but the descriptor.
    CNN-14 classifier       (secondary) the softmax averaged over the same four corners, argmax
                            condition -> best candidate. A learned router in the same output space.

CAVEAT, stated in advance: the bank's references are the network's own training images, so in the
learned space they form tighter clusters than unseen queries. D13 has no such asymmetry because it is
not trained. This is inherent to any learned descriptor read out over the training bank.

INTEGRITY. `train` first regenerates the first three photographs of the first domain under all 40
conditions with the Liu package's own generator and checks them against the cached cells; each fold
file records the condition names, and `analyze` checks them against the frozen suite and checks that
D13 1-NN reproduces the published gain of every pool.

Fold files (small, committed): experiments/liu_embedding/folds/fold<K>.npz. Network weights and
embeddings (large, not committed) go to $LIU_EMBED_WEIGHTS.

Writes csv/liu_embedding.csv, csv/liu_embedding_diagnostics.csv and the matching tables/*.tex.
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
FOLDS = ROOT / "experiments" / "liu_embedding" / "folds"
N_LIB, N_IMG, N_COND = 14, 30, 40
EPOCHS = 100
CORNERS = ((0, 0), (0, 64), (64, 0), (64, 64))

t0 = time.time()
def log(m): print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


# ================================================================== train (GPU, Liu inputs)
def _liu():
    sys.path.insert(0, str(ROOT / "experiments" / "liu"))
    import liu_faithful as LF                           # needs NF_ROOT (see experiments/liu)
    return LF


def _gate(LF, evaluation, conditions):
    """The cached cells must be what the generator produces on this machine."""
    data_domains = list(LF.load_discrete()[1]["domains"])
    _, block = LF._cache_domain((0, data_domains[0], conditions, list(range(N_COND)), "crop", 0, 3))
    cached = np.asarray(evaluation[0, :, :3], dtype=np.float32)
    diff = np.abs(block.astype(np.float32) - cached)
    log(f"input gate: 40 conditions x 3 photographs, max |diff| {diff.max():.4f}, "
        f"mean {diff.mean():.2e}")
    if diff.max() > 0.5:
        raise SystemExit("the cached crops are not what this machine generates; stopping")


def _train14(LF, x, labels, seed, dev):
    import torch, torch.nn.functional as F
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(seed)
    net = LF.LiuNet(N_LIB).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    y = torch.from_numpy(labels.astype(np.int64)).to(dev)
    loss_last = float("nan")
    for epoch in range(1, EPOCHS + 1):
        net.train()
        order = rng.permutation(len(labels))
        running = 0.0
        for b in range(0, len(order), LF.BATCH):
            idx = order[b:b + LF.BATCH]
            loss = F.cross_entropy(net(LF._batch(x, idx, "crop", rng, dev)),
                                   y[torch.as_tensor(idx, dtype=torch.long, device=dev)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += float(loss.detach()) * len(idx)
        loss_last = running / len(order)
        if epoch == 1 or epoch % 10 == 0:
            log(f"    epoch {epoch:3d}/{EPOCHS}: loss {loss_last:.5f}")
    return net, loss_last


def _embed(LF, net, x, dev):
    """(penultimate activation, softmax), each averaged over the four 64 x 64 corners."""
    import torch
    net.eval()
    penult, last = net.head[:-1], net.head[-1]
    E, Pr = [], []
    with torch.no_grad():
        for b in range(0, len(x), 256):
            batch = np.asarray(x[b:b + 256])
            e = p = 0
            for i, j in CORNERS:
                h = penult(net.body(LF._tensor(batch[:, i:i + 64, j:j + 64], dev)))
                e = e + h
                p = p + last(h).softmax(1)
            E.append((e / 4).double().cpu().numpy())
            Pr.append((p / 4).double().cpu().numpy())
    return np.concatenate(E), np.concatenate(Pr)


def _nearest(Q, R):
    """Index of the Euclidean nearest row of R for each row of Q, and its distance."""
    d2 = (Q ** 2).sum(1)[:, None] + (R ** 2).sum(1)[None] - 2.0 * Q @ R.T
    k = d2.argmin(1)
    return k, np.sqrt(np.maximum(d2[np.arange(len(Q)), k], 0.0))


def train(only_fold=None):
    import torch
    LF = _liu()
    _, data, conditions, _, _ = LF.load_discrete()
    lib = np.asarray(data["lib"])
    if list(lib) != list(range(N_LIB)) or len(conditions) != N_COND:
        raise SystemExit(f"unexpected suite layout: lib={list(lib)}, {len(conditions)} conditions")
    novel = np.arange(N_LIB, N_COND)
    evaluation, _ = LF.ensure_cache("crop", 1)                    # (10, 40, 30, 128, 128, 3)
    dev = LF.device()
    if dev.type != "cuda":
        raise SystemExit(f"CUDA required, got {dev}")
    _gate(LF, evaluation, conditions)
    wdir = Path(os.environ["LIU_EMBED_WEIGHTS"]).expanduser().resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    FOLDS.mkdir(parents=True, exist_ok=True)
    for td in (range(10) if only_fold is None else [only_fold]):
        out = FOLDS / f"fold{td:02d}.npz"
        if out.exists():
            log(f"fold {td}: done already"); continue
        started = time.time()
        tr = [d for d in range(10) if d != td]
        base = np.asarray(evaluation[tr][:, lib])                 # (9, 14, 30, 128, 128, 3)
        x = base.reshape(-1, *base.shape[3:])
        y = np.tile(np.repeat(np.arange(N_LIB), N_IMG), len(tr))
        log(f"fold {td}: {len(y)} training cells, {int(np.ceil(len(y) / LF.BATCH))} steps/epoch")
        net, loss = _train14(LF, x, y, seed=td, dev=dev)

        R, _ = _embed(LF, net, x, dev)
        mu, sd = R.mean(0), R.std(0)
        sd = np.where(sd == 0, 1.0, sd)
        Rz = (R - mu) / sd
        q = np.asarray(evaluation[td, novel]).reshape(-1, *base.shape[3:])
        s = np.asarray(evaluation[td, lib]).reshape(-1, *base.shape[3:])
        Eq, Pq = _embed(LF, net, q, dev)
        Es, Ps = _embed(LF, net, s, dev)
        kq, dq = _nearest((Eq - mu) / sd, Rz)
        ks, ds = _nearest((Es - mu) / sd, Rz)
        # median distance of a training reference to its nearest OTHER reference
        d2 = (Rz ** 2).sum(1)[:, None] + (Rz ** 2).sum(1)[None] - 2.0 * Rz @ Rz.T
        np.fill_diagonal(d2, np.inf)
        ref_nn = np.sqrt(np.maximum(d2.min(1), 0.0))
        seen_true = np.repeat(np.arange(N_LIB), N_IMG)
        acc_nn = float((y[ks] == seen_true).mean())
        acc_cls = float((Ps.argmax(1) == seen_true).mean())

        tmp = out.with_suffix(".partial.npz")
        np.savez_compressed(
            tmp,
            nearest_cond=y[kq].reshape(len(novel), N_IMG).astype(np.int8),
            nearest_dist=dq.reshape(len(novel), N_IMG).astype(np.float32),
            probs=Pq.reshape(len(novel), N_IMG, N_LIB).astype(np.float32),
            seen_nearest_cond=y[ks].reshape(N_LIB, N_IMG).astype(np.int8),
            seen_nearest_dist=ds.reshape(N_LIB, N_IMG).astype(np.float32),
            seen_probs=Ps.reshape(N_LIB, N_IMG, N_LIB).astype(np.float32),
            ref_nn_median=np.asarray(float(np.median(ref_nn))),
            acc_seen_1nn=np.asarray(acc_nn), acc_seen_classifier=np.asarray(acc_cls),
            final_loss=np.asarray(loss), held_out_domain=np.asarray(td),
            epochs=np.asarray(EPOCHS), steps=np.asarray(EPOCHS * int(np.ceil(len(y) / LF.BATCH))),
            conditions=np.asarray(conditions), lib=lib, novel=novel,
        )
        os.replace(tmp, out)
        torch.save(net.state_dict(), wdir / f"liu14_fold{td:02d}.pt")
        np.savez_compressed(wdir / f"liu14_fold{td:02d}_embeddings.npz",
                            refs=R.astype(np.float16), queries=Eq.astype(np.float16),
                            seen=Es.astype(np.float16), mu=mu, sd=sd)
        log(f"fold {td}: seen-domain 14-way accuracy 1-NN {acc_nn:.3f}, classifier {acc_cls:.3f}; "
            f"query median NN distance {np.median(dq):.2f} vs reference {np.median(ref_nn):.2f} "
            f"({time.time() - started:.0f}s)")
        del net, base, x
        torch.cuda.empty_cache()


# ================================================================== analyze (CPU, bundle only)
PUBLISHED_GAIN = {"classical_11": 1.3634517756881428, "specialists_14": 1.5772829581195444,
                  "sota_8": 0.14239858933676872, "mixed_best_18": 0.9857558722818381,
                  "union_36": 1.2017359941194066}
ARMS = ["calibration-fixed", "D13 1-NN", "CNN-14 embedding 1-NN", "CNN-14 classifier", "oracle"]


def analyze(n_boot=None):
    sys.path.insert(0, str(ROOT / "lib")); sys.path.insert(0, str(ROOT / "tools"))
    import pandas as pd
    import loaders as L
    import stats as S
    import merged_pool as MP
    n_boot = n_boot or S.N_BOOT
    D = L.load_discrete()
    nd = D["Z"].shape[0]
    folds = []
    for td in range(nd):
        p = FOLDS / f"fold{td:02d}.npz"
        if not p.exists():
            raise FileNotFoundError(p)
        z = dict(np.load(p, allow_pickle=False))
        if [str(c) for c in z["conditions"]] != [str(c) for c in D["conds"]]:
            raise RuntimeError(f"{p}: condition order differs from the frozen suite")
        if int(z["held_out_domain"]) != td:
            raise RuntimeError(f"{p}: wrong held-out domain")
        folds.append(z)
    Pu, un = MP.build_union(D)
    D = dict(D, P={**D["P"], "union_36": (Pu, un)})
    label = {**L.POOL_LABEL, "union_36": "Union (36)"}

    tables, diag = [], []
    for tb in PUBLISHED_GAIN:
        stacks = {k: [] for k in ARMS}
        for td, z in enumerate(folds):
            f = L.fold(D, tb, td)
            Pq, rows = f["Pq"], np.arange(len(f["Pq"]))
            emb = f["best_for_lib"][z["nearest_cond"].reshape(-1).astype(int)]
            cls = f["best_for_lib"][z["probs"].reshape(-1, 14).argmax(1)]
            v = {"calibration-fixed": Pq[:, f["fixed"]], "D13 1-NN": Pq[rows, f["hard"]],
                 "CNN-14 embedding 1-NN": Pq[rows, emb], "CNN-14 classifier": Pq[rows, cls],
                 "oracle": Pq.max(1)}
            for k in ARMS:
                stacks[k].append(v[k].reshape(len(D["novel"]), -1))
            diag.append(dict(pool=tb, test_domain=td,
                             same_condition_as_d13=float((z["nearest_cond"].reshape(-1)
                                                          == f["nearest_cond"]).mean()),
                             same_candidate_as_d13=float((emb == f["hard"]).mean()),
                             classifier_same_candidate_as_d13=float((cls == f["hard"]).mean())))
        vals = {k: np.stack(v).transpose(0, 2, 1) for k, v in stacks.items()}  # (dom, img, cond)
        T = S.compare(vals, reference="calibration-fixed", router="D13 1-NN", oracle="oracle",
                      n_boot=n_boot)
        g = float(T.loc[T.arm == "D13 1-NN", "gain"].iloc[0])
        if abs(g - PUBLISHED_GAIN[tb]) > 1e-9:
            raise RuntimeError(f"{tb}: D13 1-NN gives {g:.6f}, published {PUBLISHED_GAIN[tb]:.6f}")
        T.insert(0, "pool_label", label[tb]); T.insert(0, "pool", tb)
        tables.append(T)
        e = T.set_index("arm").loc["CNN-14 embedding 1-NN"]
        log(f"{label[tb]:16s} D13 +{g:.3f}  CNN-14 1-NN {e.gain:+.3f}  "
            f"diff {e.vs_router:+.3f} [{e.vs_router_lo:+.3f}, {e.vs_router_hi:+.3f}]")

    per_fold = pd.DataFrame([dict(test_domain=td,
                                  acc_seen_1nn=float(z["acc_seen_1nn"]),
                                  acc_seen_classifier=float(z["acc_seen_classifier"]),
                                  query_median_nn_dist=float(np.median(z["nearest_dist"])),
                                  seen_median_nn_dist=float(np.median(z["seen_nearest_dist"])),
                                  ref_median_nn_dist=float(z["ref_nn_median"]),
                                  final_loss=float(z["final_loss"]))
                             for td, z in enumerate(folds)])
    agg = pd.DataFrame(diag).groupby("pool", sort=False).mean(numeric_only=True).drop(
        columns="test_domain").reset_index()
    for c in per_fold.columns[1:]:
        log(f"{c}: mean over folds {per_fold[c].mean():.3f}")
    S.write(pd.concat(tables, ignore_index=True), "liu_embedding")
    S.write(agg, "liu_embedding_diagnostics")
    S.write(per_fold, "liu_embedding_folds")
    log("wrote csv/liu_embedding.csv, csv/liu_embedding_diagnostics.csv, csv/liu_embedding_folds.csv")


# ================================================================== readouts (CPU, saved embeddings)
# ROBUSTNESS CHECK ADDED AFTER THE RESULT ABOVE WAS SEEN (8 November 2026), on a co-author's
# objection that 1-NN over 1024 z-scored coordinates handicaps the learned space. It is reported in
# full, every arm, and it does not replace the primary readout. Same embeddings, folds, bank,
# table and bootstrap; only the readout varies:
#
#   space   D13 (13-d, the paper's), CNN-1024 (z-scored, the primary readout above),
#           CNN-PCA13 (PCA of the z-scored training references, 13 components, the dimension of D13),
#           CNN-PCA13w (the same components, each z-scored like the D13 coordinates)
#   k       1, 5, 10 nearest references; the condition with most votes, ties broken by the
#           nearest neighbour among the tied conditions; then that condition's best candidate
#
# D13 is given the same k, so the comparison stays like for like. The embeddings were stored in
# float16; the CNN-1024 k=1 arm is checked against the float64 neighbours of the fold files.
KS = (1, 5, 10)
SPACES = ("D13", "CNN-1024", "CNN-PCA13", "CNN-PCA13w")


def _knn_cond(Q, R, ref_cond, k, n_cond=N_LIB):
    """Majority condition among the k nearest rows of R; ties go to the nearest tied condition."""
    out = np.empty(len(Q), dtype=int)
    for b in range(0, len(Q), 256):
        q = Q[b:b + 256]
        d2 = (q ** 2).sum(1)[:, None] + (R ** 2).sum(1)[None] - 2.0 * q @ R.T
        idx = np.argsort(d2, axis=1, kind="stable")[:, :k]
        for i, row in enumerate(idx):
            c = ref_cond[row]
            votes = np.bincount(c, minlength=n_cond)
            top = np.flatnonzero(votes == votes.max())
            out[b + i] = next(x for x in c if x in top)
    return out


def _spaces(D, f, td, emb_dir):
    """{space: (standardised queries, standardised refs, ref condition labels)} for one fold."""
    Z = D["Z"]
    Qd = (Z[td, D["novel"]].reshape(-1, Z.shape[-1]) - f["mu"]) / f["sd"]
    out = {"D13": (Qd, f["refs"], f["ref_cond"])}
    e = np.load(Path(emb_dir) / f"liu14_fold{td:02d}_embeddings.npz")
    R = e["refs"].astype(np.float64); Eq = e["queries"].astype(np.float64)
    mu, sd = e["mu"], e["sd"]
    Rz, Qz = (R - mu) / sd, (Eq - mu) / sd
    lab = np.tile(np.repeat(np.arange(N_LIB), N_IMG), len(f["tr"]))
    out["CNN-1024"] = (Qz, Rz, lab)
    c = Rz.mean(0)
    _, _, Vt = np.linalg.svd(Rz - c, full_matrices=False)
    W = Vt[:13].T
    Rp, Qp = (Rz - c) @ W, (Qz - c) @ W
    out["CNN-PCA13"] = (Qp, Rp, lab)
    m, s = Rp.mean(0), Rp.std(0)
    out["CNN-PCA13w"] = ((Qp - m) / s, (Rp - m) / s, lab)
    return out


def readouts(emb_dir, n_boot=None):
    sys.path.insert(0, str(ROOT / "lib")); sys.path.insert(0, str(ROOT / "tools"))
    import pandas as pd
    import loaders as L
    import stats as S
    import merged_pool as MP
    n_boot = n_boot or S.N_BOOT
    D = L.load_discrete()
    Pu, un = MP.build_union(D)
    D = dict(D, P={**D["P"], "union_36": (Pu, un)})
    label = {**L.POOL_LABEL, "union_36": "Union (36)"}
    nd = D["Z"].shape[0]
    # nearest condition per (fold, space, k) is pool-independent: compute it once
    near = {}
    for td in range(nd):
        f = L.fold(D, "classical_11", td)
        for sp, (Q, R, lab) in _spaces(D, f, td, emb_dir).items():
            for k in KS:
                near[(td, sp, k)] = _knn_cond(Q, R, lab, k)
        if not np.array_equal(near[(td, "D13", 1)], f["nearest_cond"]):
            raise RuntimeError(f"fold {td}: D13 k=1 does not reproduce loaders.fold")
        z = np.load(FOLDS / f"fold{td:02d}.npz")
        agree = float((near[(td, "CNN-1024", 1)] == z["nearest_cond"].reshape(-1)).mean())
        log(f"fold {td}: CNN-1024 k=1 from float16 embeddings agrees with the fold file on "
            f"{agree:.4f} of queries")
    arms = [f"{sp} {k}-NN" for sp in SPACES for k in KS]
    tables = []
    for tb in PUBLISHED_GAIN:
        stacks = {a: [] for a in ["calibration-fixed", *arms, "oracle"]}
        for td in range(nd):
            f = L.fold(D, tb, td)
            Pq, rows = f["Pq"], np.arange(len(f["Pq"]))
            stacks["calibration-fixed"].append(Pq[:, f["fixed"]])
            stacks["oracle"].append(Pq.max(1))
            for sp in SPACES:
                for k in KS:
                    stacks[f"{sp} {k}-NN"].append(Pq[rows, f["best_for_lib"][near[(td, sp, k)]]])
        vals = {a: np.stack(v).reshape(nd, len(D["novel"]), -1).transpose(0, 2, 1)
                for a, v in stacks.items()}
        T = S.compare(vals, reference="calibration-fixed", router="D13 1-NN", oracle="oracle",
                      n_boot=n_boot)
        g = float(T.loc[T.arm == "D13 1-NN", "gain"].iloc[0])
        if abs(g - PUBLISHED_GAIN[tb]) > 1e-9:
            raise RuntimeError(f"{tb}: D13 1-NN gives {g:.6f}, published {PUBLISHED_GAIN[tb]:.6f}")
        # like-for-like: each learned arm against D13 with the same k
        for k in KS:
            Tk = S.compare(vals, reference="calibration-fixed", router=f"D13 {k}-NN",
                           oracle="oracle", n_boot=n_boot).set_index("arm")
            for sp in SPACES[1:]:
                a = f"{sp} {k}-NN"
                for col in ("vs_router", "vs_router_lo", "vs_router_hi", "vs_router_sig"):
                    T.loc[T.arm == a, col.replace("router", "d13_same_k")] = Tk.loc[a, col]
        T.insert(0, "pool_label", label[tb]); T.insert(0, "pool", tb)
        tables.append(T)
        log(label[tb] + ": " + "  ".join(
            f"{r.arm} {r.gain:+.2f}" for r in T.itertuples() if r.arm not in ("calibration-fixed", "oracle")))
    S.write(pd.concat(tables, ignore_index=True), "liu_embedding_readouts")
    log("wrote csv/liu_embedding_readouts.csv")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--fold", type=int)
    a = sub.add_parser("analyze"); a.add_argument("--n-boot", type=int)
    r = sub.add_parser("readouts", help="post-result robustness: PCA-13 and k-NN readouts")
    r.add_argument("--embeddings", default=os.environ.get("LIU_EMBED_WEIGHTS"),
                   help="folder of liu14_fold<K>_embeddings.npz (default $LIU_EMBED_WEIGHTS)")
    r.add_argument("--n-boot", type=int)
    args = ap.parse_args()
    if args.cmd == "train":
        if "LIU_EMBED_WEIGHTS" not in os.environ:
            raise SystemExit("set LIU_EMBED_WEIGHTS to a scratch folder for weights and embeddings")
        train(args.fold)
    elif args.cmd == "readouts":
        if not args.embeddings:
            raise SystemExit("pass --embeddings or set LIU_EMBED_WEIGHTS")
        readouts(args.embeddings, args.n_boot)
    else:
        analyze(args.n_boot)


if __name__ == "__main__":
    main()
