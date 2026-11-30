#!/usr/bin/env python3
"""Journal mixture benchmark: the design as code, the frozen manifest, and the cell generator.

POST-FREEZE (journal version, decided 29 November 2026). Nothing here reads a result.

    python mixture_design.py freeze      # local, once: manifest, clean crops, gate cells
    python mixture_design.py check       # regenerate every cell and compare its fingerprint

DESIGN
  * 45 pairs: every unordered pair of the ten parametric families, in the canonical family order.
  * One severity: both components at parametric level 3, with the exact parameters of the
    parametric suite v3 (rows `<family>_v3L3` of its frozen manifest).
  * Superposition: y = clip(x + n_A(x) + n_B(x), 0, 255), each field n_k = G_k(x) - x computed on
    the CLEAN photograph (no intermediate clip), so Poisson and speckle depend on the scene, as in a
    sensor. Impulse noise, when present, is applied LAST as pixel replacement on y. Generators and
    RGB conventions are those of the parametric suite (`rgbnoise._apply_base` with the v3 keys:
    impulse and banding one shared 2-D field, the others per channel).
  * Photographs: sorted positions 1-30 of each ImageNette domain (`val/`), i.e. the photographs of
    the OOD suites, disjoint from the parametric bank (positions 31-60). 300 photographs.
  * 45 x 300 = 13,500 cells. One seed per cell: sha256("<tag>|<pair>|L3|<domain>|<file>"); the two
    components draw from that one generator in the fixed order A then B.

FROZEN FILES (written by `freeze`, never edited by hand)
  manifest.csv, manifest_sha256.txt   one row per cell, with a fingerprint of the noisy cell
  protocol.json                       design, component specs, hashes
  clean_crops.npz                     the 300 clean 256x256 crops as uint8, plus the gate cells'
                                      crops: the cluster never decodes a JPEG (PIL differs there)
  gate_cells.json                     ten parametric cells with their frozen PSNR for all 36
                                      candidates: the scorer must reproduce them before it starts
"""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NF = Path(os.environ.get("NF_ROOT", HERE.parent)).expanduser().resolve()
os.environ.setdefault("ZOO_ROOT", str(NF / "zerotrain_zoo"))
for rel in ("zerotrain_zoo/src", "rewrite/src", "specialists_v2"):
    p = str(NF / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

PROTOCOL_NAME = "journal_mixtures_v1"
SEED_TAG = "journal-mixtures-v1"
LEVEL = 3
FAMILIES = ["gaussian", "laplacian", "uniform", "poisson", "speckle", "impulse",
            "correlated", "banding", "anisotropic", "annular"]
PAIRS = list(itertools.combinations(FAMILIES, 2))
N_PHOTOS = 30                  # sorted positions 1-30
SIZE = 256
FINGERPRINT_RTOL = 1e-9

#: The 36 candidates, in the order of the bundle's merged pool (tools/merged_pool.build_union).
UNION36 = ["gauss_s0.6", "gauss_s1.2", "gauss_s2.4", "median_3", "median_5", "tv_0.05", "tv_0.15",
           "bilateral", "wiener_5", "notch", "adaptive_median_w7",
           "M_gaussian_15", "M_gaussian_25", "M_gaussian_50", "M_laplacian_25", "M_uniform_25",
           "M_poisson_30", "M_poisson_10", "M_speckle_10", "M_speckle_20", "M_sp_5pct",
           "M_corr_gauss", "M_banding", "M_aniso_h", "M_annular_mid",
           "S_DRUNet_s15", "S_DRUNet_s25", "S_DRUNet_s50", "S_SCUNet_real", "S_SwinIR",
           "S_PromptIR", "S_Restormer_gau", "S_Restormer_real", "S_SwinIR_s25", "S_SwinIR_s50",
           "S_NAFNet_SIDD_w32"]

MANIFEST = HERE / "manifest.csv"
MANIFEST_SHA = HERE / "manifest_sha256.txt"
PROTOCOL = HERE / "protocol.json"
CROPS = HERE / "clean_crops.npz"
GATE = HERE / "gate_cells.json"
COLUMNS = ["row_key", "group", "pair", "fam_a", "fam_b", "level", "domain", "domain_name",
           "image_id", "noise_seed", "noisy_sum", "noisy_sumsq"]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def pair_id(a, b):
    return f"{a}+{b}"


def cell_seed(pair, domain, image):
    key = f"{SEED_TAG}|{pair}|L{LEVEL}|{domain}|{image}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


# ------------------------------------------------------------------ generator
def _design():
    from noisefp import b2v3_design as D
    return D


def register(component_rows):
    """Register the level-3 generators of the parametric suite, from their stored manifest rows."""
    D = _design()
    D.register_conditions(component_rows)


def mixture(clean, spec_a, spec_b, seed):
    """One mixture cell. spec_*: the parametric manifest row of the component (family, key)."""
    _, _, R = _design()._legacy()
    x = np.asarray(clean, dtype=np.float64)
    rng = np.random.default_rng(seed)
    comps = [spec_a, spec_b]
    y = x.copy()
    for s in comps:                                   # additive and signal-dependent fields first
        if s["family"] != "impulse":
            y = y + (R._apply_base(x, s["generator_condition_key"], rng) - x)
    y = np.clip(y, 0, 255)
    for s in comps:                                   # impulse last, as pixel replacement
        if s["family"] == "impulse":
            y = R._apply_base(y, s["generator_condition_key"], rng)
    return np.clip(y, 0, 255)


def fingerprint(y):
    y = np.asarray(y, dtype=np.float64)
    return float(y.sum()), float((y * y).sum())


# ------------------------------------------------------------------ reading the frozen design
def load_protocol():
    with open(PROTOCOL) as fh:
        return json.load(fh)


def load_manifest():
    with open(MANIFEST, newline="") as fh:
        rows = list(csv.DictReader(fh))
    got = sha256_file(MANIFEST)
    want = MANIFEST_SHA.read_text().strip()
    if got != want:
        raise SystemExit(f"manifest.csv hash {got[:12]} differs from the frozen {want[:12]}")
    for r in rows:
        r["level"] = int(r["level"]); r["domain"] = int(r["domain"])
        r["noise_seed"] = int(r["noise_seed"])
        r["noisy_sum"] = float(r["noisy_sum"]); r["noisy_sumsq"] = float(r["noisy_sumsq"])
    return rows


def load_crops():
    prot = load_protocol()
    got = sha256_file(CROPS)
    if got != prot["clean_crops_sha256"]:
        raise SystemExit(f"clean_crops.npz hash {got[:12]} differs from protocol.json")
    z = np.load(CROPS, allow_pickle=False)
    keys = [str(k) for k in z["keys"]]
    return {k: i for i, k in enumerate(keys)}, z["crops"], z


def components():
    prot = load_protocol()
    comps = prot["components"]
    register(list(comps.values()))
    return comps


def groups(rows):
    """{group: [rows]} in manifest order; a group is one pair on one domain (30 photographs)."""
    out = {}
    for r in rows:
        out.setdefault(r["group"], []).append(r)
    return out


def generate_group(sub, comps, crop_idx, crops, verify=True):
    """Noisy cells of one group, (30, 256, 256, 3) float64, and their clean crops."""
    clean = np.stack([crops[crop_idx[f"{r['domain_name']}/{r['image_id']}"]] for r in sub])
    clean = clean.astype(np.float64)
    noisy = np.stack([mixture(c, comps[r["fam_a"]], comps[r["fam_b"]], r["noise_seed"])
                      for c, r in zip(clean, sub)])
    if verify:
        for y, r in zip(noisy, sub):
            s, q = fingerprint(y)
            if (abs(s - r["noisy_sum"]) > FINGERPRINT_RTOL * abs(r["noisy_sum"])
                    or abs(q - r["noisy_sumsq"]) > FINGERPRINT_RTOL * abs(r["noisy_sumsq"])):
                raise SystemExit(f"{r['row_key']}: regenerated cell differs from the frozen "
                                 f"fingerprint (sum {s:.6f} vs {r['noisy_sum']:.6f}); numpy or "
                                 f"scipy produce different noise here - stop and compare versions")
    return clean, noisy


# ------------------------------------------------------------------ freeze (local, once)
def _b2v3_rows():
    D = _design()
    out = Path(os.environ.get("B2V3_OUT", NF / "rewrite" / "outputs" / "b2v3"))
    return D, D.load_manifest(str(out))


def _crop(path):
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB"))
    h, w = a.shape[:2]
    i, j = (h - SIZE) // 2, (w - SIZE) // 2
    return np.ascontiguousarray(a[i:i + SIZE, j:j + SIZE])


def _fp_job(args):
    group_rows, comp_rows, crop_list = args
    register(list(comp_rows.values()))
    out = []
    for r, c in zip(group_rows, crop_list):
        y = mixture(c.astype(np.float64), comp_rows[r["fam_a"]], comp_rows[r["fam_b"]],
                    r["noise_seed"])
        out.append(fingerprint(y))
    return out


def stage_freeze(args):
    if MANIFEST.exists() and not args.force:
        raise SystemExit("manifest.csv exists; the design is frozen (use --force only before "
                         "anything has been scored)")
    D, prow = _b2v3_rows()
    RA, _, _ = D._legacy()
    # components: the level-3 row of each family, as frozen in the parametric manifest
    comps = {}
    for f in FAMILIES:
        r = next(r for r in prow if r["family"] == f and int(r["level"]) == LEVEL)
        comps[f] = {k: (str(r[k]) if not isinstance(r[k], (int, float)) else r[k])
                    for k in ("family", "shift_axis", "param_value", "nuisance_json",
                              "parameters_json", "generator_condition_key", "condition_id")}
    register(list(comps.values()))
    root = Path(os.environ.get("IMAGENETTE_ROOT", RA.ROOT))
    domains = sorted(d for d in os.listdir(root) if (root / d).is_dir())
    if len(domains) != 10:
        raise SystemExit(f"expected 10 domains under {root}, got {domains}")
    bank_ids = {(r["domain_name"], r["image_id"]) for r in prow}
    crops, keys, rows = [], [], []
    for di, d in enumerate(domains):
        p = root / d / "val"
        p = p if p.is_dir() else root / d
        files = sorted(os.listdir(p))[:N_PHOTOS]
        if any((d, f) in bank_ids for f in files):
            raise SystemExit(f"{d}: a mixture photograph is in the parametric bank")
        for f in files:
            keys.append(f"{d}/{f}"); crops.append(_crop(p / f))
        for a, b in PAIRS:
            pid = pair_id(a, b)
            for f in files:
                rows.append(dict(row_key=f"{pid}_L{LEVEL}|{d}|{f}", group=f"{pid}|{d}", pair=pid,
                                 fam_a=a, fam_b=b, level=LEVEL, domain=di, domain_name=d,
                                 image_id=f, noise_seed=cell_seed(pid, d, f)))
    if len({r["row_key"] for r in rows}) != len(rows) or len({r["noise_seed"] for r in rows}) != len(rows):
        raise SystemExit("row keys or seeds are not unique")
    log(f"{len(rows)} cells, {len(keys)} photographs, {len(PAIRS)} pairs at level {LEVEL}")

    # gate cells: one parametric cell per family at level 3, test half, spread over domains
    import parametric_frozen as PF
    gate, gcrops = PF.gate_cells(prow, comps, UNION36, LEVEL)
    for g in gate:
        k = f"{g['row']['domain_name']}/{g['row']['image_id']}"
        if k not in keys:
            q = root / g["row"]["domain_name"] / "val"
            q = q if q.is_dir() else root / g["row"]["domain_name"]
            keys.append(k); crops.append(_crop(q / g["row"]["image_id"]))
    crops = np.stack(crops)
    np.savez_compressed(CROPS, crops=crops, keys=np.array(keys))
    idx = {k: i for i, k in enumerate(keys)}

    # fingerprints, generated in parallel
    from concurrent.futures import ProcessPoolExecutor
    G = groups(rows)
    jobs = [(sub, comps, [crops[idx[f"{r['domain_name']}/{r['image_id']}"]] for r in sub])
            for sub in G.values()]
    with ProcessPoolExecutor(args.nproc) as ex:
        for sub, fps in zip(G.values(), ex.map(_fp_job, jobs)):
            for r, (s, q) in zip(sub, fps):
                r["noisy_sum"], r["noisy_sumsq"] = repr(s), repr(q)
    with open(MANIFEST, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS); w.writeheader(); w.writerows(rows)
    MANIFEST_SHA.write_text(sha256_file(MANIFEST) + "\n")
    with open(GATE, "w") as fh:
        json.dump(gate, fh, indent=1)
    prot = dict(protocol=PROTOCOL_NAME, written=time.strftime("%Y-%m-%d %H:%M:%S"),
                level=LEVEL, families=FAMILIES, pairs=[pair_id(a, b) for a, b in PAIRS],
                photos_per_domain=N_PHOTOS, photo_positions="sorted 1-30 of <domain>/val",
                domains=domains, n_cells=len(rows), seed_tag=SEED_TAG,
                model="y = clip(x + n_A(x) + n_B(x)); impulse applied last as replacement",
                components=comps, candidates=UNION36,
                manifest_sha256=MANIFEST_SHA.read_text().strip(),
                clean_crops_sha256=sha256_file(CROPS), gate_cells_sha256=sha256_file(GATE),
                b2v3_manifest_sha256=D.manifest_hash(prow))
    with open(PROTOCOL, "w") as fh:
        json.dump(prot, fh, indent=1)
    log(f"wrote {MANIFEST.name}, {CROPS.name} ({CROPS.stat().st_size / 1e6:.1f} MB), "
        f"{GATE.name}, {PROTOCOL.name}")


def stage_check(args):
    rows = load_manifest(); comps = components(); idx, crops, _ = load_crops()
    G = groups(rows)
    t0 = time.time()
    for n, sub in enumerate(G.values()):
        if args.limit and n >= args.limit:
            break
        generate_group(sub, comps, idx, crops, verify=True)
    log(f"checked {min(len(G), args.limit or len(G))} of {len(G)} groups in {time.time() - t0:.0f}s: "
        f"every regenerated cell matches its frozen fingerprint")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["freeze", "check"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"freeze": stage_freeze, "check": stage_check}[a.stage](a)


if __name__ == "__main__":
    main()
