#!/usr/bin/env python3
"""Hash every frozen input and every file that reads it.

    python tools/make_manifest.py            rewrite MANIFEST.json
    python tools/make_manifest.py --check    verify nothing under raw/ has changed

The point is not tamper-proofing, it is being able to answer "is this the tensor the +1.577 came
from" a month from now, and to notice immediately if a file under raw/ is replaced by a rerun.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time

FINAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACKED = ("raw", "lib", "src", "tools", "experiments", "reference", "demo", "deploy")
OUT = os.path.join(FINAL, "MANIFEST.json")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def scan():
    rows = {}
    for top in TRACKED:
        base = os.path.join(FINAL, top)
        if not os.path.isdir(base):
            continue
        for d, _, fs in os.walk(base):
            for f in sorted(fs):
                if f.startswith(".") or f.endswith(".pyc"):
                    continue
                p = os.path.join(d, f)
                rel = os.path.relpath(p, FINAL)
                st = os.stat(p)
                rows[rel] = dict(sha256=sha256(p), bytes=st.st_size,
                                 mtime=time.strftime("%Y-%m-%d %H:%M:%S",
                                                     time.localtime(st.st_mtime)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    rows = scan()
    if a.check:
        if not os.path.exists(OUT):
            sys.exit("no MANIFEST.json to check against")
        old = json.load(open(OUT))["files"]
        changed = [k for k in old if k in rows and rows[k]["sha256"] != old[k]["sha256"]]
        gone = [k for k in old if k not in rows]
        new = [k for k in rows if k not in old]
        for k in changed: print(f"CHANGED  {k}")
        for k in gone:    print(f"REMOVED  {k}")
        for k in new:     print(f"NEW      {k}")
        print(f"\n{len(rows)} files, {len(changed)} changed, {len(gone)} removed, {len(new)} new")
        sys.exit(1 if (changed or gone) else 0)
    payload = dict(written=time.strftime("%Y-%m-%d %H:%M:%S"),
                   n_files=len(rows),
                   total_bytes=sum(r["bytes"] for r in rows.values()),
                   files=rows)
    with open(OUT, "w") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)
    print(f"{len(rows)} files, {payload['total_bytes'] / 1e6:.1f} MB -> MANIFEST.json")


if __name__ == "__main__":
    main()
