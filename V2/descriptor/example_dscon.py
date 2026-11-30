#!/usr/bin/env python3
"""dscon on one photograph under four synthetic noises (CPU, a few seconds).

    python V2/descriptor/example_dscon.py [photo.jpg]

Uses the frozen dscon.py and stats_lib.py in this folder and D13's marg_var from lib/d13_final.py.
The four spatial coordinates are excesses over white noise: white noise reads near 0 (the residue is the
scene), correlated noise moves corr_amount and corr_scale, row banding corr_orient, impulses imp_frac.
imp_frac and clip_frac are log10 fractions (-4 means none).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(HERE), str(ROOT / "lib")]
import dscon  # noqa: E402

photo = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "demo" / "example_photo.jpg"
im = np.asarray(Image.open(photo).convert("RGB"), float)
h, w = im.shape[:2]; s = min(h, w, 512)
x = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
rng = np.random.default_rng(0)


def correlated(sigma, length):
    n = np.stack([gaussian_filter(rng.standard_normal(x.shape[:2]), length) for _ in range(3)], -1)
    return sigma * n / n.std()


def impulse(y, p):
    y = y.copy(); m = rng.random(x.shape[:2]) < p
    y[m] = rng.choice([0.0, 255.0], size=(m.sum(), 1))
    return y


cases = {
    "gaussian sigma 25": x + 25 * rng.standard_normal(x.shape),
    "correlated sigma 25, length 3": x + correlated(25, 3),
    "row banding + gaussian 10": x + 10 * rng.standard_normal(x.shape)
                                 + 15 * rng.standard_normal((s, 1, 1)),
    "impulse 5 percent": impulse(x, 0.05),
}
print(f"{'':32s}" + "".join(f"{n:>12s}" for n in dscon.NAMES))
for name, y in cases.items():
    v = dscon.descriptor(np.clip(y, 0, 255))
    print(f"{name:32s}" + "".join(f"{u:12.2f}" for u in v))
