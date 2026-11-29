# Routing one image

`route.py` applies the paper's rule to a single image you supply: it computes D13 on the image,
retrieves the nearest of the fourteen calibration conditions in standardised descriptor space, and
selects the denoiser that condition prefers. No reference image, no noise estimate, no training.

```bash
pip install -r ../requirements.txt
python ../tools/build_deploy_table.py        # once: writes ../deploy/routing_table.npz
python route.py noisy.png
```

```
image                     noisy.png  (256, 256)
pool                      Classical (classical_11)
nearest condition         banding   d = 3.431   (next: corr_gauss, d = 6.071)
selected denoiser         notch   +5.73 dB over bilateral on that condition
vs no routing             tv_0.15 would be the single fixed choice   (+7.52 dB expected)
written                   noisy_routed.png
```

That is the run shown in `example_panel.png`, on the synthetic frame of `tools/check_demo.py`
corrupted with `banding`. Adding `--clean --oracle` scores it: 25.12 dB in, 35.81 dB out, against
28.56 dB for the fixed choice, and `notch` is in this case also the best of the ten candidates.

![example](example_panel.png)

## Use an image of your own

Run `python route.py noisy.png --out -` to inspect the route without saving an output.
Run `python route.py noisy.png` to apply the selected classical denoiser. The example panel
above uses a generated synthetic image. The result depends on how well the calibration bank
covers the input: a novel corruption can produce a poor match.

## Arguments

    image                 the noisy image. PNG, JPEG, TIFF — anything Pillow opens. Grayscale and
                          RGB are both accepted; an alpha channel is dropped and a palette is
                          expanded. Pixels are read as float in [0, 255], and a 16-bit image is
                          rescaled to that range. The only positional argument, and the only one
                          that is required.

    --pool POOL           which set of denoisers to select from. One of classical_11 (the default,
                          and the only one that runs here), specialists_14, sota_8, mixed_best_18.

    --out PATH            where to write the denoised image. Defaults to <image>_routed.png beside
                          the input. Pass '-' to route and report without writing anything, which
                          is what you want when you only care about which denoiser is selected.

    --panel PATH          also write a side-by-side panel: input, the reference if you passed one,
                          and the result, captioned with the retrieved condition and the distance.
                          PNG, PDF or anything matplotlib writes from the extension.

    --clean PATH          a clean reference for the same scene, if you happen to have one. It is
                          never used for routing — it only adds PSNR columns to the report, so you
                          can see what the choice was worth. Must have exactly the shape of the
                          input, or the script refuses rather than guessing an alignment.

    --oracle              with --clean, additionally run every candidate in the pool and report the
                          best achievable PSNR and the gap to it. This is the diagnostic that says
                          how much the routing left on the table. It needs the reference, so it is
                          impossible in deployment, and it costs one denoiser call per candidate.

    --json                print the report as JSON instead of the table: every field above plus the
                          thirteen descriptor coordinates by name, the five nearest conditions with
                          their distances, and the full candidate list. This is the form to pipe
                          into anything else.

    -h, --help            the usage summary.

## How many denoisers actually run

One, by default: the selected one. `--clean` adds a second call, to the fixed no-routing candidate,
only so the comparison can be printed. `--oracle` runs all of them. The image written to disk is
always the routed one, never the fixed candidate and never the oracle's — swapping to a better
result would require the reference, which is precisely what the method does not have.

## Examples

    python route.py noisy.png                                   route, denoise, write noisy_routed.png
    python route.py noisy.png --out clean.png --panel fig.pdf   choose where everything goes
    python route.py noisy.png --out - --json                    report only, nothing written
    python route.py noisy.png --clean truth.png --oracle        score the choice and the gap to best
    python route.py noisy.png --pool sota_8 --out -             which network would be selected


## What runs and what does not

Routing is pool-independent and costs milliseconds: a handful of FFTs for the descriptor and a
nearest neighbour in thirteen dimensions. Applying the selection is what needs the denoisers.

| pool | what it is | here |
| --- | --- | --- |
| `classical_11` | scipy / scikit-image filters | runs |
| `specialists_14` | our DIV2K-trained specialists | reports the choice |
| `sota_8` | pretrained general-purpose networks | reports the choice |
| `mixed_best_18` | the hybrid pool | reports the choice |

The three network pools need checkpoints this repository does not ship, so for them the script
prints the denoiser it would use and stops. It still tells you something: the selection itself is
the method's output, and it was produced without any of those checkpoints.

## How this differs from the paper

The paper routes under leave-one-domain-out folds, so that no query is routed with knowledge of its
own content domain, and reports gains over the 26 conditions the router never saw. A deployed
router has no held-out domain to respect, so `deploy/routing_table.npz` is fitted on all ten
domains and all fourteen calibration conditions at once. `tools/build_deploy_table.py` checks at
build time that the resulting condition → denoiser table still agrees with the ten published fold
tables, which it does on 13 or 14 of the 14 conditions per pool; the exceptions are conditions where
the folds already disagree among themselves.

Nothing in `csv/`, `tables/` or `figures/` is computed from this table. Treat the script's output as
a prediction, not as evidence.

## Two things that will mislead you

**The input must actually be noisy.** On a clean image the four-phase residual measures whatever the
camera pipeline and the JPEG quantiser left behind, and the nearest calibration condition is
meaningless. The script cannot detect this for you.

**The selected denoiser is the best one on average over 300 photographs, not on yours.** With
`--clean --oracle` you can see both numbers, and they do come apart: on the synthetic image used by
`tools/check_demo.py`, `gaussian_25` routes to `tv_0.05`, which is correct on the benchmark's
photographs and loses 0.8 dB to `tv_0.15` on that particular synthetic frame. Averaged over the
twelve conditions that check covers, routing is 1.2 dB ahead of the best single fixed choice.

## Checking it

```bash
python ../tools/check_demo.py
```

Paints a synthetic photograph, corrupts it with the benchmark's own noise generators, routes each
copy, and verifies that routing recovers the condition better than chance and beats the fixed
baseline on average, that the colour path and the panel work, and that the three network pools
report without running. About five seconds, no data needed.
