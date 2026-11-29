# JPEG/FBCNN supplement

These files were supplied by Giovanni Nocerino after the original source snapshot.
They cover the quality 20, 10, and 5 JPEG study described in Appendix O.

`strong_jpeg.py analyze` reads the included frozen tensors and regenerates
`results/*_strong.csv` without downloading images or model weights. `score_route.py`
defines the routing protocols and loads FBCNN for the optional GPU scoring stage.
The saved arrays and CSVs are inventoried in `SHA256SUMS`; from this folder, verify
them with `shasum -a 256 -c SHA256SUMS` on macOS.

The FBCNN source and colour checkpoint are **not redistributed**. Follow the
download, digest check, and environment setup in the root README before running
`strong_jpeg.py score`. That stage additionally needs ImageNette, the v2 specialist
checkpoints, CUDA, and the other project artifacts described in `experiments/README.md`.
The frozen analyses do not require them. The original package also contained a
separate experimental JPEG UNet and its checkpoints; these are not used for the
paper's FBCNN result and are not part of this supplement.

The model in this experiment is used as released, with no fine-tuning. Credit:
Jiaxi Jiang, Kai Zhang, and Radu Timofte, *Towards Flexible Blind JPEG Artifacts
Removal*, ICCV 2021; official project: https://github.com/jiaxi-jiang/FBCNN.
