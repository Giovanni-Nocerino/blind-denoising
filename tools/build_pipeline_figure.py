"""Build the simplified routing-pipeline figure for the paper.

The figure embeds a crop of one corrupted photograph, purely as a visual cue. That photograph is
not redistributed with this bundle. Point PIPELINE_SOURCE at any image to rebuild the figure:

    PIPELINE_SOURCE=/path/to/image.png python tools/build_pipeline_figure.py

Without it the script stops with a message rather than producing a figure with a hole in it.
"""
import os
import tempfile
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "fig1_pipeline.pdf"
SOURCE = Path(os.environ.get("PIPELINE_SOURCE", ROOT / "reference" / "pipeline_source.png"))

W, H = 760, 460

INK = HexColor("#1f2933")
MUTED = HexColor("#5d6770")
LINE = HexColor("#cfd8dc")
BLUE = HexColor("#dceefd")
BLUE_D = HexColor("#1776b6")
GREEN = HexColor("#e3f5e5")
GREEN_D = HexColor("#138a54")
AMBER = HexColor("#fff0cf")
AMBER_D = HexColor("#bd6b00")
VIOLET = HexColor("#eee5fa")
VIOLET_D = HexColor("#7252a1")
RED = HexColor("#fde2e0")
RED_D = HexColor("#c34c44")


def text(c, s, x, y, size=9, font="Helvetica", color=INK, anchor="left"):
    c.setFont(font, size)
    c.setFillColor(color)
    w = stringWidth(s, font, size)
    if anchor == "center":
        x -= w / 2
    elif anchor == "right":
        x -= w
    c.drawString(x, y, s)


def box(c, x, y, w, h, fill, stroke=LINE, radius=8, width=0.8):
    c.setFillColor(fill)
    c.setStrokeColor(stroke)
    c.setLineWidth(width)
    c.roundRect(x, y, w, h, radius, fill=1, stroke=1)


def arrow(c, x1, y1, x2, y2, color=INK, dashed=False):
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(1.2)
    c.setDash(3, 2) if dashed else c.setDash()
    c.line(x1, y1, x2, y2)
    import math
    a = math.atan2(y2-y1, x2-x1)
    d = 7
    c.line(x2, y2, x2-d*math.cos(a-0.45), y2-d*math.sin(a-0.45))
    c.line(x2, y2, x2-d*math.cos(a+0.45), y2-d*math.sin(a+0.45))
    c.setDash()


def title(c, label, heading, x, y, color):
    c.setFillColor(color)
    c.roundRect(x, y-4, 22, 18, 5, fill=1, stroke=0)
    text(c, label, x+11, y, 10, "Helvetica-Bold", colors.white, "center")
    text(c, heading, x+29, y, 14, "Helvetica-Bold")


def image_crop():
    """Crop the noisy church used in the supplied draft, only as a visual cue."""
    if not SOURCE.exists():
        raise SystemExit(f"source photograph not found at {SOURCE}; set PIPELINE_SOURCE "
                         "to an image to rebuild this figure (see the module docstring)")
    im = Image.open(SOURCE).convert("RGB")
    crop = im.crop((625, 64, 696, 112)).resize((150, 102), Image.Resampling.LANCZOS)
    path = Path(tempfile.gettempdir()) / "pipeline_crop.png"
    crop.save(path)
    return path


def node(c, x, y, w, h, fill, label, detail, accent):
    box(c, x, y, w, h, fill, accent)
    text(c, label, x+w/2, y+h-17, 9.5, "Helvetica-Bold", INK, "center")
    text(c, detail, x+w/2, y+12, 8.3, "Helvetica", MUTED, "center")


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    photo = image_crop()
    c = canvas.Canvas(str(OUT), pagesize=(W, H), pageCompression=1)
    c.setTitle("D13 routing pipeline")
    c.setFillColor(colors.white)
    c.rect(0, 0, W, H, fill=1, stroke=0)

    # Panels.
    box(c, 18, 105, 330, 329, HexColor("#f8fbfe"), HexColor("#8cc9ef"), 10)
    box(c, 364, 105, 378, 329, HexColor("#f8fdf9"), HexColor("#95d9ad"), 10)
    title(c, "a", "Offline calibration", 32, 407, BLUE_D)
    text(c, "done once for each candidate pool", 47, 390, 8.6, color=MUTED)
    title(c, "b", "Test-time routing", 378, 407, GREEN_D)
    text(c, "one descriptor query + one denoiser call", 393, 390, 8.6, color=MUTED)

    # Offline flow.
    node(c, 38, 302, 88, 60, BLUE, "1. Calibrate", "label conditions", BLUE_D)
    node(c, 142, 302, 88, 60, BLUE, "2. Describe", "D13(x)", BLUE_D)
    node(c, 246, 302, 82, 60, BLUE, "3. Store", "(d_i, c_i)", BLUE_D)
    arrow(c, 126, 332, 142, 332, BLUE_D)
    arrow(c, 230, 332, 246, 332, BLUE_D)
    # Small reference-library sketch.
    for dx, dy, col in [(0,0,BLUE_D),(12,9,BLUE_D),(25,2,BLUE_D),(7,23,GREEN_D),(22,24,GREEN_D),(40,16,VIOLET_D),(52,27,VIOLET_D)]:
        c.setFillColor(col); c.circle(264+dx, 252+dy, 2.7, fill=1, stroke=0)
    text(c, "reference library R", 287, 240, 8.2, "Helvetica-Oblique", MUTED, "center")
    node(c, 70, 141, 218, 54, GREEN, "4. Choose the best denoiser per condition", "m*_c = arg max_m  E[PSNR(m(y), x) | c]", GREEN_D)
    arrow(c, 287, 302, 287, 282, BLUE_D)
    arrow(c, 287, 282, 179, 282, BLUE_D)
    arrow(c, 179, 282, 179, 195, BLUE_D)
    text(c, "lookup table:  c  ->  m*_c", 179, 123, 9.2, "Helvetica-Bold", GREEN_D, "center")

    # Test-time: a simple vertical, primary path.
    c.drawImage(str(photo), 396, 324, width=68, height=46, preserveAspectRatio=True, mask="auto")
    text(c, "noisy input y", 430, 378, 8.5, "Helvetica-Oblique", MUTED, "center")
    node(c, 502, 320, 204, 52, RED, "Describe the noisy input", "d = D13(y)  in R^13", RED_D)
    arrow(c, 464, 347, 502, 347, INK)
    node(c, 502, 246, 204, 52, VIOLET, "Nearest reference condition", "i* = arg min_i ||d - d_i||_2", VIOLET_D)
    arrow(c, 604, 320, 604, 298, INK)
    node(c, 502, 172, 204, 52, AMBER, "Retrieve the matching denoiser", "c* = c_i*     m_route = m*_c*", AMBER_D)
    arrow(c, 604, 246, 604, 224, INK)
    node(c, 502, 108, 204, 52, RED, "Denoise once", "x-hat = m_route(y)", RED_D)
    arrow(c, 604, 172, 604, 160, INK)

    # Baselines: concise comparison, not a second pipeline.
    box(c, 18, 15, 724, 75, HexColor("#fbfbfc"), HexColor("#cfd4da"), 10)
    title(c, "c", "Baselines", 32, 68, MUTED)
    box(c, 38, 23, 322, 29, VIOLET, VIOLET_D, 7)
    text(c, "Calibration-fixed", 52, 39, 9.2, "Helvetica-Bold")
    text(c, "global m_fixed; no lookup", 166, 30, 8, color=MUTED, anchor="center")
    box(c, 275, 29, 69, 16, VIOLET, VIOLET_D, 5)
    text(c, "1 call", 309.5, 34, 8, "Helvetica-Bold", VIOLET_D, "center")
    box(c, 390, 23, 332, 29, HexColor("#fff7ea"), AMBER_D, 7)
    text(c, "Exhaustive no-reference selection", 404, 39, 9.2, "Helvetica-Bold")
    text(c, "all candidates + lowest NIQE output", 526, 30, 8, color=MUTED, anchor="center")
    box(c, 645, 29, 61, 16, HexColor("#fff0cf"), AMBER_D, 5)
    text(c, "K calls", 675.5, 34, 8, "Helvetica-Bold", AMBER_D, "center")

    c.showPage(); c.save()


if __name__ == "__main__":
    main()
