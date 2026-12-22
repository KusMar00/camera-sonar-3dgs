"""Figures for the Datasets chapter of the thesis (UXO recording 20lbs_incendiary_2023-09-21_120653). No training.

1. gt_overlay:   the placed ground-truth mesh (uxo_gt.py) drawn as an outline on held-out images, i.e. images that were
                 not used in the silhouette fit (frames 5, 15, ...). Shows that the placement fits views it never saw.
2. gantry_colmap: camera-only 3DGS trained with the gantry poses vs the same model trained with the COLMAP poses
                 (runs of 2026-11-11 in ~/Dev/gaussian-splatting-with-depth/output, same images, split and start
                 points; test PSNR 32.60 vs 39.73 dB). One training and one test view, cropped to the target. Shows
                 why the thesis uses COLMAP poses: with the gantry poses even the training views are blurred.
3. turbidity:    the same camera image at clear, T1, T3 and T5 (uxo_turbidity.py scenes), full frame.
4. opening:      opening figure of the Introduction: one camera image in clear water and at T5, and the sonar image of
                 the same frame as a fan (bearing across, range up, sonar at the bottom). The sonar image is the
                 recorded one; only the camera images get synthetic turbidity, so the sonar panel is the same at
                 every level.

Writes PDFs to the Overleaf repo's figs/ (~/Dev/thesis/Thesis/figs). Outline colour: Okabe-Ito yellow, which stands
out against both the rust casing and the teal water.

  python thesis_data_figures.py [--out DIR]
"""
import json
from argparse import ArgumentParser
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from uxo_gt import projection, silhouette

SCENE = Path(__file__).parent / "prepared/uxo/20lbs_incendiary_2023-09-21_120653_colmap_sonarcal"
RUNS = Path.home() / "Dev/gaussian-splatting-with-depth/output"
GANTRY, COLMAP = RUNS / "20lbs_incendiary_2023-09-21_120653_camonly", RUNS / "20lbs_incendiary_2023-09-21_120653_colmap_camonly"
YELLOW = (0xF0 / 255, 0xE4 / 255, 0x42 / 255)


def rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def crop_box(mask, h, w, shape):
    """Box (y0, y1, x0, x1) of fixed size h x w centred on a mask, shifted to stay inside the image."""
    ys, xs = np.nonzero(mask)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    y0, x0 = int(np.clip(cy - h // 2, 0, shape[0] - h)), int(np.clip(cx - w // 2, 0, shape[1] - w))
    return y0, y0 + h, x0, x0 + w


def gt_overlay(out, frames=(25, 125, 225)):
    """Held-out frames (5, 15, ... were never used in the fit) at the start, middle and end of the pan."""
    meta = json.load(open(SCENE / "transforms.json"))
    V = np.load(SCENE / "gt_mesh.npz")["vertices"]
    fig, axes = plt.subplots(1, len(frames), figsize=(6.3, 1.9), layout="constrained")
    for ax, k in zip(axes, frames):
        im = rgb(SCENE / meta["frames"][k]["file_path"])
        sil = silhouette(V, projection(meta, k), im.shape[:2]).astype(np.uint8)
        cnts, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        y0, y1, x0, x1 = crop_box(sil, 600, 800, im.shape)
        ax.imshow(im[y0:y1, x0:x1])
        for c in cnts:
            c = c[:, 0]
            ax.plot(c[:, 0] - x0, c[:, 1] - y0, color=YELLOW, lw=1.2)
        ax.set_title(f"Frame {k}", fontsize=8)
        ax.axis("off")
    fig.savefig(out / "uxo_gt_overlay.pdf", dpi=300)
    print("wrote", out / "uxo_gt_overlay.pdf")


def _pick(split):
    """Test: the view whose PSNR gap (COLMAP - gantry) is the median one. Train: no per-view file, take view 5."""
    if split == "train":
        return "0005.png"
    g = json.load(open(GANTRY / "per_view.json"))["ours_30000"]["PSNR"]
    c = json.load(open(COLMAP / "per_view.json"))["ours_30000"]["PSNR"]
    gap = sorted(g, key=lambda v: c[v] - g[v])
    return gap[len(gap) // 2]


def gantry_colmap(out):
    rows = []
    for split in ("train", "test"):
        v = _pick(split)
        d = lambda run, kind: rgb(run / split / "ours_30000" / kind / v)
        gt, rg, rc = d(COLMAP, "gt"), d(GANTRY, "renders"), d(COLMAP, "renders")
        # crop: the target is where the gantry render differs most from the photo (the rest is plain floor and water)
        diff = cv2.GaussianBlur(np.abs(rg.astype(float) - gt).sum(2), (0, 0), 15)
        cy, cx = np.unravel_index(np.argmax(diff), diff.shape)
        h, w = 220, 330
        y0, x0 = int(np.clip(cy - h // 2, 0, gt.shape[0] - h)), int(np.clip(cx - w // 2, 0, gt.shape[1] - w))
        rows.append((split, v, [im[y0:y0 + h, x0:x0 + w] for im in (gt, rg, rc)]))
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.0), layout="constrained")
    for r, (split, v, ims) in enumerate(rows):
        for c, (im, title) in enumerate(zip(ims, ("Photo", "Gantry poses", "COLMAP poses"))):
            axes[r, c].imshow(im)
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(title, fontsize=8)
        axes[r, 0].set_ylabel(f"{split.capitalize()} view", fontsize=8)
    fig.savefig(out / "uxo_gantry_colmap.pdf", dpi=300)
    print("wrote", out / "uxo_gantry_colmap.pdf", [(s, v) for s, v, _ in rows])


def turbidity(out, k=119):
    meta = json.load(open(SCENE / "transforms.json"))
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.2), layout="constrained")
    for ax, level in zip(axes, ("", "_T1", "_T3", "_T5")):
        scene = SCENE.parent / (SCENE.name + level)
        ax.imshow(rgb(scene / meta["frames"][k]["file_path"]))
        ax.set_title(level[1:] or "Clear", fontsize=8)
        ax.axis("off")
    fig.savefig(out / "uxo_turbidity_levels.pdf", dpi=300)
    print("wrote", out / "uxo_turbidity_levels.pdf")


def opening(out, k=119):
    meta = json.load(open(SCENE / "transforms.json"))
    fr, son = meta["frames"][k], meta["sonar"]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 1.75), layout="constrained", width_ratios=[1.78, 1.78, 1])
    for ax, level, title in zip(axes, ("", "_T5"), ("Camera, clear water", "Camera, turbid water (T5)")):
        ax.imshow(rgb(SCENE.parent / (SCENE.name + level) / fr["file_path"]))
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    # polar (range rows, bearing columns) -> fan in metres: x = r sin(b) across, y = r cos(b) forward
    polar = np.load(SCENE / fr["sonar_file_path"]).astype(float)
    r, b = np.asarray(son["ranges"]), np.asarray(son["bearings"])
    R, B = np.meshgrid(r, b, indexing="ij")
    ax = axes[2]
    ax.pcolormesh(R * np.sin(B), R * np.cos(B), polar, cmap="gray", vmin=0, vmax=np.percentile(polar, 99.9),
                  shading="nearest", rasterized=True)
    ax.set_aspect("equal")
    ax.set_facecolor("white")
    ax.set_title("Sonar", fontsize=8)
    ax.set_xlabel("Across [m]", fontsize=7), ax.set_ylabel("Range [m]", fontsize=7)
    ax.tick_params(labelsize=6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(out / "intro_camera_sonar.pdf", dpi=300)
    print("wrote", out / "intro_camera_sonar.pdf", fr["file_path"], fr["sonar_file_path"])


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path.home() / "Dev/thesis/Thesis/figs")
    a = ap.parse_args()
    gt_overlay(a.out)
    gantry_colmap(a.out)
    turbidity(a.out)
    opening(a.out)
