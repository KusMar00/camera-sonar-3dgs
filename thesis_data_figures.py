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

5. range_correction: one cleaned sonar frame with the nearest mesh range per beam before and after the -3.44 cm
                 boresight shift (uxo_gt.fit_sonar_translation), and the measured-minus-mesh range of all beams of the
                 odd frames (held out from the fit) before and after.
6. sonar_cleaning: one ARIS frame as recorded and after the training reader's cleaning (MAD, 5 sigma).
7. mast3r_examples: Sonar-MASt3R camera images at levels 1, 4 and 8 from about the same arm pose, and the level-1
                 sonar frame as a fan.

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


# ------------------------------------------------------------------------------------- sonar range correction (5)
BLUE, VERMILLION = (0 / 255, 114 / 255, 178 / 255), (213 / 255, 94 / 255, 0 / 255)   # Okabe-Ito


def _clean(polar):
    import sys
    sys.path.insert(0, str(Path.home() / "Dev/underwater-splatting/scene"))
    from sonar_camera_reader import clean_mad                         # the training reader's cleaning (k = 5)
    return clean_mad(polar, 5.0)


def _mesh_edge(scene, k, P, n_elev=40):
    """Range of the nearest mesh surface per beam (nan where the beam misses the mesh), as in uxo_gt.sonar_edges."""
    meta = json.load(open(scene / "transforms.json"))
    b, vfov = np.asarray(meta["sonar"]["bearings"]), meta["sonar"]["vertical_fov"]
    s2w = np.array(meta["frames"][k]["sonar_transform_matrix"])
    p = (P - s2w[:3, 3]) @ s2w[:3, :3]
    r, th = np.linalg.norm(p, axis=1), np.arctan2(p[:, 0], p[:, 2])
    ph = np.arctan2(p[:, 1], np.hypot(p[:, 0], p[:, 2]))
    ok = (np.abs(ph) < vfov / 2) & (th > b[0]) & (th < b[-1]) & (p[:, 2] > 0)
    bi = np.abs(th[ok, None] - b[None]).argmin(1)
    edge = np.full(len(b), np.nan)
    np.fmin.at(edge, bi, r[ok])
    return edge


def range_correction(out, k=119):
    """Left: one cleaned sonar frame (polar, cropped to the target) with the range of the nearest mesh surface per
    beam, with the sonar poses before and after the -3.44 cm boresight shift. Right: measured minus mesh range over
    all beams of the odd frames (the frames not used in the fit), before and after."""
    from uxo_gt import mesh_surface_samples, sonar_edges
    before = SCENE.with_name(SCENE.name.replace("_sonarcal", ""))
    meta = json.load(open(SCENE / "transforms.json"))
    gt = np.load(SCENE / "gt_mesh.npz")
    P = mesh_surface_samples(gt["vertices"].astype(float), gt["faces"])
    r, b = np.asarray(meta["sonar"]["ranges"]), np.degrees(meta["sonar"]["bearings"])
    polar = _clean(np.load(SCENE / meta["frames"][k]["sonar_file_path"]))
    e0, e1 = _mesh_edge(before, k, P), _mesh_edge(SCENE, k, P)
    fig, (a, h) = plt.subplots(1, 2, figsize=(6.3, 2.2), layout="constrained", width_ratios=[1.2, 1])
    a.pcolormesh(b, r, polar, cmap="gray_r", vmin=0, vmax=np.percentile(polar[polar > 0], 99), shading="nearest",
                 rasterized=True)
    a.plot(b, e0, color=VERMILLION, lw=1.2, ls="--", label="Mesh, before")
    a.plot(b, e1, color=BLUE, lw=1.2, label="Mesh, after")
    rows = np.nanmin(e1)
    a.set_ylim(rows - 0.1, np.nanmax(e0) + 0.15), a.set_xlim(b[0], b[-1])
    a.set_xlabel("Bearing [deg]", fontsize=7), a.set_ylabel("Range [m]", fontsize=7)
    a.tick_params(labelsize=6), a.legend(fontsize=6, loc="lower right", frameon=False)
    a.set_title(f"Cleaned sonar frame (test view {meta['frames'][k]['file_path'][-10:-4]})", fontsize=8)
    odd = list(range(1, len(meta["frames"]), 2))
    m0, m1 = sonar_edges(before, odd), sonar_edges(SCENE, odd)
    bins = np.linspace(-8, 8, 65)
    for m, c, lab in ((m0, VERMILLION, "Before"), (m1, BLUE, "After")):
        e = 100 * m["e"]
        h.hist(e, bins, color=c, alpha=0.55, label=f"{lab} (median {np.median(e) + 0:.1f} cm)".replace("-0.0", "0.0"))
    h.axvline(0, color="0.3", lw=0.6)
    h.set_xlabel("Measured minus mesh range [cm]", fontsize=7), h.set_ylabel("Beams", fontsize=7)
    h.tick_params(labelsize=6), h.legend(fontsize=6, frameon=False, loc="upper left")
    h.set_title("All beams, odd frames (not used in the fit)", fontsize=8)
    for ax in (a, h):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.savefig(out / "uxo_range_correction.pdf", dpi=300)
    print("wrote", out / "uxo_range_correction.pdf", "median before/after [cm]", 100 * np.median(m0["e"]),
          100 * np.median(m1["e"]), "n", len(m0["e"]), len(m1["e"]))


# --------------------------------------------------------------------------------------------- sonar cleaning (6)
def sonar_cleaning(out, k=119):
    """The same ARIS frame as recorded and after cleaning, as polar images (range up, bearing across)."""
    meta = json.load(open(SCENE / "transforms.json"))
    r, b = np.asarray(meta["sonar"]["ranges"]), np.degrees(meta["sonar"]["bearings"])
    raw = np.load(SCENE / meta["frames"][k]["sonar_file_path"]).astype(float)
    clean = _clean(raw)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6), layout="constrained", sharey=True)
    for ax, img, t in zip(axes, (raw, clean), ("As recorded", "Cleaned")):
        ax.pcolormesh(b, r, img, cmap="gray", vmin=0, vmax=np.percentile(raw, 99.9), shading="nearest",
                      rasterized=True)                                 # same scale in both panels
        ax.set_title(f"{t}, {100 * (img > 0).mean():.2f} % non-zero" if t == "Cleaned" else t, fontsize=8)
        ax.set_xlabel("Bearing [deg]", fontsize=7)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("Range [m]", fontsize=7)
    fig.savefig(out / "uxo_sonar_cleaning.pdf", dpi=300)
    print("wrote", out / "uxo_sonar_cleaning.pdf", "non-zero after cleaning", (clean > 0).mean())


# ----------------------------------------------------------------------------------- Sonar-MASt3R examples (7)
MAST3R = Path(__file__).parent / "prepared/sonar_mast3r"
MAST3R_LEVELS = (("dataset1_colmap", "Level 1"), ("dataset7_transfer", "Level 4"), ("dataset15_transfer", "Level 8"))


def mast3r_examples(out, k=150):
    """Camera image at levels 1, 4 and 8 from about the same arm pose (the frame whose camera position is closest to
    frame k of level 1), and the sonar frame of level 1 as a fan (resampled polar image, Section sonar images)."""
    ref = json.load(open(MAST3R / MAST3R_LEVELS[0][0] / "transforms.json"))
    c0 = np.array(ref["frames"][k]["transform_matrix"])[:3, 3]
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.45), layout="constrained", width_ratios=[1.33, 1.33, 1.33, 1.5])
    for ax, (d, t) in zip(axes, MAST3R_LEVELS):
        m = json.load(open(MAST3R / d / "transforms.json"))
        c = np.array([f["transform_matrix"] for f in m["frames"]])[:, :3, 3]
        j = int(np.linalg.norm(c - c0, axis=1).argmin())
        ax.imshow(rgb(MAST3R / d / m["frames"][j]["file_path"]))
        ax.set_title(t, fontsize=8), ax.axis("off")
        print(t, "frame", j, "camera offset to level-1 frame [cm]", 100 * np.linalg.norm(c[j] - c0))
    son = ref["sonar"]
    polar = np.load(MAST3R / MAST3R_LEVELS[0][0] / ref["frames"][k]["sonar_file_path"]).astype(float)
    R, B = np.meshgrid(np.asarray(son["ranges"]), np.asarray(son["bearings"]), indexing="ij")
    ax = axes[3]
    ax.pcolormesh(R * np.sin(B), R * np.cos(B), polar, cmap="gray", vmin=0, vmax=np.percentile(polar, 99.9),
                  shading="nearest", rasterized=True)
    ax.set_aspect("equal"), ax.set_title("Sonar, level 1", fontsize=8)
    ax.set_xlabel("Across [m]", fontsize=7), ax.set_ylabel("Range [m]", fontsize=7), ax.tick_params(labelsize=6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(out / "mast3r_examples.pdf", dpi=300)
    print("wrote", out / "mast3r_examples.pdf")


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path.home() / "Dev/thesis/Thesis/figs")
    ap.add_argument("--only", nargs="+", help="function names, e.g. range_correction")
    a = ap.parse_args()
    for fn in a.only or ["gt_overlay", "gantry_colmap", "turbidity", "opening", "range_correction", "sonar_cleaning",
                         "mast3r_examples"]:
        globals()[fn](a.out)
