"""Synthetic turbidity for the UXO scenes: the clear tank images re-rendered as if the water were murkier.

Why: UXO has ground-truth geometry (uxo_gt.py) but was recorded in clear water. Adding turbidity to the camera images
(the sonar is unaffected by turbidity, so its frames stay as recorded) gives a series of scenes with the same
geometry and increasing turbidity, on which camera-only and camera + sonar methods can be compared against the mesh.

Image formation (SeaThru model, as SeaSplat assumes; Depth-Jitter, Rahman et al., OCEANS 2025, Eq. 7 with the
recorded images taken as clear, z_p = 0), per pixel and colour channel c, in LINEAR light:
    I_c = J_c exp(-beta_c z) + B_c (1 - exp(-gamma_c z))
  J = clear image (the recorded JPEG, sRGB-decoded), z = range along the pixel's ray (m), beta = attenuation,
  gamma = backscatter coefficient (= beta here, an assumption), B = veiling light (colour of infinitely deep water).
Unlike Depth-Jitter (random parameters per image, for classifier training), one water body per level is shared by all
views, so the scene stays multi-view consistent. Not modelled: forward scattering (blur), sensor noise, the light
falling off with distance from the tank lamps; the synthetic levels are therefore easier than real water at the same
attenuation.

Range z: first surface hit by the pixel's ray in a simple geometric scene, NOT a trained 3DGS model (its depth away
from the target is unreliable: haze Gaussians on the dark walls, 25 deg false floor tilt; found 2026-12-02).
  target      the GT mesh (uxo_gt.py), z-buffer of surface samples
  floor       plane fitted to the COLMAP points (robust); it comes out tilted ~7 deg in the scene frame (left-back
              corner ~23 cm above the right-back one) - real or COLMAP bending far from the target, not known
  walls       three vertical planes (left, back, right), from where the floor meets the walls: strongest dark->bright
              row step per image column, intersected with the floor plane, over every 4th view; per wall the median
              of the points in a hand-set window (TANK_WINDOWS), checked by projecting the box into the images
  not modelled: the stand pole and the marker cube (user decision 2026-12-03: the cube's fitted position is off by
              ~100 px in ~30 frames, so it gets floor/wall range, wrong by 0.3-0.5 m but without false edges)
Wall and floor errors of 5-10 cm change the haze there by ~2 % of B (dark walls, smooth exp); fine for this purpose.

Water (user decisions 2026-12-03, option B): attenuation ratios from Akkaynak et al., "What is the space of
attenuation coefficients in underwater computer vision?", CVPR 2017, Fig. 3d (effective RGB beta for the Jerlov
coastal types, Nikon D90 sensitivities, read off the plot at the short-range end, +-0.03 1/m). T1 = type 7C,
T2 = type 9C, T3-T5 = the 9C ratio scaled until the target (0.92 m) keeps 30 / 15 / 7 % of its green light; T3-T5 are
beyond the Jerlov range (turbid harbours/tanks; the Sonar-MASt3R tank fit gave beta_G ~2.4 /m). B: the colour of
light after 1 m of 9C water (olive green), scaled so its luminance is B_LUMA_FACTOR x the median of the lit floor.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import uxo_gt  # noqa: E402

SCENE = Path(__file__).parent / "prepared/uxo/20lbs_incendiary_2023-09-21_120653_colmap_sonarcal"
TARGET_RANGE = 0.92                                   # m, median camera-target distance of the incendiary recording
JERLOV = {"7C": np.array([0.55, 0.54, 0.77]),         # Akkaynak et al. 2017 Fig. 3d, 1/m, R G B (read off the plot)
          "9C": np.array([0.70, 0.80, 1.30])}
LEVELS = {"T1": JERLOV["7C"], "T2": JERLOV["9C"],
          **{f"T{k}": JERLOV["9C"] * -np.log(t) / TARGET_RANGE / JERLOV["9C"][1] for k, t in ((3, .30), (4, .15), (5, .07))}}
B_LUMA_FACTOR = 1.25
# (x, y) windows of the floor/wall edge points that belong to each wall, set by hand from the top view (2026-12-03)
TANK_START = {"left": 0.07, "back": 1.98, "right": 2.32}   # first fit with a horizontal floor (2026-12-03)
TANK_WINDOWS = {"left": lambda x, y: (x < 0.4) & (y < 1.85), "back": lambda x, y: (x > 0.3) & (x < 2.0) & (y > 1.85),
                "right": lambda x, y: (x > 2.1) & (y < 2.1)}


# ---------------------------------------------------------------------------------------------------------- geometry

def fit_floor(scene: Path, exclude: list[tuple[float, float, float]], walls: dict) -> np.ndarray:
    """Floor plane z = a x + b y + c from the COLMAP points between z -2.05 and -1.65 m inside the walls (Huber IRLS;
    ~3k points beyond the back wall, likely wall texture or reflections, otherwise halve the tilt); `exclude` =
    (x, y, radius) discs around objects standing on the floor (target, cube)."""
    X, _ = uxo_gt.colmap_points_world(scene)
    q = X[(X[:, 2] > -2.05) & (X[:, 2] < -1.65) & (X[:, 0] > walls["left"]) & (X[:, 0] < walls["right"])
          & (X[:, 1] < walls["back"])]
    for x, y, r in exclude:
        q = q[np.hypot(q[:, 0] - x, q[:, 1] - y) > r]
    A = np.c_[q[:, :2], np.ones(len(q))]
    w = np.ones(len(q))
    for _ in range(10):
        sol = np.linalg.lstsq(A * w[:, None], q[:, 2] * w, rcond=None)[0]
        r = q[:, 2] - A @ sol
        s = 1.4826 * np.median(np.abs(r))
        w = np.sqrt(np.minimum(1, 1.5 * s / np.maximum(np.abs(r), 1e-9)))
    return sol


def floor_wall_edges(meta: dict, scene: Path, floor: np.ndarray, step: int = 4) -> np.ndarray:
    """(N, 2) top-view points where the floor meets a wall: per image column the strongest dark->bright row step in
    the lower half (the walls are dark, the lit floor bright), kept if stronger than the image's median, and the
    pixel ray intersected with the floor plane. Includes lighting edges (they form arcs around the camera path)."""
    f, pts = meta["fl_x"], []
    for k in range(0, len(meta["frames"]), step):
        fr = meta["frames"][k]
        M = np.array(fr["transform_matrix"])
        img = cv2.imread(str(scene / fr["file_path"])).astype(float).sum(2)
        dy = np.diff(cv2.GaussianBlur(img, (0, 0), 6), axis=0)[560:1060]
        u = np.arange(40, 1900, 30)
        v, s = 560 + dy[:, u].argmax(0), dy[:, u].max(0)
        u, v = u[s > np.median(s)], v[s > np.median(s)]
        d = np.c_[(u - meta["cx"]) / f, -(v - meta["cy"]) / f, -np.ones(len(u))] @ M[:3, :3].T
        o = M[:3, 3]
        t = (floor @ [o[0], o[1], 1] - o[2]) / (d[:, 2] - floor[0] * d[:, 0] - floor[1] * d[:, 1])
        pts.append((o + t[:, None] * d)[:, :2])
    return np.concatenate(pts)


def fit_tank(scene: Path = SCENE) -> dict:
    """Floor plane and the three wall positions (vertical planes x = left, y = back, x = right) in the scene frame."""
    meta = json.load(open(scene / "transforms.json"))
    walls = dict(TANK_START)
    for _ in range(3):                                   # floor inside the walls <-> walls on the floor
        floor = fit_floor(scene, exclude=[(1.24, 1.42, 0.3), (0.56, 1.65, 0.25)], walls=walls)
        xy = floor_wall_edges(meta, scene, floor)
        for name, window in TANK_WINDOWS.items():
            p = xy[window(xy[:, 0], xy[:, 1])]
            if name == "back":   # densest y row (lighting arcs spread over y, the wall base is a line)
                h, e = np.histogram(p[:, 1], bins=np.arange(1.85, 2.5, 0.01))
                walls[name] = float(np.median(p[np.abs(p[:, 1] - e[h.argmax()] - 0.005) < 0.03, 1]))
            else:
                walls[name] = float(np.median(p[:, 0]))
        print("  tank fit: floor z = %+.4f x %+.4f y %+.4f" % tuple(floor), {k: round(v, 3) for k, v in walls.items()})
    return {"floor_z_eq_ax_by_c": floor.tolist(), "walls_m": walls, "edge_points": xy}


def pixel_rays(meta: dict, frame: dict, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Camera centre (3,) and unit ray directions (H, W, 3) in the scene frame (pinhole, transforms.json OpenGL)."""
    W, H = round(meta["w"] * scale), round(meta["h"] * scale)
    f, cx, cy = meta["fl_x"] * scale, meta["cx"] * scale, meta["cy"] * scale
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    M = np.array(frame["transform_matrix"])
    d = np.stack([(u - cx) / f, -(v - cy) / f, -np.ones_like(u)], -1) @ M[:3, :3].T
    return M[:3, 3], d / np.linalg.norm(d, axis=-1, keepdims=True)


def plane_range(o: np.ndarray, d: np.ndarray, n: np.ndarray, c: float) -> np.ndarray:
    """Range along unit rays d from o to the plane n.x = c (inf if parallel or behind)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (c - o @ n) / (d @ n)
    return np.where(s > 0, s, np.inf)


def mesh_range(o: np.ndarray, R: np.ndarray, meta: dict, pts: np.ndarray, H: int, W: int, scale: float) -> np.ndarray:
    """(H, W) range to the nearest mesh surface sample (inf where none), small holes closed with a 3x3 min filter."""
    f, cx, cy = meta["fl_x"] * scale, meta["cx"] * scale, meta["cy"] * scale
    pc = (pts - o) @ R                                    # OpenGL camera axes
    z = -pc[:, 2]
    u = np.floor(f * pc[:, 0] / z + cx).astype(int)
    v = np.floor(-f * pc[:, 1] / z + cy).astype(int)
    ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    r = np.full(H * W, np.inf)
    np.minimum.at(r, v[ok] * W + u[ok], np.linalg.norm(pc[ok], axis=1))
    r = r.reshape(H, W)
    closed = cv2.erode(np.where(np.isfinite(r), r, 1e3).astype(np.float32), np.ones((3, 3), np.uint8))
    return np.where(np.isfinite(r), r, np.where(closed < 1e3, closed, np.inf))


def scene_range(meta: dict, frame: dict, tank: dict, mesh_pts: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """(H, W) range (m) to the first surface: target mesh, floor plane or one of the three walls."""
    o, d = pixel_rays(meta, frame, scale)
    a, b, c = tank["floor_z_eq_ax_by_c"]
    w = tank["walls_m"]
    r = np.minimum.reduce([plane_range(o, d, np.array([-a, -b, 1.0]), c),
                           plane_range(o, d, np.array([1.0, 0, 0]), w["left"]),
                           plane_range(o, d, np.array([1.0, 0, 0]), w["right"]),
                           plane_range(o, d, np.array([0, 1.0, 0]), w["back"])])
    R = np.array(frame["transform_matrix"])[:3, :3]
    return np.minimum(r, mesh_range(o, R, meta, mesh_pts, *r.shape, scale))


def mesh_samples(n: int = 6_000_000, seed: int = 0) -> np.ndarray:
    g = np.load(SCENE / "gt_mesh.npz")
    V, F = g["vertices"].astype(np.float64), g["faces"]
    rng = np.random.default_rng(seed)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    t = rng.choice(len(F), n, p=area / area.sum())
    s, r2 = np.sqrt(rng.random(n)), rng.random(n)
    return (1 - s)[:, None] * a[t] + (s * (1 - r2))[:, None] * b[t] + (s * r2)[:, None] * c[t]


# ------------------------------------------------------------------------------------------------------------- water

def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def add_water(J: np.ndarray, z: np.ndarray, beta: np.ndarray, B: np.ndarray, gamma: np.ndarray | None = None):
    """J (H, W, 3) linear RGB, z (H, W) range in m -> turbid linear RGB."""
    gamma = beta if gamma is None else gamma
    return J * np.exp(-beta * z[..., None]) + B * (1 - np.exp(-gamma * z[..., None]))


LUMA = np.array([0.2126, 0.7152, 0.0722])                # Rec. 709 / sRGB luminance weights (linear RGB)


def veiling_light(meta: dict, scene: Path, tank: dict, mesh_pts: np.ndarray, step: int = 16) -> tuple[np.ndarray, float]:
    """B: colour of white light after 1 m of 9C water, luminance B_LUMA_FACTOR x the median linear luminance of the
    lit floor (floor pixels closer than 1.3 m, every `step`-th view, half resolution)."""
    lum = []
    for fr in meta["frames"][::step]:
        z = scene_range(meta, fr, tank, mesh_pts, 0.5)
        o, d = pixel_rays(meta, fr, 0.5)
        a, b, c = tank["floor_z_eq_ax_by_c"]
        on_floor = np.isclose(z, plane_range(o, d, np.array([-a, -b, 1.0]), c)) & (z < 1.3)
        J = srgb_to_linear(cv2.resize(cv2.imread(str(scene / fr["file_path"]))[..., ::-1] / 255.0, z.shape[::-1],
                                      interpolation=cv2.INTER_AREA))
        lum.append((J @ LUMA)[on_floor])
    floor = float(np.median(np.concatenate(lum)))
    colour = np.exp(-JERLOV["9C"] * 1.0)
    return colour / (colour @ LUMA) * B_LUMA_FACTOR * floor, floor


# -------------------------------------------------------------------------------------------------------------- main

def preview(views=(9, 129, 189, 249), out: Path = Path(__file__).parent / "outputs/turbidity_preview.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta = json.load(open(SCENE / "transforms.json"))
    tank = fit_tank()
    print("floor z = %+.4f x %+.4f y %+.4f" % tuple(tank["floor_z_eq_ax_by_c"]), "walls", tank["walls_m"])
    pts = mesh_samples(2_000_000)
    B, floor = veiling_light(meta, SCENE, tank, pts)
    print(f"lit floor median linear luminance {floor:.4f}; B = {B.round(4)} (linear RGB)")
    for k, beta in LEVELS.items():
        print(f"  {k}: beta = {beta.round(2)} 1/m, target keeps {np.exp(-beta * TARGET_RANGE).round(2)} (R G B)")
    fig, ax = plt.subplots(len(views), 2 + len(LEVELS), figsize=(4 * (2 + len(LEVELS)), 2.5 * len(views)))
    for row, k in zip(ax, views):
        fr = meta["frames"][k]
        z = scene_range(meta, fr, tank, pts, 0.5)
        J = srgb_to_linear(cv2.resize(cv2.imread(str(SCENE / fr["file_path"]))[..., ::-1] / 255.0, z.shape[::-1],
                                      interpolation=cv2.INTER_AREA))
        row[0].imshow(linear_to_srgb(J))
        row[0].set_title(f"{fr['file_path']} clear", fontsize=9)
        im = row[1].imshow(z, cmap="cividis", vmin=0.5, vmax=2.5)
        row[1].set_title("range (m)", fontsize=9)
        fig.colorbar(im, ax=row[1], fraction=0.03)
        for a, (name, beta) in zip(row[2:], LEVELS.items()):
            a.imshow(linear_to_srgb(add_water(J, z, beta, B)))
            a.set_title(name, fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    plt.tight_layout()
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=60)
    print("wrote", out)


def write(levels=("T1", "T3", "T5"), quality: int = 95) -> list[Path]:
    """One scene per level, <SCENE>_<level>: camera images regenerated at full resolution (same file names, JPEG
    `quality`), everything else (sonar frames, points, GT mesh) symlinked to SCENE; transforms.json copied with the
    water parameters and tank geometry under "turbidity". Range maps are computed once per frame for all levels."""
    meta = json.load(open(SCENE / "transforms.json"))
    tank = fit_tank()
    pts = mesh_samples()
    B, floor = veiling_light(meta, SCENE, tank, pts)
    outs = {k: SCENE.with_name(f"{SCENE.name}_{k}") for k in levels}
    for k, out in outs.items():
        (out / "images").mkdir(parents=True, exist_ok=True)
        for item in SCENE.iterdir():
            if item.name not in ("transforms.json", "images") and not (out / item.name).exists():
                (out / item.name).symlink_to(item.resolve())
        m = json.loads(json.dumps(meta))
        m["turbidity"] = {"level": k, "beta_rgb_per_m": LEVELS[k].tolist(), "gamma_rgb_per_m": LEVELS[k].tolist(),
                          "B_inf_linear_rgb": B.tolist(), "lit_floor_luminance_linear": floor,
                          "target_transmission_rgb_at_m": [np.exp(-LEVELS[k] * TARGET_RANGE).tolist(), TARGET_RANGE],
                          "tank": {k2: v for k2, v in tank.items() if k2 != "edge_points"},
                          "source_scene": str(SCENE), "linear_light": "sRGB decode -> model -> sRGB encode",
                          "generator": "camera-sonar-3dgs/uxo_turbidity.py (module docstring)"}
        json.dump(m, open(out / "transforms.json", "w"), indent=1)
    for n, fr in enumerate(meta["frames"]):
        z = scene_range(meta, fr, tank, pts)
        J = srgb_to_linear(cv2.imread(str(SCENE / fr["file_path"]))[..., ::-1] / 255.0)
        for k, out in outs.items():
            I = np.round(linear_to_srgb(add_water(J, z, LEVELS[k], B)) * 255).astype(np.uint8)
            cv2.imwrite(str(out / fr["file_path"]), I[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        if n % 50 == 0:
            print(f"  frame {n}/{len(meta['frames'])}", flush=True)
    return list(outs.values())


if __name__ == "__main__":
    {"preview": preview, "write": write}[sys.argv[1] if len(sys.argv) > 1 else "preview"]()
