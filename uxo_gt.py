"""Ground-truth geometry for UXO scenes: place the dataset's 3D model of the target in our metric scene frame.

The models in /data/datasets/uxo/3d_models/ are Agisoft Metashape photogrammetry meshes in arbitrary units and an
arbitrary frame (incindiary.obj spans 5.4 x 1.6 x 1.7 units). The dataset gives the target origin but no orientation.
So the model is a SHAPE reference only: we fit a similarity transform (scale, rotation, translation) that places it in
the scene frame of the COLMAP export, which is metric through its alignment to the gantry (transforms.json "poses").

Nothing here uses a trained 3DGS model: the reference must not come from any method we evaluate. Inputs are the
COLMAP poses (shared by all methods), the COLMAP sparse points and the GoPro images.

Fit, 2026-12-01 (incendiary, scene 20lbs_incendiary_2023-09-21_120653_colmap):
1. Scale and axis from two landmarks: the centres of the two end faces (ring end with the inner fuze ring, broken open
   end), picked by hand in 5 frames (LANDMARKS, pixels of the undistorted 1920x1080 images), triangulated with the
   COLMAP poses (reprojection 5-16 px). On the mesh, the same ends are the extremes along its principal axis; the
   ring end has vertices close to the axis (the inner ring). Casing length 34.1 cm, scale fixed from here on.
2. Roll by rigid ICP of the orange COLMAP casing points (scale fixed) - only a start: the casing is flattened
   (cross-section ~1.8 x 1.1-1.5 mesh units) and only its upper half is seen, so the points cannot fix the roll.
3. Rotation and translation (6 DOF, scale fixed) by maximising silhouette IoU against casing masks (seeded GrabCut:
   rust-coloured pixels = foreground, teal water/floor and pixels far from the casing = background) on 26 frames
   (every 10th); 26 other frames (5, 15, ...) held out. Several roll starts; the best ones reach the same pose.
Result: held-out IoU 0.868 (train 0.869), COLMAP casing points -> mesh median 3.2 mm, p90 7.1 mm.

Known limits (state them with any number computed from this mesh):
- Scale: the silhouettes alone prefer a 5 % smaller mesh (32.3 cm, IoU 0.898), the landmarks and the COLMAP points the
  34.1 cm one (user decision 2026-12-01: landmark scale). So the scale is uncertain by ~5 %, i.e. ~1.7 cm in length.
  Likely cause: the mesh's width/length ratio differs slightly from the real casing, or the masks are thin.
- Position and scale inherit COLMAP's errors (2 cm position residual to the gantry, prepare_uxo.ipynb step 7).
Rejected first attempt: ICP with free scale converged to 31-46 cm depending on the start, each with a few-mm residual,
and the overlay showed it wrong. A small point residual does not prove a correct scale.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

MODELS = Path("/data/datasets/uxo/3d_models")

# Hand-picked end-face centres (u, v) per frame index of the _colmap scene (crops with pixel grid, 2026-12-01).
LANDMARKS = {
    "ring":   {10: (1087, 609), 60: (1144, 681), 120: (1247, 807), 180: (1168, 870), 240: (1050, 921)},
    "broken": {10: (915, 797), 60: (782, 829), 120: (720, 819), 180: (713, 720), 240: (845, 681)},
}


# ---------------------------------------------------------------------------------------------------------------- io

def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (N, 3) and triangle indices (M, 3) of a Wavefront OBJ (colours, uv and normals ignored)."""
    V, F = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append(line.split()[1:4])
        elif line.startswith("f "):
            F.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    return np.array(V, float), np.array(F)


def colmap_points_world(scene: Path) -> tuple[np.ndarray, np.ndarray]:
    """COLMAP sparse points of an exported UXO COLMAP scene in the scene (world) frame, with their RGB colours."""
    meta = json.load(open(scene / "transforms.json"))
    p = meta["poses"]
    s, R, t = p["alignment_scale"], np.array(p["alignment_R"]), np.array(p["alignment_t"])
    model = Path(p["colmap_model"])
    model = model if model.is_absolute() else scene.parents[2] / model
    rows = [l.split() for l in open(model / "points3D.txt") if not l.startswith("#")]
    X = np.array([r[1:4] for r in rows], float)
    rgb = np.array([r[4:7] for r in rows], float)
    return s * X @ R.T + t, rgb


def casing_points(scene: Path, radius: float = 0.5) -> np.ndarray:
    """Orange COLMAP points near the target origin (colour test as in prepare_uxo.ipynb's casing check)."""
    xyz, rgb = colmap_points_world(scene)
    origin = np.array(json.load(open(scene / "transforms.json"))["target_transform_matrix"])[:3, 3]
    near = np.linalg.norm(xyz - origin, axis=1) < radius
    orange = (rgb[:, 0] > rgb[:, 2] + 40) & (rgb[:, 0] > 80)
    return xyz[near & orange]


def projection(meta: dict, k: int, scale: float = 1.0) -> np.ndarray:
    """3x4 projection matrix of frame k (transforms.json is OpenGL camera-to-world; flipped to OpenCV); `scale`
    scales the image (0.5 = half resolution)."""
    K = np.array([[meta["fl_x"], 0, meta["cx"]], [0, meta["fl_y"], meta["cy"]], [0, 0, 1]])
    K[:2] *= scale
    c2w = np.array(meta["frames"][k]["transform_matrix"])
    c2w[:3, 1:3] *= -1
    return K @ np.linalg.inv(c2w)[:3]


# ---------------------------------------------------------------------------------------------------------- geometry

def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity (s, R, t) minimising |dst - (s R src + t)|^2 (Umeyama 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / a.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation (no scale) minimising |dst - (R src + t)|^2."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - mu_d).T @ (src - mu_s))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, mu_d - R @ mu_s


def _pca(x):
    c = x.mean(0)
    _, _, vt = np.linalg.svd(x - c, full_matrices=False)
    if np.linalg.det(vt) < 0:
        vt[2] *= -1
    return c, vt                                     # rows = principal axes, right-handed


def _rot(axis, angle):
    return Rotation.from_rotvec(axis / np.linalg.norm(axis) * angle).as_matrix()


def triangulate(meta: dict, obs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Linear (DLT) triangulation of one point seen in several frames; returns the point and reprojection errors."""
    A = []
    for k, (u, v) in obs.items():
        P = projection(meta, k)
        A += [u * P[2] - P[0], v * P[2] - P[1]]
    X = np.linalg.svd(np.array(A))[2][-1]
    X = X[:3] / X[3]
    err = [np.linalg.norm((lambda q: q[:2] / q[2])(projection(meta, k) @ np.r_[X, 1]) - o) for k, o in obs.items()]
    return X, np.array(err)


def mesh_ends(mesh: np.ndarray, slab: float = 0.03) -> dict:
    """End-face centres of the mesh: lateral centre of the outer `slab` fraction at each end of the principal axis,
    placed at the 0.5 % / 99.5 % axis quantile. The ring end is the one whose slab has vertices closer to the axis."""
    c, V = _pca(mesh)
    a = (mesh - c) @ V[0]
    ends = []
    for sel, q in ((a < np.quantile(a, slab), 0.005), (a > np.quantile(a, 1 - slab), 0.995)):
        e = mesh[sel]
        lat = e.mean(0) - ((e.mean(0) - c) @ V[0]) * V[0]               # lateral centre, on the axis-normal plane
        r = np.linalg.norm((e - e.mean(0)) - np.outer((e - e.mean(0)) @ V[0], V[0]), axis=1)
        ends.append((lat + np.quantile(a, q) * V[0], np.percentile(r, 10)))
    ring, broken = (ends[0][0], ends[1][0]) if ends[0][1] < ends[1][1] else (ends[1][0], ends[0][0])
    return {"ring": ring, "broken": broken}


def fit_landmarks(mesh: np.ndarray, pts: np.ndarray, world_ends: dict, iters: int = 40, keep: float = 0.8) -> dict:
    """Steps 1-2 of the module docstring: world = s R mesh + t with s and the axis from the end landmarks, roll by grid
    search and rigid trimmed ICP on the COLMAP casing points (scale fixed)."""
    me = mesh_ends(mesh)
    dm, dw = me["ring"] - me["broken"], world_ends["ring"] - world_ends["broken"]
    s = np.linalg.norm(dw) / np.linalg.norm(dm)
    R0 = _rot(np.cross(dm, dw), np.arccos(np.clip(dm @ dw / np.linalg.norm(dm) / np.linalg.norm(dw), -1, 1)))
    mid_m, mid_w = (me["ring"] + me["broken"]) / 2, (world_ends["ring"] + world_ends["broken"]) / 2

    def place(angle):
        R = _rot(dw, angle) @ R0
        return R, mid_w - s * R @ mid_m

    def score(R, t):
        d = cKDTree(s * mesh @ R.T + t).query(pts)[0]
        return np.median(d[d <= np.quantile(d, keep)])

    R, t = place(min(np.radians(np.arange(0, 360, 5)), key=lambda a_: score(*place(a_))))
    for _ in range(iters):
        d, j = cKDTree(s * mesh @ R.T + t).query(pts)
        k = d <= np.quantile(d, keep)
        R, t = kabsch(s * mesh[j[k]], pts[k])
    return {"scale": s, "R": R, "t": t}


# ------------------------------------------------------------------------------------------------------ silhouettes

def casing_mask(image_bgr: np.ndarray, near: np.ndarray) -> np.ndarray:
    """Casing mask by seeded GrabCut. Seeds: rust-coloured pixels inside `near` (a generous region around the casing,
    from the landmark fit) = sure foreground; teal pixels (water, floor) and everything outside `near` = sure
    background. Largest component, holes filled. Plain GrabCut from a box also took the lighter scratched floor."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(int)              # OpenCV hue 0..180
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    rust = (((h <= 30) | (h >= 165)) & (s >= 60) & (v >= 40)).astype(np.uint8)
    rust = cv2.erode(cv2.morphologyEx(rust, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), np.ones((5, 5), np.uint8))
    teal = (h >= 70) & (h <= 110) & (s >= 40)
    gc = np.full(h.shape, cv2.GC_PR_BGD, np.uint8)
    gc[~near] = cv2.GC_BGD
    gc[teal] = cv2.GC_BGD
    gc[(rust == 1) & near] = cv2.GC_FGD
    cv2.grabCut(image_bgr, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    fg = cv2.morphologyEx(((gc == 1) | (gc == 3)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    fg = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(fg)
    cv2.drawContours(out, cnts, -1, 1, -1)
    return out.astype(bool)


def silhouette(points: np.ndarray, P: np.ndarray, shape: tuple) -> np.ndarray:
    """Silhouette of a dense vertex set: project, mark pixels, close 1-px gaps. At quarter resolution this matches a
    triangle rasterisation of the incendiary mesh to IoU 0.99 and takes ~1 ms instead of ~200 ms."""
    q = np.c_[points, np.ones(len(points))] @ P.T
    uv = np.round(q[:, :2] / q[:, 2:]).astype(int)
    ok = (q[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
    out = np.zeros(shape, np.uint8)
    out[uv[ok, 1], uv[ok, 0]] = 1
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)


def fit_silhouette(scene: Path, world0: np.ndarray, train: list, hold: list, rolls=(0, 45, 315), scale=0.25) -> dict:
    """Step 3: rotation (about the casing centre) and translation of `world0` maximising the mean silhouette IoU over
    `train` frames at `scale` resolution; scale of the mesh unchanged. Returns the transform, IoUs and the masks."""
    meta = json.load(open(scene / "transforms.json"))
    masks, P = {}, {}
    for k in train + hold:
        image = cv2.imread(str(scene / meta["frames"][k]["file_path"]))
        near = silhouette(world0, projection(meta, k), image.shape[:2])
        near = cv2.dilate(near.astype(np.uint8), np.ones((121, 121), np.uint8)).astype(bool)
        masks[k] = cv2.resize(casing_mask(image, near).astype(np.uint8), None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_NEAREST).astype(bool)
        P[k] = projection(meta, k, scale)
    c0 = world0.mean(0)
    axis = _pca(world0)[1][0]

    def world(x):
        return (world0 - c0) @ Rotation.from_rotvec(x[:3]).as_matrix().T + c0 + x[3:]

    def iou(W, ks):
        r = []
        for k in ks:
            a = silhouette(W, P[k], masks[k].shape)
            r.append((a & masks[k]).sum() / (a | masks[k]).sum())
        return np.array(r)

    best = None
    for roll in rolls:
        x0 = np.r_[np.radians(roll) * axis, 0, 0, 0]
        r = minimize(lambda x: 1 - iou(world(x), train).mean(), x0, method="Powell",
                     bounds=[(a - 0.6, a + 0.6) for a in x0[:3]] + [(-0.05, 0.05)] * 3,
                     options={"xtol": 1e-3, "ftol": 1e-4, "maxfev": 400})
        if best is None or r.fun < best.fun:
            best = r
    W = world(best.x)
    return {"x": best.x, "world": W, "iou_train": iou(W, train), "iou_hold": iou(W, hold),
            "iou_start_hold": iou(world0, hold), "masks": masks}


# ------------------------------------------------------------------------------------------------------------- main

def place_mesh(scene: Path, model: str = "incindiary.obj") -> dict:
    """Full fit (module docstring). Returns aligned vertices, faces and diagnostics."""
    meta = json.load(open(scene / "transforms.json"))
    ends, errs = {}, {}
    for name, obs in LANDMARKS.items():
        ends[name], errs[name] = triangulate(meta, obs)
    V, F = load_obj(MODELS / model)
    pts = casing_points(scene)
    lm = fit_landmarks(V, pts, ends)
    world0 = lm["scale"] * V @ lm["R"].T + lm["t"]
    sil = fit_silhouette(scene, world0, train=list(range(0, len(meta["frames"]), 10)),
                         hold=list(range(5, len(meta["frames"]), 10)))
    d = cKDTree(sil["world"]).query(pts)[0]
    return {"vertices": sil["world"], "faces": F, "scale": lm["scale"], "landmarks": ends, "reprojection_px": errs,
            "iou_train": sil["iou_train"], "iou_hold": sil["iou_hold"], "iou_start_hold": sil["iou_start_hold"],
            "colmap_residual_m": d}


def write_gt(scene: Path, model: str = "incindiary.obj") -> Path:
    """Fit and write <scene>/gt_mesh.npz (vertices in the scene frame, faces) and gt_mesh.json (diagnostics)."""
    fit = place_mesh(scene, model)
    np.savez_compressed(scene / "gt_mesh.npz", vertices=fit["vertices"].astype(np.float32), faces=fit["faces"])
    r = fit["colmap_residual_m"]
    info = {
        "model": str(MODELS / model), "method": "uxo_gt.py (module docstring)",
        "scale_m_per_unit": fit["scale"],
        "casing_length_m": float(np.linalg.norm(fit["landmarks"]["ring"] - fit["landmarks"]["broken"])),
        "scale_uncertainty": "~5 %: silhouettes alone prefer x0.949 (user decision 2026-12-01: landmark scale)",
        "landmark_reprojection_px": {k: v.round(1).tolist() for k, v in fit["reprojection_px"].items()},
        "silhouette_iou": {"train_mean": float(fit["iou_train"].mean()), "hold_mean": float(fit["iou_hold"].mean()),
                           "hold_mean_before_refinement": float(fit["iou_start_hold"].mean())},
        "colmap_casing_points_to_mesh_m": {"median": float(np.median(r)), "p90": float(np.percentile(r, 90)),
                                           "n": int(len(r))},
    }
    json.dump(info, open(scene / "gt_mesh.json", "w"), indent=1)
    return scene / "gt_mesh.npz"


# ------------------------------------------------------------------------------------------------------------- view

def read_gaussians(ply: Path) -> dict:
    """3DGS point_cloud.ply (binary, all float32 properties) -> {property: array}."""
    names = []
    with open(ply, "rb") as f:
        while (line := f.readline().decode().strip()) != "end_header":
            if line.startswith("element vertex"):
                n = int(line.split()[2])
            elif line.startswith("property"):
                names.append(line.split()[2])
        data = np.frombuffer(f.read(), np.float32, n * len(names)).reshape(n, len(names))
    return {k: data[:, i] for i, k in enumerate(names)}


def view(scene: Path, models: dict, out: Path, min_opacity: float = 0.5, radius: float = 0.15, max_mm: float = 30):
    """Rerun recording (.rrd) of the ground truth and what the models put there:
      gt/mesh         the aligned target model (grey)
      gt/colmap       COLMAP casing points used to check the fit (orange)
      models/<name>   Gaussian centres with opacity > min_opacity within `radius` of the mesh, coloured by distance
                      to the nearest mesh vertex: light yellow = on the surface, dark blue = >= max_mm (cividis,
                      colour-vision safe). Centres, not the rendered surface: large or faint Gaussians are not shown
    Open with `rerun <out>`."""
    import matplotlib
    import rerun as rr
    gt = np.load(scene / "gt_mesh.npz")
    V, F = gt["vertices"].astype(np.float32), gt["faces"]
    rr.init("uxo_gt_geometry")
    rr.log("gt/mesh", rr.Mesh3D(vertex_positions=V, triangle_indices=F, vertex_colors=[160, 160, 160]), static=True)
    rr.log("gt/colmap", rr.Points3D(casing_points(scene), colors=[230, 159, 0], radii=0.0008), static=True)
    tree, cmap = cKDTree(V), matplotlib.colormaps["cividis_r"]
    for name, ply in models.items():
        g = read_gaussians(ply)
        xyz = np.c_[g["x"], g["y"], g["z"]]
        d = tree.query(xyz)[0]
        keep = (1 / (1 + np.exp(-g["opacity"])) > min_opacity) & (d < radius)
        col = (cmap(np.clip(d[keep] * 1000 / max_mm, 0, 1))[:, :3] * 255).astype(np.uint8)
        rr.log(f"models/{name}", rr.Points3D(xyz[keep], colors=col, radii=0.0008), static=True)
        print(f"{name}: {keep.sum()} opaque Gaussians within {radius} m; distance to mesh median "
              f"{np.median(d[keep]) * 1000:.1f} mm")
    rr.save(str(out))


if __name__ == "__main__":
    scene = Path("prepared/uxo/20lbs_incendiary_2023-09-21_120653_colmap")
    if sys.argv[1:2] == ["view"]:
        runs = Path.home() / "Dev/underwater-splatting/output"
        models = {name: sorted((runs / run / "point_cloud").glob("iteration_*"),
                               key=lambda p: int(p.name.split("_")[1]))[-1] / "point_cloud.ply"
                  for name, run in (("camera_only", "uxo_incendiary_colmap_camonly"),
                                    ("sonar_old_code", "uxo_incendiary_colmap_both_63k"),
                                    ("sonar_fixed_T", "uxo_incendiary_colmap_both_63k_gradfix_T"),
                                    ("sonar_fixed_T_dcam", "uxo_incendiary_colmap_both_63k_gradfix_T_dcam"))}
        Path("outputs").mkdir(exist_ok=True)
        view(scene, models, Path("outputs/uxo_gt_geometry.rrd"))
    else:
        out = write_gt(scene)
        print(out)
        print(open(scene / "gt_mesh.json").read())
