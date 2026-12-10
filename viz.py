"""Rerun visualisation of exported scenes (prepared/<dataset>/<sequence>/, see export.py).

Reads only the exported files, so it shows exactly what a 3DGS method gets. One recording per scene:
    world/points           initial point cloud (points3d.ply), grey by sonar intensity
    world/camera_path      camera centres of all frames (blue); world/sonar_path: sonar centres (orange)
    world/frustums/<k>     a static camera frustum every few frames, to see all viewpoints at once
    world/camera           the current camera pose, with its frustum and image (world/camera/image)
    world/sonar            the current sonar pose: fan outline and the current bright returns, drawn as
                           arcs over the vertical aperture because the sonar does not measure elevation
    world/target           UXO only: the target frame from transforms.yaml (axes 15 cm, RGB = xyz)
    sonar                  the current polar sonar frame (far range at the top); UXO: target as range/bearing
Timelines: "frame" (index into transforms.json) and "time" (seconds since the first frame).

The camera view (blueprint) projects the sonar returns and the target through the camera, so with correct
poses and extrinsics they land on the object in the image.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

import export

CAMERA_COLOR = (42, 120, 214)
SONAR_COLOR = (235, 104, 52)
TARGET_COLORS = {"100lbs_bomb": (42, 120, 214), "100lbs_bomb_(floor)": (235, 104, 52),
                 "15cm_mortar": (27, 175, 122), "20lbs_incendiary": (237, 161, 0), "test_cylinder": (232, 123, 164)}


def load_scene(path: Path) -> dict:
    return json.loads((Path(path) / "transforms.json").read_text())


def _rgb_intensity(v: np.ndarray, color=(255, 255, 255)) -> np.ndarray:
    """Colour scaled by intensity (uint8), dark returns stay visible at 30%."""
    a = 0.3 + 0.7 * np.clip(v / 255.0, 0, 1)
    return (a[:, None] * np.array(color)).astype(np.uint8)


def _sonar_point(r, b, e) -> np.ndarray:
    """Point at range r, bearing b, elevation e in the sonar frame (x right, y down, z forward)."""
    return np.stack(np.broadcast_arrays(r * np.cos(e) * np.sin(b), -r * np.sin(e), r * np.cos(e) * np.cos(b)), -1)


def fan_outline(sonar: dict, n: int = 24) -> list[np.ndarray]:
    """Line strips outlining the sonar's field of view (max range, both apertures)."""
    r, h, v = sonar["ranges"][-1], sonar["horizontal_fov"] / 2, sonar["vertical_fov"] / 2
    b, e = np.linspace(-h, h, n), np.linspace(-v, v, n // 3)
    strips = [_sonar_point(r, b, ev) for ev in (-v, 0.0, v)]                    # far arcs
    strips += [_sonar_point(r, bv, e) for bv in (-h, h)]                        # far edges
    strips += [np.vstack([np.zeros(3), _sonar_point(r, bv, ev)]) for bv in (-h, h) for ev in (-v, v)]
    return strips


def sonar_arcs(polar: np.ndarray, sonar: dict, max_returns: int = 60, percentile: float = 99.5,
               min_range: float = 0.3, n: int = 5) -> tuple[list[np.ndarray], np.ndarray]:
    """The brightest returns of one frame as arcs over the vertical aperture (sonar frame), and their intensity."""
    ranges, bearings = np.asarray(sonar["ranges"]), np.asarray(sonar["bearings"])
    bright = (polar >= max(np.percentile(polar, percentile), 1)) & (ranges[:, None] >= min_range)
    r_idx, b_idx = np.nonzero(bright)
    top = np.argsort(polar[r_idx, b_idx])[::-1][:max_returns]
    r_idx, b_idx = r_idx[top], b_idx[top]
    e = np.linspace(-sonar["vertical_fov"] / 2, sonar["vertical_fov"] / 2, n)
    arcs = _sonar_point(ranges[r_idx, None], bearings[b_idx, None], e[None])     # (M, n, 3)
    return list(arcs), polar[r_idx, b_idx]


def _transform(T: np.ndarray) -> rr.Transform3D:
    T = np.asarray(T)
    return rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3])


def _pinhole(t: dict, scale: float, plane: float, **kwargs) -> rr.Pinhole:
    return rr.Pinhole(focal_length=[t["fl_x"] * scale, t["fl_y"] * scale],
                      principal_point=[t["cx"] * scale, t["cy"] * scale],
                      resolution=[round(t["w"] * scale), round(t["h"] * scale)],
                      camera_xyz=rr.ViewCoordinates.RUB,  # transform_matrix uses OpenGL camera axes
                      image_plane_distance=plane, **kwargs)


def _jpeg(path: Path, width: int) -> bytes:
    img = cv2.imread(str(path))
    img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def blueprint(t: dict) -> rrb.Blueprint:
    """3D scene on the left; camera image with the projected sonar returns and target, and the sonar, on the right."""
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="world", name="3D"),
            rrb.Vertical(
                rrb.Spatial2DView(origin="world/camera/image", name="camera",
                                  contents=["$origin/**", "/world/sonar/returns", "/world/target/**"]),
                rrb.Spatial2DView(origin="sonar", name=f"sonar ({t['sonar']['model']})"),
                rrb.TextDocumentView(origin="info", name="scene"),
                row_shares=[3, 3, 1],
            ),
            column_shares=[3, 2],
        ),
        rrb.TimePanel(state="expanded"),
        collapse_panels=True,
    )


def log_scene(scene: Path, rec: rr.RecordingStream, max_frames: int = 150, n_frustums: int = 25,
              image_width: int = 960):
    """Log one exported scene to `rec`. Long scenes are subsampled to `max_frames` evenly spaced frames."""
    scene = Path(scene)
    t = load_scene(scene)
    frames, sonar = t["frames"], t["sonar"]
    ranges, bearings = np.asarray(sonar["ranges"]), np.asarray(sonar["bearings"])
    scale = image_width / t["w"]
    plane = 0.1 * ranges[-1]                                           # frustum depth, scaled to the scene
    cams = np.array([f["transform_matrix"] for f in frames])
    sonars = np.array([f["sonar_transform_matrix"] for f in frames])
    shown = np.unique(np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).astype(int))

    rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)  # both world frames have z up
    xyz, rgb = export.read_ply(scene / t["ply_file_path"])
    rec.log("world/points", rr.Points3D(xyz, colors=_rgb_intensity(rgb[:, 0].astype(float)), radii=-1.5), static=True)
    rec.log("world/camera_path", rr.LineStrips3D([cams[:, :3, 3]], colors=CAMERA_COLOR, radii=-2.0), static=True)
    rec.log("world/sonar_path", rr.LineStrips3D([sonars[:, :3, 3]], colors=SONAR_COLOR, radii=-2.0), static=True)
    for k in np.unique(np.linspace(0, len(frames) - 1, n_frustums).astype(int)):
        rec.log(f"world/frustums/{k:06d}", _transform(cams[k]),
                _pinhole(t, scale, 0.6 * plane, color=(160, 160, 160)), static=True)
    rec.log("world/camera/image", _pinhole(t, scale, plane, color=CAMERA_COLOR), static=True)
    rec.log("world/sonar/fan", rr.LineStrips3D(fan_outline(sonar), colors=SONAR_COLOR, radii=-1.5), static=True)

    target = None
    if "target_transform_matrix" in t:
        T_target = np.array(t["target_transform_matrix"])
        target = T_target[:3, 3]
        rec.log("world/target", _transform(T_target), rr.TransformAxes3D(0.15), static=True)
        rec.log("world/target/origin", rr.Points3D([[0, 0, 0]], labels=[t["target"]], colors=(255, 220, 0),
                                                   radii=0.015), static=True)

    info = {k: t[k] for k in ("dataset", "sequence", "target", "scenario", "pitch") if k in t}
    info |= {"frames": f"{len(frames)} exported, {len(shown)} shown", "image": f"{t['w']}x{t['h']} pinhole",
             "camera hfov": f"{np.degrees(2 * np.arctan(t['w'] / 2 / t['fl_x'])):.1f} deg", "sonar": sonar["model"],
             "sonar range": f"{ranges[0]:.2f} to {ranges[-1]:.2f} m, {len(bearings)} beams over "
                            f"{np.degrees(bearings[-1] - bearings[0]):.0f} deg"}
    rec.log("info", rr.TextDocument("\n".join(f"- **{k}**: {v}" for k, v in info.items()), media_type="text/markdown"),
            static=True)

    t0 = frames[0]["time"]
    for k in shown:
        fr = frames[k]
        rec.set_time("frame", sequence=int(k))
        rec.set_time("time", duration=fr["time"] - t0)
        rec.log("world/camera", _transform(cams[k]))
        rec.log("world/camera/image", rr.EncodedImage(contents=_jpeg(scene / fr["file_path"], image_width),
                                                      media_type="image/jpeg"))
        polar = np.load(scene / fr["sonar_file_path"])
        rec.log("world/sonar", _transform(sonars[k]))
        arcs, val = sonar_arcs(polar, sonar)
        rec.log("world/sonar/returns", rr.LineStrips3D(arcs, colors=_rgb_intensity(val, SONAR_COLOR), radii=-1.0))
        rec.log("sonar/image", rr.Image(polar[::-1]))                  # row 0 = far range, at the top
        if target is not None:  # target origin as range and bearing, in pixel coordinates of sonar/image
            p = np.linalg.inv(sonars[k]) @ np.append(target, 1)
            r, b = np.linalg.norm(p[:3]), np.arctan2(p[0], p[2])
            col = np.interp(b, bearings, np.arange(len(bearings)))
            row = len(ranges) - 1 - np.interp(r, ranges, np.arange(len(ranges)))
            inside = ranges[0] <= r <= ranges[-1] and bearings[0] <= b <= bearings[-1]
            rec.log("sonar/target", rr.Points2D([[col, row]] if inside else np.zeros((0, 2)), colors=(255, 220, 0),
                                                radii=3, labels=[t["target"]] if inside else None))


def log_uxo_overview(scenes: list[Path], rec: rr.RecordingStream, points_per_scene: int = 3000, seed: int = 0):
    """All UXO scenes in the shared gantry world: camera paths coloured by target, target frames, sonar points."""
    rng = np.random.default_rng(seed)
    rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    targets = {}
    for scene in scenes:
        t = load_scene(scene)
        color = TARGET_COLORS.get(t["target"], (200, 200, 200))
        cams = np.array([f["transform_matrix"] for f in t["frames"]])
        rec.log(f"world/{t['target']}/{t['sequence']}/camera_path",
                rr.LineStrips3D([cams[:, :3, 3]], colors=color, radii=-2.0, labels=[t["sequence"]], show_labels=False),
                static=True)
        xyz, rgb = export.read_ply(Path(scene) / t["ply_file_path"])
        keep = rng.choice(len(xyz), min(points_per_scene, len(xyz)), replace=False)
        rec.log(f"world/{t['target']}/{t['sequence']}/points",
                rr.Points3D(xyz[keep], colors=_rgb_intensity(rgb[keep, 0].astype(float), color), radii=-1.5),
                static=True)
        targets[t["target"]] = np.array(t["target_transform_matrix"])
    for name, T in targets.items():
        rec.log(f"world/{name}/target", _transform(T), rr.TransformAxes3D(0.15), static=True)
        rec.log(f"world/{name}/target/origin", rr.Points3D([[0, 0, 0]], labels=[name], colors=TARGET_COLORS.get(name),
                                                           radii=0.02), static=True)


# ---------------------------------------------------------------------------
# Pose comparison (e.g. forward kinematics or gantry vs COLMAP)

# colour-blind safe (Okabe-Ito, distinct in lightness too): white reference, sky blue, orange, reddish purple, blue
POSE_COLORS = [(255, 255, 255), (86, 180, 233), (230, 159, 0), (204, 121, 167), (0, 114, 178)]


def read_colmap_points(model_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """points3D.txt of a COLMAP text model -> ids (M,), xyz (M, 3) in the model frame, rgb (M, 3) uint8."""
    rows = [l.split() for l in (Path(model_dir) / "points3D.txt").read_text().splitlines() if not l.startswith("#")]
    return (np.array([int(r[0]) for r in rows]), np.array([[float(x) for x in r[1:4]] for r in rows]),
            np.array([[int(x) for x in r[4:7]] for r in rows], np.uint8))


def read_colmap_observations(model_dir: Path) -> dict[str, np.ndarray]:
    """images.txt -> {image name stem: ids of the 3D points observed in that image}."""
    lines = [l for l in (Path(model_dir) / "images.txt").read_text().splitlines() if not l.startswith("#")]
    out = {}
    for head, pts in zip(lines[::2], lines[1::2]):
        ids = np.array(pts.split()[2::3], dtype=np.int64)
        out[Path(head.split()[9]).stem] = ids[ids >= 0]
    return out


def _project(T_wc: np.ndarray, K: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Pixel coordinates (M, 2) of world points through an OpenCV camera (camera-to-world T_wc); NaN behind it."""
    p = (xyz - T_wc[:3, 3]) @ T_wc[:3, :3]
    uv = (p @ K.T)[:, :2] / p[:, 2:3]
    uv[p[:, 2] <= 0] = np.nan
    return uv


def pose_errors(T: np.ndarray, T_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position [cm] and rotation [deg] difference per frame between pose sets (N, 4, 4); NaN where either is NaN."""
    dp = 100 * np.linalg.norm(T[:, :3, 3] - T_ref[:, :3, 3], axis=1)
    c = (np.einsum("nij,nij->n", T[:, :3, :3], T_ref[:, :3, :3]) - 1) / 2          # trace(R^T R_ref) = cos formula
    return dp, np.degrees(np.arccos(np.clip(c, -1, 1)))


def log_pose_comparison(rec: rr.RecordingStream, images: list[Path], times: np.ndarray, K: np.ndarray,
                        poses: dict[str, np.ndarray], reference: str, points: np.ndarray, point_rgb: np.ndarray,
                        observed: list[np.ndarray | None], info: dict, image_width: int = 960, max_obs: int = 400,
                        frustum: float = 0.05, seed: int = 0):
    """Compare camera pose sources frame by frame against a reference (e.g. COLMAP).

    poses: {name: (N, 4, 4) camera-to-world, OpenCV camera axes, NaN where a source has no pose}, all in one world
    frame. points: reference 3D points (world frame) with colours; observed[i]: indices into `points` seen in image
    i (COLMAP track), None if the reference has no pose there.
      world/points, world/path/<name>    3D points and each source's trajectory
      world/cam/<name>                   current pose of each source as a frustum (reference with the image)
      image                              the current image with the observed points projected through every source's
                                         pose (reference: on the features; others: shifted by their pose error)
                                         and arrows from the reference projection to each other source's
      errors/position_cm/<name>, errors/rotation_deg/<name>   difference to the reference per frame
    """
    rng = np.random.default_rng(seed)
    names = list(poses)
    colors = {n: POSE_COLORS[k % len(POSE_COLORS)] for k, n in enumerate(names)}
    w, h = round(2 * K[0, 2]), round(2 * K[1, 2])
    scale = image_width / w
    Ks = np.diag([scale, scale, 1.0]) @ K
    pin = lambda c, plane: rr.Pinhole(image_from_camera=Ks, resolution=[image_width, round(h * scale)],
                                     camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=plane, color=c)

    rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rec.log("world/points", rr.Points3D(points, colors=point_rgb, radii=-1.0), static=True)
    for n in names:
        P = poses[n][:, :3, 3]
        ok = ~np.isnan(P[:, 0])
        breaks = np.flatnonzero(np.diff(ok.astype(int)) != 0) + 1                   # split the path at gaps
        strips = [s[~np.isnan(s[:, 0])] for s in np.split(P, breaks) if (~np.isnan(s[:, 0])).sum() > 1]
        rec.log(f"world/path/{n}", rr.LineStrips3D(strips, colors=colors[n], radii=-1.5), static=True)
        if n != reference:
            for q in ("position_cm", "rotation_deg"):
                rec.log(f"errors/{q}/{n}", rr.SeriesLines(colors=[colors[n]], names=[n]), static=True)
    err = {n: pose_errors(poses[n], poses[reference]) for n in names if n != reference}
    summary = {n: f"median {np.nanmedian(e[0]):.2f} cm, {np.nanmedian(e[1]):.2f} deg "
                  f"(p90 {np.nanpercentile(e[0], 90):.2f} cm, {np.nanpercentile(e[1], 90):.2f} deg)"
               for n, e in err.items()}
    lines = [f"- **{k}**: {v}" for k, v in info.items()]
    lines += [f"- **{n} vs {reference}**: {v}" for n, v in summary.items()]
    rec.log("info", rr.TextDocument("\n".join(lines), media_type="text/markdown"), static=True)

    for i, path in enumerate(images):
        rec.set_time("frame", sequence=i)
        rec.set_time("time", duration=float(times[i] - times[0]))
        for n in names:
            T = poses[n][i]
            if np.isnan(T[0, 0]):                                                  # no pose: hide the frustum
                rec.log(f"world/cam/{n}", rr.Clear(recursive=True))
                continue
            rec.log(f"world/cam/{n}", _transform(T), pin(colors[n], frustum))
        for n, (dp, dr) in err.items():
            if not np.isnan(dp[i]):
                rec.log(f"errors/position_cm/{n}", rr.Scalars(dp[i]))
                rec.log(f"errors/rotation_deg/{n}", rr.Scalars(dr[i]))
        rec.log("image", rr.EncodedImage(contents=_jpeg(path, image_width), media_type="image/jpeg"))
        obs = observed[i]
        if obs is None or not len(obs):
            for n in names:
                rec.log(f"image/proj/{n}", rr.Clear(recursive=True))
            continue
        obs = obs if len(obs) <= max_obs else rng.choice(obs, max_obs, replace=False)
        uv_ref = _project(poses[reference][i], Ks, points[obs])
        for n in names:
            if np.isnan(poses[n][i, 0, 0]):
                rec.log(f"image/proj/{n}", rr.Clear(recursive=True))
                continue
            uv = uv_ref if n == reference else _project(poses[n][i], Ks, points[obs])
            rec.log(f"image/proj/{n}", rr.Points2D(uv, colors=colors[n], radii=2.0))
            if n != reference:
                rec.log(f"image/proj/{n}/shift", rr.Arrows2D(origins=uv_ref, vectors=uv - uv_ref, colors=colors[n],
                                                             radii=0.6))


def pose_comparison_blueprint(names: list[str], reference: str) -> rrb.Blueprint:
    others = [n for n in names if n != reference]
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(rrb.Spatial3DView(origin="world", name="3D (arm base frame)"),
                         rrb.TextDocumentView(origin="info", name="summary"), row_shares=[4, 1]),
            rrb.Vertical(
                rrb.Spatial2DView(origin="image", name=f"image: 3D points through each pose ({reference} = features)"),
                rrb.TimeSeriesView(origin="errors/position_cm", name=f"position vs {reference} [cm]"),
                rrb.TimeSeriesView(origin="errors/rotation_deg", name=f"rotation vs {reference} [deg]"),
                row_shares=[3, 1, 1]),
            column_shares=[1, 1]),
        rrb.TimePanel(state="expanded"), collapse_panels=True)


def log_mast3r_pose_comparison(rec: rr.RecordingStream, seq: Path, scene: Path, reference_scene: Path,
                               reference_seq: Path | None = None, registration: Path | None = None,
                               registered_prefix: str = "new_", **kwargs) -> list[str]:
    """Sonar-MASt3R: FK vs COLMAP camera poses of one run, in the arm base frame.

    seq: bag export; scene: its FK export (export_sonar_mast3r, step 1: image i = camera frame i).
    reference_scene: the COLMAP export of the reference run (dataset1_colmap); its model + alignment give the COLMAP
    poses and points. For the reference run itself pass reference_seq=None. For another run pass the reference's bag
    export as reference_seq and the run's registration into the reference model (export.register_colmap output,
    image names <registered_prefix><frame>) as `registration`; then the transferred poses are shown as well.
    Sources: fk_at_stamp (as recorded), fk_at_true_time (stamp - camera latency), colmap (reference) and,
    for other runs, transfer (export.mast3r_transfer_poses)."""
    seq, scene = Path(seq), Path(scene)
    ref = json.loads((Path(reference_scene) / "transforms.json").read_text())["poses"]
    lat = {"camera_latency": ref["camera_latency_s"], "sonar_latency": ref["sonar_latency_s"]}
    sim = (ref["alignment_scale"], np.array(ref["alignment_R"]), np.array(ref["alignment_t"]))
    t = load_scene(scene)
    tm = export._mast3r_timing(seq, **lat)
    n = len(tm["tc"])
    assert len(t["frames"]) == n and all(f["source_index"] == i for i, f in enumerate(t["frames"])), \
        "scene must be the step-1 FK export of seq"

    model, prefix = (Path(ref["colmap_model"]), "") if registration is None else (Path(registration), registered_prefix)
    col = {k.removeprefix(prefix): v for k, v in export.read_colmap_images(model).items()
           if (k.startswith(prefix) if prefix else k.isdigit())}
    C = np.full((n, 4, 4), np.nan)
    idx = np.array(sorted(int(k) for k in col))
    C[idx] = export._apply_similarity(*sim, np.array([col[f"{i:06d}"] for i in idx]))
    poses = {"colmap": C, "fk_at_stamp": tm["T_fk_cam"], "fk_at_true_time": export._fk_at_true_time(tm)}
    if reference_seq is not None:
        poses["transfer"] = export.mast3r_transfer_poses(seq, reference_scene, reference_seq)[1]

    ids, xyz, rgb = read_colmap_points(model)
    s_, R_, t_ = sim
    xyz = s_ * xyz @ R_.T + t_
    row = {pid: k for k, pid in enumerate(ids)}
    obs_by_name = {k.removeprefix(prefix): v for k, v in read_colmap_observations(model).items()
                   if (k.startswith(prefix) if prefix else k.isdigit())}
    observed = [np.array([row[p] for p in obs_by_name[f"{i:06d}"]]) if f"{i:06d}" in obs_by_name else None
                for i in range(n)]
    K = np.array([[t["fl_x"], 0, t["cx"]], [0, t["fl_y"], t["cy"]], [0, 0, 1]])
    info = {"run": seq.name, "COLMAP": f"{len(idx)} of {n} frames registered ({model})",
            "latency": f"camera {lat['camera_latency'] * 1e3:.0f} ms (FK at true time = FK at stamp - latency)",
            "alignment": f"COLMAP -> arm base frame by similarity fit to FK positions (ds1), scale {s_:.4f}",
            "note": "COLMAP is the reference, not ground truth; constant offsets of the whole run are absorbed by the alignment"}
    log_pose_comparison(rec, [scene / f["file_path"] for f in t["frames"]], tm["tc_stamp"], K, poses, "colmap",
                        xyz, rgb, observed, info, **kwargs)
    return list(poses)


def log_uxo_pose_comparison(rec: rr.RecordingStream, colmap_scene: Path, **kwargs) -> list[str]:
    """UXO: gantry vs COLMAP camera poses of one recording (gantry world, metres). colmap_scene is an export_uxo_colmap
    scene; the gantry poses come from the scene it was made from (same images, frame order and names)."""
    colmap_scene = Path(colmap_scene)
    t = load_scene(colmap_scene)
    ref = t["poses"]
    gantry_scene = colmap_scene.with_name(colmap_scene.name.removesuffix("_colmap"))
    g = {Path(f["file_path"]).stem: f for f in load_scene(gantry_scene)["frames"]}
    frames = t["frames"]
    stems = [Path(f["file_path"]).stem for f in frames]
    poses = {"colmap": np.array([f["transform_matrix"] for f in frames]) @ export.OPENCV_TO_OPENGL,
             "gantry": np.array([g[s]["transform_matrix"] for s in stems]) @ export.OPENCV_TO_OPENGL}
    sim = (ref["alignment_scale"], np.array(ref["alignment_R"]), np.array(ref["alignment_t"]))
    ids, xyz, rgb = read_colmap_points(ref["colmap_model"])
    xyz = sim[0] * xyz @ sim[1].T + sim[2]
    row = {pid: k for k, pid in enumerate(ids)}
    obs = read_colmap_observations(ref["colmap_model"])
    observed = [np.array([row[p] for p in obs[s]]) if s in obs else None for s in stems]
    K = np.array([[t["fl_x"], 0, t["cx"]], [0, t["fl_y"], t["cy"]], [0, 0, 1]])
    info = {"recording": t["sequence"], "COLMAP": f"{len(frames)} frames ({ref['colmap_model']})",
            "alignment": f"COLMAP -> gantry world by similarity fit to the gantry camera positions, residual median "
                         f"{100 * ref['alignment_residual_m']['median']:.1f} cm",
            "note": "COLMAP is the reference, not ground truth; constant offsets of the whole run are absorbed by the alignment"}
    log_pose_comparison(rec, [colmap_scene / f["file_path"] for f in frames], np.array([f["time"] for f in frames]),
                        K, poses, "colmap", xyz, rgb, observed, info, **kwargs)
    return list(poses)


# ---------------------------------------------------------------------------
# Trained Gaussians (3DGS point_cloud.ply)

SH_C0 = 0.28209479177387814                      # degree-0 spherical harmonic: colour = 0.5 + SH_C0 * f_dc


def read_gaussians(ply: Path) -> dict[str, np.ndarray]:
    """A trained 3DGS point_cloud.ply (binary little-endian, float32 properties) -> xyz (N, 3), rgb (N, 3) uint8 from
    the degree-0 colour, opacity (N,) after the sigmoid, scale (N,) largest axis [m] after the exp."""
    data = Path(ply).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    head = data[:end].decode().splitlines()
    assert "format binary_little_endian 1.0" in head
    n = int(next(l for l in head if l.startswith("element vertex")).split()[-1])
    props = [l.split()[-1] for l in head if l.startswith("property")]
    assert all(l.split()[1] == "float" for l in head if l.startswith("property"))
    v = np.frombuffer(data, np.float32, n * len(props), end).reshape(n, len(props))
    col = {p: v[:, k] for k, p in enumerate(props)}
    rgb = np.clip(0.5 + SH_C0 * np.stack([col[f"f_dc_{i}"] for i in range(3)], 1), 0, 1)
    return {"xyz": np.stack([col["x"], col["y"], col["z"]], 1).astype(np.float64),
            "rgb": (255 * rgb).astype(np.uint8), "opacity": 1 / (1 + np.exp(-col["opacity"])),
            "scale": np.exp(np.stack([col[f"scale_{i}"] for i in range(3)], 1)).max(1)}


def _cividis(x: np.ndarray) -> np.ndarray:
    """Colour-blind safe sequential colour map (cividis: dark blue -> yellow), x in [0, 1] -> uint8 RGB."""
    from matplotlib import colormaps
    return (255 * colormaps["cividis"](np.clip(x, 0, 1))[:, :3]).astype(np.uint8)


def log_gaussian_comparison(rec: rr.RecordingStream, runs: dict[str, Path], scene: Path, shift=(0.0, 0.0, 0.0),
                            min_opacity: float = 0.1, max_dist: float = 0.10, n_frustums: int = 25):
    """Where two trained 3DGS models put their Gaussians, e.g. camera-only vs camera + sonar on the same scene.

    runs: {name: point_cloud.ply} of exactly two models; Gaussians below min_opacity are left out. shift: added to
    the Gaussian positions to bring the training frame into the scene's world (the old UXO scenes are centred on the
    target, scene.json "world_shift"). scene: an exported scene (export.py) for the camera path, target and sonar.
      world/gaussians/<name>      each model's Gaussian centres in their learned colour (degree-0 SH)
      world/distance/<name>       the same centres coloured by the distance to the nearest Gaussian of the OTHER
                                  model (cividis: dark = the other model has a Gaussian there, yellow >= max_dist =
                                  only this model puts something there)
      world/camera_path, world/sonar_path, world/frustums, world/target   context from the scene
    """
    from scipy.spatial import cKDTree

    (a, pa), (b, pb) = runs.items()
    g = {n: read_gaussians(p) for n, p in ((a, pa), (b, pb))}
    for n in g:
        keep = g[n]["opacity"] >= min_opacity
        g[n] = {k: v[keep] for k, v in g[n].items()}
        g[n]["xyz"] = g[n]["xyz"] + np.asarray(shift)
    d = {a: cKDTree(g[b]["xyz"]).query(g[a]["xyz"])[0], b: cKDTree(g[a]["xyz"]).query(g[b]["xyz"])[0]}

    t = load_scene(scene)
    rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    for n in g:
        rec.log(f"world/gaussians/{n}", rr.Points3D(g[n]["xyz"], colors=g[n]["rgb"], radii=-1.5), static=True)
        rec.log(f"world/distance/{n}", rr.Points3D(g[n]["xyz"], colors=_cividis(d[n] / max_dist), radii=-1.5),
                static=True)
    cams = np.array([f["transform_matrix"] for f in t["frames"]])
    sonars = np.array([f["sonar_transform_matrix"] for f in t["frames"]])
    rec.log("world/camera_path", rr.LineStrips3D([cams[:, :3, 3]], colors=CAMERA_COLOR, radii=-2.0), static=True)
    rec.log("world/sonar_path", rr.LineStrips3D([sonars[:, :3, 3]], colors=SONAR_COLOR, radii=-2.0), static=True)
    for k in np.unique(np.linspace(0, len(cams) - 1, n_frustums).astype(int)):
        rec.log(f"world/frustums/{k:06d}", _transform(cams[k]), _pinhole(t, 0.1, 0.1, color=(160, 160, 160)),
                static=True)
        rec.log(f"world/sonar_fans/{k:06d}", _transform(sonars[k]),
                rr.LineStrips3D(fan_outline(t["sonar"]), colors=SONAR_COLOR, radii=-1.0), static=True)
    if "target_transform_matrix" in t:
        rec.log("world/target", _transform(np.array(t["target_transform_matrix"])), rr.TransformAxes3D(0.15),
                static=True)

    lines = [f"- **colour scale (world/distance)**: dark blue = other model has a Gaussian within ~0 cm, "
             f"yellow = nearest Gaussian of the other model >= {100 * max_dist:.0f} cm away"]
    for n in g:
        other = b if n == a else a
        lines.append(f"- **{n}**: {len(g[n]['xyz'])} Gaussians with opacity >= {min_opacity}; distance to nearest "
                     f"{other} Gaussian median {100 * np.median(d[n]):.1f} cm, "
                     f"{100 * (d[n] > 0.05).mean():.0f}% > 5 cm, {100 * (d[n] > max_dist).mean():.0f}% > "
                     f"{100 * max_dist:.0f} cm")
    rec.log("info", rr.TextDocument("\n".join(lines), media_type="text/markdown"), static=True)
    return g, d
