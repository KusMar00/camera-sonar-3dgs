"""Chepstow quarry dataset (Falcon ROV around a sunken aircraft fuselage): frame selection and structure from motion.

Raw data: /data/datasets/Chepstow_Run13_20261112T153547 (its README.md and calibration.yaml are the source for every
sensor fact used here). Voyis Discovery Stereo, rectified 2816 x 2816 JPEGs at 5 Hz, timestamp in the file name;
SPRINT-Nav INS solution in fls/J316N002/*.csv (UTM 30N, 20 Hz); Oculus M1200d pings in fls/J316N002/sonar.h5.

Why SfM and not the INS poses: the INS solution (DVL-aided, no raw logs) is not pixel-accurate for 3DGS, the camera
pitch relative to the INS (2.3 deg) is only estimated, and camera and INS clocks were never cross-calibrated. So the
camera poses come from COLMAP with the rectified intrinsics held FIXED (as UXO, export.run_colmap); the INS is used
only (here) to choose which image pairs to match, and (later) to align the model to the vehicle frame for the sonar.

Frame selection (user decision 2026-12-07): the whole camera run (both loops around the fuselage), every STEP-th
left image (5 Hz / 5 = 1 Hz, ~815 frames; at ~0.1 m/s that is ~10 cm between frames), resized by SCALE (2816 ->
1408 px) for SfM; training can downsample further (-r 2 -> 704 px).

Matching pairs, instead of exhaustive (815^2 / 2 = 330k pairs): every frame with its next
SEQ_OVERLAP frames, plus every pair whose INS positions are within PAIR_DIST and INS headings within PAIR_HEADING
(revisits, mainly the second loop over the first). The INS only selects candidate pairs; geometric verification and
the poses are COLMAP's.

  python3 chepstow.py frames      write prepared/chepstow/run13_1hz/{images,frames.json,pairs.txt}
  python3 chepstow.py colmap      SfM into prepared/chepstow/run13_1hz_sfm/sparse/<k> (text)
  python3 chepstow.py check       COLMAP camera path vs INS camera path (similarity fit, clock offset, rotation)
  python chepstow.py tilt         sonar tilt from the data: COLMAP points seen through the sonar vs the pings
  python chepstow.py sonar [deg]  export the scene (common format, export.py) with the sonar tilted down by deg
(colmap: gaussian_splatting env, py3.8; check / tilt / sonar: the repo .venv, which has h5py and pandas.)

Sonar poses (steps agreed 2026-12-07). World = local ENU (x east, y north, z up, metres from the first frame's INS
CRP): the COLMAP model is similarity-aligned to the INS camera positions (check: 10 cm RMS over 107 m, clock offset
0.0 s). Sonar pose = aligned COLMAP camera pose x camera -> sonar, the latter from the calibration.yaml lever arms
(measured) and rotations (camera 2.3 deg down, sonar TILT deg down: both ESTIMATED by the dataset authors). Each
camera frame gets the nearest ping: the sonar runs at ~32 Hz, so it is at most 16 ms away (~3 mm of motion at
0.2 m/s), and the camera pose is used as is. Ranges are as recorded (sound speed set for sea water, 1501 m/s; the
quarry is fresh water, so they are likely a few % long: not corrected here). Each ping is resampled onto one range
grid, because the range resolution varies by 0.3 % between pings (0.020035-0.020093 m, the sound speed setting).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

RAW = Path("/data/datasets/Chepstow_Run13_20261112T153547")
LEFT = RAW / "camera/180114022output/processed/left"
NAV = RAW / "fls/J316N002"
OUT = Path(__file__).parent / "prepared/chepstow/run13_1hz"
SFM = OUT.parent / "run13_1hz_sfm"

K_FULL = np.array([[1894.9479554003353, 0, 1411.31787109375],      # processed/resized_sensor.yaml, 2816 x 2816
                   [0, 1894.9479554003353, 1403.8331146240234], [0, 0, 1]])
STEP, SCALE = 5, 0.5
SEQ_OVERLAP = 10                 # frames (s at 1 Hz)
PAIR_DIST, PAIR_HEADING = 2.0, 45.0   # m, deg
MAX_FEATURES = 4096
CAM_ARM_FRD = np.array([0.519, -0.076, -0.354])   # left camera from the INS CRP, measured (calibration.yaml)
CAM_PITCH_DOWN = 2.3                             # deg, estimated by the dataset authors (calibration.yaml)
NED_TO_ENU = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)
SONAR_ARM_FRD = np.array([0.580, 0.000, -0.468])  # Oculus from the INS CRP, measured (calibration.yaml)
SONAR_TILT_DOWN = 10.0                           # deg, estimated by the dataset authors, +-4 (calibration.yaml)
SONAR_VFOV, SONAR_HFOV = 20.0, 130.0             # deg, nominal (calibration.yaml)
H5 = NAV / "sonar.h5"
SCENE = OUT.parent / "run13_1hz_colmap"
OPT_IN_BODY = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)   # optical axes (x right, y down, z fwd) in FRD
COLMAP = str(Path.home() / "miniconda3/envs/nerfstudio/bin/colmap")   # 3.11.1 CUDA build; /usr/bin/colmap has no CUDA


def stamp(name: str) -> float:
    """Unix time from a Voyis file name ...DYYYY-MM-DDTHH-MM-SS-ffffff.jpg (UTC)."""
    y, mo, d, h, mi, s, us = map(int, re.search(r"D(\d+)-(\d+)-(\d+)T(\d+)-(\d+)-(\d+)-(\d+)", name).groups())
    return datetime(y, mo, d, h, mi, s, us, tzinfo=timezone.utc).timestamp()


def load_nav():
    """INS at the position rate: time, easting, northing, depth (m), heading (deg, unwrapped)."""
    rd = lambda f: np.genfromtxt(NAV / f, delimiter=",", names=True, dtype=None, encoding=None)
    pos, hdg, dep, att = rd("position.csv"), rd("heading.csv"), rd("depth_altitude.csv"), rd("attitude.csv")
    t = pos["time_unix"]
    h = np.degrees(np.interp(t, hdg["time_unix"], np.unwrap(np.radians(hdg["heading_deg"]))))
    return {"t": t, "e": pos["easting_m"], "n": pos["northing_m"],
            "depth": np.interp(t, dep["time_unix"], dep["depth_m"]), "heading": h,
            "pitch": np.interp(t, att["time_unix"], att["pitch_deg"]),
            "roll": np.interp(t, att["time_unix"], att["roll_deg"])}


def scaled_K(scale: float = SCALE) -> np.ndarray:
    """Intrinsics after resizing by `scale` (pixel-centre convention: u' = (u + 0.5) s - 0.5)."""
    K = K_FULL.copy()
    K[:2, :2] *= scale
    K[:2, 2] = (K[:2, 2] + 0.5) * scale - 0.5
    return K


def write_frames():
    files = sorted(f for f in LEFT.iterdir() if f.suffix == ".jpg")[::STEP]
    nav = load_nav()
    t = np.array([stamp(f.name) for f in files])
    assert t[0] >= nav["t"][0] and t[-1] <= nav["t"][-1], "camera frames outside the INS span"
    ins = {k: np.interp(t, nav["t"], nav[k]) for k in ("e", "n", "depth", "heading")}
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "images").mkdir(parents=True)
    size = round(2816 * SCALE)
    for k, f in enumerate(files):
        Image.open(f).resize((size, size), Image.LANCZOS).save(OUT / "images" / f"{k:06d}.jpg", quality=95)
    K = scaled_K()
    frames = [{"file_path": f"images/{k:06d}.jpg", "source": f.name, "time": float(t[k]),
               "ins_e": float(ins["e"][k]), "ins_n": float(ins["n"][k]), "ins_depth": float(ins["depth"][k]),
               "ins_heading_deg": float(ins["heading"][k] % 360)} for k, f in enumerate(files)]
    meta = {"dataset": "chepstow", "sequence": "Run13 1 Hz", "camera_model": "PINHOLE", "fl_x": K[0, 0],
            "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "w": size, "h": size, "frames": frames}
    (OUT / "frames.json").write_text(json.dumps(meta, indent=1))
    pairs = match_pairs(np.c_[ins["e"], ins["n"], -ins["depth"]], ins["heading"])
    (OUT / "pairs.txt").write_text("".join(f"{a:06d}.jpg {b:06d}.jpg\n" for a, b in pairs))
    print(f"{len(files)} frames, {(t[-1] - t[0]):.0f} s, {len(pairs)} pairs "
          f"({sum(b - a <= SEQ_OVERLAP for a, b in pairs)} sequential) -> {OUT}")


def match_pairs(xyz: np.ndarray, heading_deg: np.ndarray) -> list[tuple[int, int]]:
    n = len(xyz)
    i, j = np.triu_indices(n, 1)
    dh = np.abs((heading_deg[i] - heading_deg[j] + 180) % 360 - 180)
    near = (np.linalg.norm(xyz[i] - xyz[j], axis=1) < PAIR_DIST) & (dh < PAIR_HEADING)
    keep = (j - i <= SEQ_OVERLAP) | near
    return list(zip(i[keep].tolist(), j[keep].tolist()))


def run_colmap(colmap: str = COLMAP, gpu: bool = True):
    """SfM with the pinhole camera held fixed (as export.run_colmap), matching only pairs.txt."""
    meta = json.loads((OUT / "frames.json").read_text())
    shutil.rmtree(SFM, ignore_errors=True)
    (SFM / "sparse").mkdir(parents=True)
    db, images = str(SFM / "database.db"), str(OUT.resolve() / "images")

    def run(*a):
        print("colmap", a[0], flush=True)
        with open(SFM / "colmap.log", "a") as log:
            subprocess.run([colmap, *a], check=True, stdout=log, stderr=subprocess.STDOUT)
    run("feature_extractor", "--database_path", db, "--image_path", images,
        "--ImageReader.camera_model", "PINHOLE", "--ImageReader.single_camera", "1",
        "--ImageReader.camera_params", ",".join(f"{meta[k]:.6f}" for k in ("fl_x", "fl_y", "cx", "cy")),
        "--SiftExtraction.use_gpu", str(int(gpu)), "--SiftExtraction.max_num_features", str(MAX_FEATURES))
    run("matches_importer", "--database_path", db, "--match_list_path", str(OUT / "pairs.txt"),
        "--match_type", "pairs", "--SiftMatching.use_gpu", str(int(gpu)))
    run("mapper", "--database_path", db, "--image_path", images, "--output_path", str(SFM / "sparse"),
        "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_principal_point", "0",
        "--Mapper.ba_refine_extra_params", "0")
    for m in sorted((SFM / "sparse").iterdir()):
        run("model_converter", "--input_path", str(m), "--output_path", str(m), "--output_type", "TXT")
        n = sum(1 for line in open(m / "images.txt") if line.strip() and not line.startswith("#")) // 2
        print(f"model {m.name}: {n} of {len(meta['frames'])} images registered")


def rot_ned_frd(heading, pitch, roll):
    """Body (FRD) -> NED rotations from heading/pitch/roll in degrees: ZYX, pitch bow-up +, roll starboard-down +
    (calibration.yaml, `ins`; same as the dataset's view_in_rerun.py)."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler("ZYX", np.c_[heading, pitch, roll], degrees=True).as_matrix()


def ins_camera(t: np.ndarray, nav: dict):
    """INS camera pose at times t in a local ENU frame (x east, y north, z up, metres from the first frame's vehicle
    position): position = vehicle CRP + R_body * lever arm; rotation = camera (x right, y down, z forward) -> ENU,
    with the estimated 2.3 deg extra camera pitch."""
    v = {k: np.interp(t, nav["t"], nav[k]) for k in ("e", "n", "depth", "heading", "pitch", "roll")}
    R_nb = rot_ned_frd(v["heading"] % 360, v["pitch"], v["roll"])
    crp = np.c_[v["e"], v["n"], -v["depth"]]
    pos = crp + (NED_TO_ENU @ R_nb @ CAM_ARM_FRD[:, None])[..., 0] - crp[0]
    return pos, NED_TO_ENU @ R_nb @ T_body_sensor(CAM_ARM_FRD, CAM_PITCH_DOWN)[:3, :3]


def T_body_sensor(arm_frd: np.ndarray, pitch_down_deg: float) -> np.ndarray:
    """Sensor -> body (FRD) 4x4 for a forward-looking sensor with optical axes (x right, y down, z forward), pitched
    down by pitch_down_deg about the body's starboard axis (as the dataset's rot_pitch_down)."""
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("y", -pitch_down_deg, degrees=True).as_matrix() @ OPT_IN_BODY
    T[:3, 3] = arm_frd
    return T


def T_cam_sonar(tilt_down_deg: float = SONAR_TILT_DOWN) -> np.ndarray:
    """Sonar -> left camera, both in optical axes (common sonar frame of export.py: x right, y down, z forward)."""
    return np.linalg.inv(T_body_sensor(CAM_ARM_FRD, CAM_PITCH_DOWN)) @ T_body_sensor(SONAR_ARM_FRD, tilt_down_deg)


def aligned_cameras(dt: float = 0.0):
    """COLMAP cameras in the local ENU frame (metres): names, times, camera-to-world (N, 4, 4, OpenCV axes), and the
    similarity (s, R, t) with its position residuals to the INS camera path (frame time + dt)."""
    from export import read_colmap_images, umeyama, _apply_similarity
    meta = json.loads((OUT / "frames.json").read_text())
    poses = read_colmap_images(SFM / "sparse/0")
    names = sorted(poses)
    t = np.array([meta["frames"][int(n)]["time"] for n in names])
    c2w = np.array([poses[n] for n in names])
    pos, R_ins = ins_camera(t + dt, load_nav())
    s, R, tr = umeyama(c2w[:, :3, 3], pos)
    T_wc = _apply_similarity(s, R, tr, c2w)
    res = np.linalg.norm(T_wc[:, :3, 3] - pos, axis=1)
    return names, t, T_wc, (s, R, tr), res, pos, R_ins


def check_ins():
    """COLMAP camera path vs INS camera path: similarity fit, residuals, clock offset sweep, rotation offset."""
    from scipy.spatial.transform import Rotation
    sweep = {dt: np.sqrt((aligned_cameras(dt)[4] ** 2).mean()) for dt in np.round(np.arange(-2, 2.01, 0.1), 2)}
    best = min(sweep, key=sweep.get)
    names, t, T_wc, (s, R, tr), res, pos, R_ins = aligned_cameras(0.0)
    print(f"{len(names)} registered frames; INS camera track length {np.linalg.norm(np.diff(pos, axis=0), axis=1).sum():.1f} m")
    print(f"similarity fit at clock offset 0: scale {s:.4f} m per COLMAP unit, residual RMS {np.sqrt((res**2).mean()):.3f} m,"
          f" median {np.median(res):.3f}, p90 {np.percentile(res, 90):.3f}, max {res.max():.3f} m")
    print("clock offset sweep (camera time + dt): " + ", ".join(f"{dt:+.1f}s {v:.3f}" for dt, v in sweep.items()
                                                             if abs(dt * 10) % 5 == 0))
    print(f"best dt {best:+.1f} s: RMS {sweep[best]:.3f} m")
    # rotation: COLMAP camera axes mapped into ENU by the fit vs INS camera axes; mean offset = mount misalignment
    R_col = T_wc[:, :3, :3]
    d = Rotation.from_matrix(np.einsum("nji,njk->nik", R_ins, R_col))   # R_ins^T R_col, in camera axes
    ang = np.degrees(d.magnitude())
    m = d.mean()
    print(f"rotation COLMAP vs INS camera: median {np.median(ang):.2f} deg, p90 {np.percentile(ang, 90):.2f};"
          f" mean offset (camera axes, rotvec deg) {np.round(np.degrees(m.as_rotvec()), 2)},"
          f" spread around it median {np.median(np.degrees((m.inv() * d).magnitude())):.2f} deg")
    return names, t, res


# ---------------------------------------------------------------------------
# Sonar


def nearest_pings(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index of the ping closest in time to each t, and the time difference ping - t [s]."""
    import h5py
    with h5py.File(H5) as f:
        tp = f["time_unix"][:]
    k = np.clip(np.searchsorted(tp, t), 1, len(tp) - 1)
    k = np.where(np.abs(tp[k - 1] - t) < np.abs(tp[k] - t), k - 1, k)
    return k, tp[k] - t


def sonar_grid():
    """Common range grid (row centres, m) and bearings (rad, ascending, + = starboard = right). The grid uses the
    coarsest resolution in the file over the smallest row count, so it never extends past any ping's last row."""
    import h5py
    with h5py.File(H5) as f:
        res, n = f["ping/range_resolution_m"][:], f["ping/n_ranges"][:]
        bearings = np.radians(f["bearings_deg"][:])
    dr = res.max()
    rows = int(np.floor((n * res).min() / dr))
    return (np.arange(rows) + 0.5) * dr, bearings


def load_polar(idx: np.ndarray, ranges: np.ndarray) -> np.ndarray:
    """Pings idx resampled (linear in range, per beam) onto `ranges`: (len(idx), rows, beams) uint8."""
    import h5py
    out = []
    with h5py.File(H5) as f:
        for k in idx:
            img = f["intensity"][k].astype(np.float32)          # (510, beams); rows past n_ranges are padding
            x = ranges / f["ping/range_resolution_m"][k] - 0.5    # fractional source row, row r at (r + 0.5) res
            i0 = np.clip(np.floor(x).astype(int), 0, f["ping/n_ranges"][k] - 2)
            w = (x - i0)[:, None]
            out.append(np.round((1 - w) * img[i0] + w * img[i0 + 1]).astype(np.uint8))
    return np.stack(out)


def colmap_points(T_sim, rgb: bool = False):
    """COLMAP sparse points in the local ENU frame: reprojection error < 1.5 px and seen in >= 3 images (and their
    colours, uint8, if rgb)."""
    s, R, tr = T_sim
    xyz, col = [], []
    for line in open(SFM / "sparse/0/points3D.txt"):
        if line[0] == "#":
            continue
        v = line.split(maxsplit=8)
        if float(v[7]) < 1.5 and len(v[8].split()) >= 6:
            xyz.append([float(v[1]), float(v[2]), float(v[3])])
            col.append([int(v[4]), int(v[5]), int(v[6])])
    xyz = s * np.array(xyz) @ R.T + tr
    return (xyz, np.array(col, np.uint8)) if rgb else xyz


def predicted_hits(pts_s: np.ndarray, bearings: np.ndarray, ranges: np.ndarray, vfov_deg: float = SONAR_VFOV,
                   range_scale: float = 1.0):
    """Points in the sonar frame (x right, y down, z fwd) -> (row, beam) of those inside the fan. No occlusion, flat
    beam pattern over the vertical aperture. range_scale multiplies the true range into the recorded range."""
    x, y, z = pts_s.T
    h = np.hypot(x, z)
    el, b, r = np.arctan2(-y, h), np.arctan2(x, z), np.sqrt(h ** 2 + y ** 2) * range_scale
    dr = ranges[1] - ranges[0]
    ok = (np.abs(el) <= np.radians(vfov_deg) / 2) & (b >= bearings[0]) & (b <= bearings[-1]) & \
         (r >= ranges[0] - dr / 2) & (r < ranges[-1] + dr / 2)
    row = np.floor(r[ok] / dr).astype(int)
    beam = np.round(np.interp(b[ok], bearings, np.arange(len(bearings)))).astype(int)
    return row, beam


TILTS = np.arange(0.0, 20.01, 0.5)
RANGE_SCALES = (1.0, 1.015, 1.03)     # recorded / true range: 1.03 ~ sea-water setting in fresh water (my estimate)
BLOCK = (5, 4)                        # score on 10 cm x 4 beam cells: the point cloud is sparse


def fit_tilt(every: int = 4):
    """Sonar tilt from the data. For every `every`-th frame and each tilt: the COLMAP points (from the whole run, so
    also those reconstructed from the other loop) are transformed into the sonar frame, those inside the fan give a
    predicted image log(1 + points per cell); score = Pearson correlation with the recorded ping on the same cells,
    averaged over frames. Assumes the points sample the surfaces the sonar hears (seabed, fuselage), and ignores
    occlusion and the vertical beam pattern; the score is relative, only its peak position matters."""
    names, t, T_wc, T_sim, *_ = aligned_cameras()
    pts = colmap_points(T_sim)
    ranges, bearings = sonar_grid()
    sel = np.arange(0, len(names), every)
    idx, dt = nearest_pings(t[sel])
    polar = load_polar(idx, ranges)
    R_, B_ = len(ranges) // BLOCK[0], len(bearings) // BLOCK[1]
    obs = polar[:, :R_ * BLOCK[0], :B_ * BLOCK[1]].reshape(len(sel), R_, BLOCK[0], B_, BLOCK[1]).mean((2, 4))
    print(f"{len(pts)} COLMAP points (err < 1.5 px, >= 3 views), {len(sel)} frames, ping offset max "
          f"{np.abs(dt).max() * 1000:.1f} ms; grid {len(ranges)} rows x {ranges[1] - ranges[0]:.5f} m")
    score = np.zeros((len(RANGE_SCALES), len(TILTS), len(sel)))
    T_cs = {tl: T_cam_sonar(tl) for tl in TILTS}
    for j, f in enumerate(sel):
        near = pts[np.linalg.norm(pts - T_wc[f, :3, 3], axis=1) < ranges[-1] + 0.5]
        o = obs[j].ravel()
        for a, tl in enumerate(TILTS):
            T = T_wc[f] @ T_cs[tl]
            ps = (near - T[:3, 3]) @ T[:3, :3]
            for q, k in enumerate(RANGE_SCALES):
                row, beam = predicted_hits(ps, bearings, ranges, range_scale=k)
                keep = (row < R_ * BLOCK[0]) & (beam < B_ * BLOCK[1])
                cnt = np.bincount((row[keep] // BLOCK[0]) * B_ + beam[keep] // BLOCK[1], minlength=R_ * B_)
                p = np.log1p(cnt)
                score[q, a, j] = np.corrcoef(p, o)[0, 1] if p.std() > 0 else np.nan
    np.savez(SCENE.parent / "run13_tilt_fit.npz", score=score, tilts=TILTS, range_scales=RANGE_SCALES, frames=sel)
    half = len(sel) // 2
    for q, k in enumerate(RANGE_SCALES):
        m = np.nanmean(score[q], axis=1)
        b1, b2 = (TILTS[np.nanargmax(np.nanmean(score[q][:, s_], axis=1))] for s_ in (slice(0, half), slice(half, None)))
        per = TILTS[np.nanargmax(np.nan_to_num(score[q], nan=-1), axis=0)]
        print(f"range scale {k:.3f}: best tilt {TILTS[np.nanargmax(m)]:4.1f} deg (score {np.nanmax(m):.3f}; at 10 deg "
              f"{m[TILTS == 10.0][0]:.3f}); first / second half of the run {b1:.1f} / {b2:.1f}; per-frame best "
              f"p25/50/75 {np.percentile(per, 25):.1f} / {np.median(per):.1f} / {np.percentile(per, 75):.1f}")
        print("   score vs tilt: " + "  ".join(f"{tl:.0f}:{v:.3f}" for tl, v in zip(TILTS, m) if tl % 2 == 0))
    overlay(T_wc, pts, sel, polar, ranges, bearings, TILTS[np.nanargmax(np.nanmean(score[0], axis=1))])


def overlay(T_wc, pts, sel, polar, ranges, bearings, best, n=4):
    """Recorded pings (polar: range up, bearing across) with the predicted point hits at 10 deg and at the best tilt."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = np.linspace(0, len(sel) - 1, n + 2)[1:-1].astype(int)
    fig, ax = plt.subplots(2, n, figsize=(4 * n, 8.5), sharey=True)
    ext = [np.degrees(bearings[0]), np.degrees(bearings[-1]), ranges[0], ranges[-1]]
    for c, j in enumerate(pick):
        f = sel[j]
        near = pts[np.linalg.norm(pts - T_wc[f, :3, 3], axis=1) < ranges[-1] + 0.5]
        for r_, tl in enumerate((SONAR_TILT_DOWN, best)):
            a = ax[r_, c]
            a.imshow(polar[j], origin="lower", aspect="auto", extent=ext, cmap="cividis", vmax=np.percentile(polar[j], 99.5))
            T = T_wc[f] @ T_cam_sonar(tl)
            row, beam = predicted_hits((near - T[:3, 3]) @ T[:3, :3], bearings, ranges)
            a.scatter(np.degrees(bearings[beam]), ranges[row], s=0.3, c="#E69F00", alpha=0.35, linewidths=0)
            a.set_title(f"frame {f:06d}, tilt {tl:.1f} deg", fontsize=10)
            if c == 0:
                a.set_ylabel("range [m]")
            if r_ == 1:
                a.set_xlabel("bearing [deg] (+ = starboard)")
    fig.suptitle("Chepstow: recorded ping (cividis) and COLMAP points inside the sonar fan (orange)\n"
                 f"top: calibration tilt {SONAR_TILT_DOWN:.0f} deg, bottom: best-scoring tilt {best:.1f} deg")
    out = Path(__file__).parent / "outputs/figures/chepstow_sonar_tilt.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90, bbox_inches="tight")
    print(out)


def export_scene(tilt_down_deg: float = SONAR_TILT_DOWN):
    """Common-format scene (export.write_scene) in SCENE: the 1408 px SfM images, aligned COLMAP camera poses, the
    nearest ping per frame, sonar pose = camera pose x T_cam_sonar(tilt); start points = COLMAP points."""
    import cv2
    from export import write_ply, write_scene
    names, t, T_wc, (s, R, tr), res, *_ = aligned_cameras()
    meta_in = json.loads((OUT / "frames.json").read_text())
    idx, dt = nearest_pings(t)
    ranges, bearings = sonar_grid()
    T_cs = T_cam_sonar(tilt_down_deg)

    def frames():
        for n, (name, k) in enumerate(zip(names, idx)):
            img = cv2.cvtColor(cv2.imread(str(OUT / "images" / f"{name}.jpg")), cv2.COLOR_BGR2RGB)
            yield {"image": img, "sonar": load_polar([k], ranges)[0], "T_world_camera": T_wc[n],
                   "T_world_sonar": T_wc[n] @ T_cs, "time": t[n], "source_index": int(name)}

    meta = {"dataset": "chepstow", "sequence": SCENE.name, "poses": {
        "world": "local ENU (x east, y north, z up), origin = INS CRP at the first frame",
        "camera": "COLMAP (fixed pinhole), similarity-aligned to the INS camera positions",
        "sonar": f"camera pose x calibration camera -> sonar, sonar tilt {tilt_down_deg} deg down",
        "colmap_model": str(SFM / "sparse/0"), "alignment_scale": float(s), "alignment_R": R.tolist(),
        "alignment_t": tr.tolist(), "alignment_residual_m": {"median": float(np.median(res)), "max": float(res.max())},
        "sonar_tilt_down_deg": tilt_down_deg, "T_camera_sonar": T_cs.tolist(),
        "ping_minus_frame_time_s": {"median_abs": float(np.median(np.abs(dt))), "max_abs": float(np.abs(dt).max())},
        "ranges": "as recorded (sound speed set to 1501 m/s, sea water), resampled to one grid"}}
    sonar = {"model": "Oculus M1200d", "ranges": ranges, "bearings": bearings,
             "horizontal_fov": np.radians(SONAR_HFOV), "vertical_fov": np.radians(SONAR_VFOV)}
    size = meta_in["w"], meta_in["h"]
    tf = write_scene(SCENE, frames(), K=scaled_K(), dist=np.zeros(5), fisheye=False, image_size=size, sonar=sonar,
                     meta=meta)
    # start points: the filtered COLMAP points (user decision 2026-12-07: standard 3DGS init, all four methods), not
    # the sonar returns write_scene puts in points3d.ply (kept for reference)
    xyz, rgb = colmap_points((s, R, tr), rgb=True)
    write_ply(SCENE / "points3d_colmap.ply", xyz, rgb)
    tf["ply_file_path"] = "points3d_colmap.ply"
    (SCENE / "transforms.json").write_text(json.dumps(tf, indent=1))
    print(f"{len(names)} frames -> {SCENE} (tilt {tilt_down_deg} deg, ping offset max {np.abs(dt).max() * 1000:.1f} ms)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sonar":
        export_scene(float(sys.argv[2]) if len(sys.argv) > 2 else SONAR_TILT_DOWN)
    else:
        {"frames": write_frames, "colmap": run_colmap, "check": check_ins, "tilt": fit_tilt}[cmd]()
