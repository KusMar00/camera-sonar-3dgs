"""Sonar-MASt3R dataset (Phung & Camilli, ICRA 2026, arXiv 2603.13585; https://sonar-mast3r.github.io/): sonar
geometry and fan -> polar resampling.

The authors' ROS bags record the sonar only as the viewer's rendered fan image (/oculus_wrist/oculus_viewer/image,
722x398 bgr8), not as raw polar pings, so the polar (range x bearing) image that export.py and Z-Splat expect has to
be resampled from the fan. Sonar: Oculus M3000d at 1.2 MHz (paper: "MT3000d"), 512 beams 0.25 deg apart, 0.6 deg
angular resolution, 130 x 20 deg aperture, max range set to 2 m (paper Sec. IV, Blueprint Subsea spec sheet).

Fan geometry, measured on the dataset1 frames (not documented by the authors):
    apex at the bottom centre of the image, (360.4, 397.8) px from a line fit of both fan edges;
    edges at +-65.4 deg from vertical (130.8 deg; the extra 0.8 deg is edge anti-aliasing);
    outer arc at 397.4-397.6 px from the apex at every bearing, i.e. the 2 m range spans the image height.
Assumed: the viewer draws each beam at its true bearing (image angle = bearing). fan_to_polar keeps the image's
left-right order (column 0 = image left); relative to the recorded oculus_link pose the bearings turned out to be
mirrored, which export.export_sonar_mast3r corrects (evidence there).

Intensity: the viewer tints a grey value (R ~= G, B boosted), so (R + G) / 2 recovers the grey value. That is
displayed brightness after the viewer's gain and display curve, monotonic in echo strength but not proportional.
"""

from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

FAN_SIZE = (722, 398)                  # (width, height) of the viewer image
FAN_APEX = (360.5, 397.5)              # (x, y) px, pixel-centre coordinates: bottom edge, centred
FAN_RADIUS_PX = 398.0                  # apex to outer arc (top edge of the image) = MAX_RANGE
MAX_RANGE = 2.0                        # [m]
HORIZONTAL_FOV = np.radians(130.0)
VERTICAL_FOV = np.radians(20.0)
# 398 range bins = one per fan pixel along the radius (5.03 mm, the rendering's resolution; native is 2.5 mm).
# 256 beams 0.51 deg apart: close to the 0.6 deg beam width. The fan resolves that spacing from 0.57 m outward;
# 512 beams would only interpolate neighbours below ~1.1 m, where the rendering has merged them.
N_RANGES, N_BEAMS = 398, 256


def polar_axes(n_ranges: int = N_RANGES, n_beams: int = N_BEAMS) -> tuple[np.ndarray, np.ndarray]:
    """Bin centres: ranges [m] (row 0 = closest) and bearings [rad] (column 0 = leftmost, positive to the right)."""
    ranges = (np.arange(n_ranges) + 0.5) * MAX_RANGE / n_ranges
    bearings = (np.arange(n_beams) + 0.5) * HORIZONTAL_FOV / n_beams - HORIZONTAL_FOV / 2
    return ranges, bearings


def _fan_pixel(r: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fan image pixel (x, y) of range r [m] and bearing b [rad]: bearing measured from vertical, right positive."""
    rho = r * FAN_RADIUS_PX / MAX_RANGE
    return FAN_APEX[0] + rho * np.sin(b), FAN_APEX[1] - rho * np.cos(b)


def fan_gray(fan_bgr: np.ndarray) -> np.ndarray:
    """Grey value of the tinted viewer image, float32: (R + G) / 2."""
    assert fan_bgr.shape[1::-1] == FAN_SIZE, f"expected a {FAN_SIZE} viewer image, got {fan_bgr.shape}"
    return (fan_bgr[..., 2].astype(np.float32) + fan_bgr[..., 1]) / 2


def fan_to_polar(fan_bgr: np.ndarray, n_ranges: int = N_RANGES, n_beams: int = N_BEAMS) -> np.ndarray:
    """Polar sonar image uint8 (n_ranges, n_beams) from a viewer fan image (BGR, as cv2 reads it), bilinear."""
    ranges, bearings = polar_axes(n_ranges, n_beams)
    x, y = _fan_pixel(ranges[:, None], bearings[None, :])
    polar = cv2.remap(fan_gray(fan_bgr), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.clip(np.rint(polar), 0, 255).astype(np.uint8)


def polar_to_fan(polar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Render a polar image back into the viewer's fan layout (float32 grey, and the mask of pixels inside the fan).
    Used to check the round trip fan -> polar -> fan."""
    ranges, bearings = polar_axes(*polar.shape)
    W, H = FAN_SIZE
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    r = np.hypot(xx - FAN_APEX[0], FAN_APEX[1] - yy) * MAX_RANGE / FAN_RADIUS_PX
    b = np.arctan2(xx - FAN_APEX[0], FAN_APEX[1] - yy)
    inside = (r <= MAX_RANGE) & (np.abs(b) <= HORIZONTAL_FOV / 2)
    rows = np.interp(r, ranges, np.arange(len(ranges)))       # clamps at the outermost bin centres
    cols = np.interp(b, bearings, np.arange(len(bearings)))
    fan = cv2.remap(polar.astype(np.float32), cols.astype(np.float32), rows.astype(np.float32), cv2.INTER_LINEAR)
    return np.where(inside, fan, 0).astype(np.float32), inside


# ---------------------------------------------------------------------------
# Sequences (as exported from the bag by prepare_sonar_mast3r.ipynb)


def load_calibration(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """(K, plumb_bob distortion, (w, h)) of the raw camera from the authors' camera.yaml (ROS camera_calibration)."""
    c = yaml.safe_load(Path(path).read_text())
    assert c["distortion_model"] == "plumb_bob"
    return (np.array(c["camera_matrix"]["data"]).reshape(3, 3), np.array(c["distortion_coefficients"]["data"]),
            (c["image_width"], c["image_height"]))


def pose_matrices(pos: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    """(N, 4, 4) sensor-to-world matrices from positions (N, 3) and xyzw quaternions (N, 4)."""
    T = np.tile(np.eye(4), (len(pos), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:, :3, 3] = pos
    return T


def load_sequence(seq: Path, max_dt: float = 0.05) -> dict:
    """Camera frames paired with their nearest sonar frame, from a bag export (cam_frames/, sonar_frames/, poses.npz).

    Returns "t" [s since the first camera frame], "cam_idx", "sonar_idx", "dt" [s, sonar minus camera time],
    "T_world_dwe_cam" and "T_world_oculus" (4x4 forward-kinematics poses in the arm base frame, as recorded:
    dwe_cam with the camera looking along +z, oculus_link with the boresight along +x).
    """
    p = np.load(Path(seq) / "poses.npz")
    cam_t, son_t = p["cam_stamp_ns"] / 1e9, p["sonar_stamp_ns"] / 1e9
    k = np.clip(np.searchsorted(son_t, cam_t), 1, len(son_t) - 1)
    near = np.where(np.abs(son_t[k] - cam_t) < np.abs(son_t[k - 1] - cam_t), k, k - 1)
    dt = son_t[near] - cam_t
    assert np.abs(dt).max() <= max_dt, f"camera frame without a sonar frame within {max_dt} s"
    return {"t": cam_t - cam_t[0], "cam_idx": np.arange(len(cam_t)), "sonar_idx": near, "dt": dt,
            "T_world_dwe_cam": pose_matrices(p["cam_pos"], p["cam_quat"]),
            "T_world_oculus": pose_matrices(p["sonar_pos"], p["sonar_quat"])[near]}


# ---------------------------------------------------------------------------
# Bag export

IMAGE_TOPICS = {"cam": "dwe_cam/image_raw", "sonar": "oculus_wrist/oculus_viewer/image"}
POSE_TOPICS = {"cam": "dwe_tf", "sonar": "oculus_tf"}
JOINT_TOPIC = "kraft/joint_states"
# joints that move the camera and sonar (both rigid on the wrist); Grip_Roll and Outer_Grip only move the gripper
ARM_JOINTS = ("Elbow", "Shoulder", "Slew", "Wrist_Pitch", "Wrist_Yaw")


def bag_path(root: Path, n: int) -> Path:
    """The bag of dataset<n> in root/bagfiles (names carry the recording time and a download suffix)."""
    (bag,) = Path(root).glob(f"bagfiles/dataset{n}_*.bag")
    return bag


def export_bag(bag: Path, out: Path, max_dt: float = 0.05):
    """One pass over a bag: every camera and sonar image as PNG ({cam,sonar}_frames/frame_000000.png ..., in stamp
    order), each with the forward-kinematics pose that has the same header stamp (poses.npz: {cam,sonar}_stamp_ns,
    _pos, _quat xyzw, arm base frame), plus the joint angles (joints.npz, export_joints).

    Images and poses are paired by header stamp (acquisition time), not by message order. Recordings can stop
    between an image and its pose (dataset3: last camera frame), or the sonar can stop before the camera (dataset5:
    last camera frame 63 ms after the last sonar frame). Such frames at the END are dropped (no pose; no sonar
    frame within `max_dt`, the limit load_sequence pairs with); anywhere else they raise.
    """
    import opti
    from rosbags.rosbag1 import Reader

    bag, out = Path(bag), Path(out)
    ts = opti.make_typestore(bag)
    topic_key = {t: ("image", k) for k, t in IMAGE_TOPICS.items()} | {t: ("pose", k) for k, t in POSE_TOPICS.items()}
    images = {k: [] for k in IMAGE_TOPICS}                     # (stamp, temp path)
    poses = {k: [] for k in POSE_TOPICS}                       # (stamp, x, y, z, qx, qy, qz, qw)
    for k in IMAGE_TOPICS:
        (out / f"{k}_frames").mkdir(parents=True, exist_ok=True)
    with Reader(bag) as r:
        conns = [c for c in r.connections if opti._norm(c.topic) in topic_key]
        for conn, _, raw in r.messages(connections=conns):
            kind, k = topic_key[opti._norm(conn.topic)]
            m = ts.deserialize_ros1(raw, conn.msgtype)
            if kind == "image":
                assert m.encoding == "bgr8" and m.step == 3 * m.width
                tmp = out / f"{k}_frames/tmp_{len(images[k]):06d}.png"
                cv2.imwrite(str(tmp), np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3))
                images[k].append((opti.stamp_ns(m), tmp))
            else:
                tr, q = m.transform.translation, m.transform.rotation   # ROS quaternion fields: x, y, z, w
                poses[k].append((opti.stamp_ns(m), tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w))

    def nearest_gap(stamps, ref):                              # |stamp - nearest ref stamp| [ns]
        j = np.clip(np.searchsorted(ref, stamps), 1, len(ref) - 1)
        j = np.where(np.abs(ref[j] - stamps) < np.abs(ref[j - 1] - stamps), j, j - 1)
        return j, np.abs(ref[j] - stamps)

    def n_valid(ok, what):                                     # frames kept: all but a failing tail
        n = len(ok)
        while n and not ok[n - 1]:
            n -= 1
        assert ok[:n].all(), f"{what} before the end of the recording"
        return n

    order = {k: sorted(images[k], key=lambda s: s[0]) for k in IMAGE_TOPICS}
    stamps = {k: np.array([s for s, _ in order[k]], np.int64) for k in IMAGE_TOPICS}
    keep = {}
    for k in IMAGE_TOPICS:
        p_stamps = np.array(sorted(s for s, *_ in poses[k]), np.int64)
        _, gap = nearest_gap(stamps[k], p_stamps)              # same stamp up to float rounding (< 1 ms)
        keep[k] = n_valid(gap < 1_000_000, f"{k}: image without a pose within 1 ms")
    _, gap = nearest_gap(stamps["cam"][:keep["cam"]], stamps["sonar"][:keep["sonar"]])
    keep["cam"] = n_valid(gap <= max_dt * 1e9, f"camera frame without a sonar frame within {max_dt} s")

    arrays = {}
    for k in IMAGE_TOPICS:
        for i, (_, tmp) in enumerate(order[k]):                # rename to stamp order, drop the tail
            if i < keep[k]:
                tmp.rename(out / f"{k}_frames/frame_{i:06d}.png")
            else:
                tmp.unlink()
                print(f"{bag.name}: dropped {k} frame {i} at the end of the recording (no pose or sonar partner)")
        st = stamps[k][:keep[k]]
        p = np.array(sorted(poses[k]), dtype=np.float64)
        j, _ = nearest_gap(st, p[:, 0].astype(np.int64))
        arrays |= {f"{k}_stamp_ns": st, f"{k}_pos": p[j, 1:4], f"{k}_quat": p[j, 4:8]}
    np.savez(out / "poses.npz", **arrays)
    export_joints(bag, out)


def export_joints(bag: Path, out: Path):
    """The arm's joint angles (/kraft/joint_states, 50 Hz) as joints.npz: stamp_ns (N,), position (N, J) [rad],
    names (J,), in stamp order."""
    import opti
    from rosbags.rosbag1 import Reader

    ts = opti.make_typestore(bag)
    rows, names = [], None
    with Reader(bag) as r:
        conns = [c for c in r.connections if opti._norm(c.topic) == JOINT_TOPIC]
        for conn, _, raw in r.messages(connections=conns):
            m = ts.deserialize_ros1(raw, conn.msgtype)
            names = names or list(m.name)
            assert list(m.name) == names, "joint order changes within the bag"
            rows.append((opti.stamp_ns(m), np.array(m.position)))
    rows.sort(key=lambda r: r[0])
    np.savez(Path(out) / "joints.npz", stamp_ns=np.array([s for s, _ in rows], np.int64),
             position=np.stack([p for _, p in rows]), names=np.array(names))


def arm_joints(seq: Path, t_ns: np.ndarray) -> np.ndarray:
    """ARM_JOINTS angles [rad] (N, 5) at times t_ns (linear interpolation of the 50 Hz joint states)."""
    j = np.load(Path(seq) / "joints.npz")
    cols = [list(j["names"]).index(n) for n in ARM_JOINTS]
    t = j["stamp_ns"] - j["stamp_ns"][0]
    tq = np.asarray(t_ns) - j["stamp_ns"][0]
    return np.stack([np.interp(tq, t, j["position"][:, c]) for c in cols], axis=1)
