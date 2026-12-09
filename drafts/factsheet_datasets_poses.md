# Fact sheet: UXO data, poses, preprocessing (for thesis chapter 4)

Tags: [data] checked in the recording / exported files; [code] from this repo or the method repo; [notes] from earlier
sessions; [confirm] check before writing (source given).

## Dataset and recording

- UXO dataset, DFKI: github.com/dfki-ric/uxo-dataset2024; paper Dahn et al., OCEANS 2024 Halifax (in the bibliography).
  Test tank, ARIS Explorer 3000 + GoPro Hero 8 on a gantry crane with an ARIS AR3 pan/tilt rotator. [confirm tank size]
- Recording used: `20lbs_incendiary/2023-09-21_120653` [data]. notes.txt: left to right, z 750, tilt -22 deg, roll 0,
  Min Transmit, 15 dB. 771 GoPro images, 772 ARIS frames at 15 Hz. Exported every 3rd frame, source index 163..931:
  257 frames, 5 Hz, ~54 s. Sonar pan changes 19 -> 165 deg over the recording.
- Excluded: mortar flyby 105856 (GoPro clip/sync mismatch), ellipse 155609 (poses inconsistent, only 59 % of target
  origins in label boxes). [notes]

## Sonar settings (aris_frame_meta.csv) [data]

- Range window 0.695-2.010 m (WindowStart 0.695, WindowLength 1.3155), 441 samples per beam (~3.0 mm), 128 beams.
- Horizontal FOV 30.26 deg (0.528 rad); vertical aperture 15 deg [confirm: ARIS 3000 spec sheet; user-provided].
- FrequencyHiLow = 1 (high-frequency mode) [confirm the MHz value in the ARIS datasheet, likely 3.0 MHz].
- Sound speed 1491 m/s, water temperature 23 C. Raw samples (`aris_raw`) used, not the fan images.

## Camera images [code: uxo.py, export.py]

- GoPro intrinsics: dataset 'wide' calibration (fx 1312.44, fy 1312.61, cx 980.42, cy 531.34) with the cv2.fisheye
  distortion model, which fits best (checked 2026-09-30 by projecting target origins into labelled frames).
- Undistorted to a centred pinhole, 1920x1080, f = 1353.07 px (export.undistorter: largest centred rectangle); ~71 x 44
  deg FOV. Training at half resolution (960x540).

## Camera poses [code: export_uxo_colmap; data: transforms.json "poses"]

- Gantry pose chain from the authors' demo/transforms_nb.ipynb: world -> gantry xyz -> rotator Euler xyz (roll, tilt,
  pan) -> camera / sonar (transforms.yaml).
- Gantry camera poses give blurry training views: camera-only 32.60 dB vs 39.73 with COLMAP (same images, split).
  Gantry vs COLMAP camera rotation 4.8 deg median, max 7.4 (steady pitch ~3.3 deg + variation with the rotator pan;
  an earlier note said ~4.5 deg).
- Used: COLMAP SfM with the pinhole intrinsics fixed, 257/257 registered, 0.96 px reprojection error; Umeyama
  similarity on camera POSITIONS to the gantry positions: scale 0.15264, residual 2.5 cm median, 6.3 cm max.
  Orientation from COLMAP, metric scale and frame from the gantry. User decision 2026-11-11.

## Sonar poses and synchronisation

- Sonar pose = COLMAP camera pose x the fixed camera->sonar transform (transforms.yaml). Sonar ~35 cm from the camera.
- Boresight correction: the casing echo sat 3.4 cm behind the GT mesh. Fitted on even frames, checked on odd frames:
  median offset 3.4 -> 0.0 cm (|offset| median 1.4 cm). Applied -3.44 cm along sonar z (scene suffix `_sonarcal`).
  Translation along the boresight only (user decision): y unobservable, fitted x (+12.7 cm) implausible. A drift of
  ~2.7 cm along the recording (+4.8 -> +2.0 cm) remains, cause unknown (sound speed, timing, extrinsic: unproven).
  Depends on the GT mesh -> describe the mesh first.
- Time sync: gantry rows, sonar pan and GoPro images are matched on FrameTime (PC arrival clock), not on the sonar
  timestamp; FrameTime - sonarTimeStamp jitters by ~74 ms (~1 frame). A constant latency is undetectable. Limitation.

## Ground-truth mesh [code: uxo_gt.py docstring]

- Dataset's Metashape model of the target (non-metric) placed in the scene frame: scale from triangulated end-face
  centres (casing length 34.1 cm), roll by ICP, then a 6-DOF silhouette-IoU fit. Held-out IoU 0.868, 3.2 mm median to
  the COLMAP casing points, scale uncertain by ~5 %. Output `prepared/uxo/..._colmap/gt_mesh.npz`.

## Sonar preprocessing [code: method repo scene/sonar_camera_reader.py]

- Polar image resampled onto pinhole columns (column u looks along bearing atan(tan_u); centre column one beam wide),
  rows = range bins = the polar rows from the first one beyond 0.3 m (UXO: the whole 0.695-2.01 m window, 441 bins).
- MAD cleaning per frame (k = 5): background = median, sigma = 1.4826 x MAD; pixels <= background + 5 sigma -> 0,
  background subtracted from the rest. Frames with < 20 non-zero pixels dropped. Each column scaled to max 1.
- Known effect: column max-one scaling turns faint echo traces into full-strength echoes.

## Synthetic turbidity [code: uxo_turbidity.py]

- I = J e^{-beta z} + B_inf (1 - e^{-beta z}) in linear light (sRGB decoded/encoded), gamma = beta.
- Per-pixel range by ray-casting GT mesh + fitted floor plane (~8 deg tilt) + 3 vertical walls; cube and stand pole
  not modelled.
- Levels: T1 = Jerlov 7C; T3/T5 = 9C spectral ratio scaled to green transmission 0.30 / 0.07 at 0.92 m (beyond the
  Jerlov range). Jerlov coefficients read off Akkaynak et al. CVPR 2017 Fig. 3d (7C [0.55, 0.54, 0.77], 9C [0.70, 0.80,
  1.30] /m RGB). B_inf = 9C 1-m transmission colour (olive-brown), luminance 1.25 x lit floor.
- Known flaw: mesh silhouette ~5 % larger than the casing -> thin rim with target range (up to ~5 grey levels at T3).

## Split and initialisation [code]

- With --eval, frames 9, 19, ..., 249 are test: 232 train / 25 test camera views; all 257 sonar views train.
- Start points: 100k random points in `init_bounds` (+-1.3 m cube around the target origin): no sensor prior.
  (Chepstow instead starts from COLMAP points; user decision 2026-12-07, needs one sentence of justification.)

## SeaThru-NeRF Panama

Validation of the SeaSplat port only. [fill view count / resolution from the dataset]
