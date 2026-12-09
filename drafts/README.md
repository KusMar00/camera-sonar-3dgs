# Thesis writing: state, decisions, open questions (2026-12-09)

Thesis: "Underwater 3D Reconstruction in Degraded Visual Conditions using Sonar-Camera Fusion", MSc Computer Science,
IT University of Copenhagen. Supervisors: Stella Grasshof and Olaya Alvarez Tunon. Written in Overleaf by the user;
the files here are drafts and fact sheets to write from. The user's own understanding is the deliverable: every
claim must be one the user can explain and defend.

## Research questions (from the thesis draft)

- RQ1: How does geometric accuracy of camera-only 3DGS, SeaSplat and Z-Splat change from clear water to Jerlov 9C,
  against ground-truth geometry?
- RQ2: Does combining the water model with sonar supervision give lower geometric error than either alone?
- RQ3: How much do the water model and the sonar each contribute to geometry and to novel-view appearance as
  turbidity increases?

## Chapter structure (agreed with supervisor 2026-12-09) and programme guideline

1 Introduction, 2 Related Work (incl. 2.4 survey of datasets), 3 Methods, 4 Data, 5 Experiments,
6 Results & Discussion, 7 Conclusion.

ITU guideline (pasted by the user): Methods = mathematical methods and our adaptations, NO implementation details;
Experiments = what was done, measures, reproducibility, with "Data" (may be its own chapter) and "Implementation
details" (parameter settings); Results objective, interpretation in Discussion.
Rule used: equations / adaptations / why -> Methods; numbers, weights, schedules, repos, commits -> Experiments
(Implementation details); preprocessing, poses, GT, synthetic turbidity -> Data chapter.

## Drafts in this folder

| File | Covers | Status |
|---|---|---|
| `combined_method.tex` | 3.6 The Combined Method; 5.x Implementation Details | drafted 2026-12-09, has \todo items |
| `experiments_overview_protocol.tex` | 5.1 Overview (experiment -> RQ table, hypotheses H1-H3); 5.2 Evaluation protocol | drafted 2026-12-09, has \todo items |
| `factsheet_datasets_poses.md` | facts for chapter 4 (UXO recording, sensors, poses, sync, split) | fact sheet, not prose |

Writing mode: the user first chose "Claude gives fact sheets, user writes prose"; on 2026-12-09 the user asked for
LaTeX drafts of 3.6, Implementation details, 5.1 and 5.2. Mark uncertain items with \todo{} (the thesis uses todonotes).
Facts in the drafts were checked against the method repo code on 2026-12-09.

## Corrections the user's Overleaf draft needs (found 2026-12-09)

- Section "4.2 The combined model" sits in the Data chapter: move into 3.6; its implementation part into Experiments.
- 4.2 says "every few forward passes are chosen as a sonar pass": wrong. One shuffled pool of camera + sonar views,
  one view per iteration (~53 % sonar on UXO).
- 3.5 Eq. 3.16 gives an L2 sonar loss with weight w: the code uses L1 on per-column max-normalised histograms, no w.
- 3.5 describes the paper's sonar rendering (optical-axis depth, Gaussian into the column of its centre); the code
  bins over range and adds per pixel to the pixel's column. 3.6 draft states this; 3.5 needs a forward reference
  (and its "Check that this is actually how the code handles this" todo can go).
- "Both Z-Splat and SeaSplat are forks of Inria, so combining is easy": we ported SeaSplat as a module and validated
  it on SeaThru-NeRF Panama; we did not merge forks.
- Table 5.1 is stale: says UXO test = every 8th frame, 32 views, 64,267 iterations; current split is every 10th frame
  (25 views), camera+sonar runs 63,233 iterations. Its numbers are from older code (buggy sonar gradients).
- Table 5.2 promises geometric accuracy on Sonar-MASt3R, which has no geometry ground truth.
- Intro "exceeding 120 FPS" and "Check this claim" todos still open (verify against Kerbl et al. / own research project).

## Open decisions (the user's)

- Data chapter: drop the "Exploratory data analysis" heading and put EDA findings where they justify a choice
  (recommended), or keep it.
- Keep Sonar-MASt3R and/or Chepstow as a real-turbidity experiment, or drop both (recommended: at most one, framed as
  photometric/qualitative transfer check).
- Synthetic turbidity description: move from Experiments 5.1.1 to the Data chapter (recommended).
- Restoration metric (score restored J against the clear images): not computed; cheap (render.py saves `restored/`).
- Seeds: one run per configuration; run 2-3 seeds or state as limitation.
- Metric depth in the water model: present as deviation from SeaSplat or as "normalisation unnecessary for metric scenes".
- Hypotheses H1-H3 in 5.1 must be what the user expected before seeing results; rewrite or drop.

## Proposed Data chapter structure (not yet drafted)

4.1 Dataset selection (criteria + table of examined candidates and why rejected: Opti-acoustic = SLAM odometry, short
sequences; Sonar-MASt3R = no GT, fan video only; Sunboat = no extrinsics; Chepstow = no GT) / 4.2 Common scene format /
4.3 UXO: recording and sensors, camera images, camera poses, ground-truth geometry, sonar poses and synchronisation
(GT before sonar poses: the -3.44 cm correction is fitted against the mesh), sonar preprocessing, synthetic turbidity,
split and initialisation / 4.4 SeaThru-NeRF Panama (validation only) / 4.5 real turbid data (optional).

Where results and evidence live: method repo `docs/uxo_turbidity_results.md`, `docs/zsplat_sonar_gradients.md`,
`docs/chepstow_baseline.md`.
