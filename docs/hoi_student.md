# HOI student: DAgger distillation into a flow-matching transformer

Code: `src/supermimic/student/`, entry points `src/supermimic/scripts/train_student.py` and
`eval_student.py`, jobs `tools/hoi/train_student.sbatch` and `smoke_student.sbatch`.

## What is copied from ProtoMotions `hoi/keyframe_history`

The student is ProtoMotions' latest keyframe recipe, variant v3 of arm E, trained here from scratch
(not from the released v5 student):

- **Network** (`model.py`): the v5 unified diffusion-policy transformer (d 512, 4 pre-norm layers,
  8 heads, FFN 1024, readout at the current proprio token), the multimodal C root-waypoint family and
  the D/E object family (10-frame object pose history, object keyframe and 2 past keyframes, a
  128-point PointNet shape token). The action head is the x0-parameterized FiLM MLP (512, 512) with
  zero-initialized modulations and output, sampled by 6 Euler steps. Every condition token has a
  sinusoidal time embedding (seconds × 0.25).
- **Modes** (`condition.py`), one per episode:
  - dense: the reduced64 reference (torso rotation relative to the current torso | joint velocities |
    joint positions) at 1, 2, 5, 7, 12, 18, 25 frames ahead;
  - vr3pt: head and both hands, position and rotation, at the same seven slots;
  - planner: one countdown keyframe (pelvis xy / yaw, both hands and feet, the object pose) at a
    deadline drawn by `ultra_speed_dense` (1–2 s while the reference object is slower than 0.2 m/s,
    else 0.5–1 s, capped at the clip end), the 2 previous keyframes at negative times, root / hands+feet
    / object each visible with p 0.8 per episode, hand rotation with p 0.5.
  - object (this branch, not in ProtoMotions): no robot reference at all, only the reference
    object pose (pose9 in the current torso heading frame) at 1, 5, 10, 15, 25, 40, 50, 75, 100,
    150 frames ahead (0.02–3 s), re-read every step and clamped to the clip's last frame like the
    dense slots; one token per offset (the shared object pose encoder, a fourth object type
    embedding, the offset's time embedding).
  The object history and shape are seen in every mode; the planner and object modes show object
  targets. Training mix (user, 2026-12-09): vr3pt / planner / object 0.2 / 0.4 / 0.4, dense off
  (the 27k student: dense / vr3pt / planner 0.4 / 0.2 / 0.4).
- **Shape augmentation** (this branch): 32 FPS point sets per object variant (set 0 the
  deterministic one, the others from another surface sample and a random FPS start); each
  training episode takes one at random and adds per-point uniform noise of ±5 mm, drawn anew for
  every update batch. Evaluation uses set 0 without noise.
- **Noise**: zero flow init noise when collecting and evaluating (v2f_zero); student-only sensor
  noise on the proprio history (gyro 0.2 rad/s, joints 0.01 rad, joint velocity 0.5 rad/s, gravity
  0.05 rad) and on the object pose (per frame 5 mm / 0.02 rad, per episode bias 10 mm / 0.03 rad).
- **Training**: flow-matching x0 loss with logit-normal t (mean −0.4), 5 % element dropout on the
  condition masks, 2 AdamW steps per iteration on 16384 samples (half new, half from a 131072-sample
  ring, mode-stratified), gradient clip 1.0, weight decay 0.

## What differs, and why

| | ProtoMotions v3 | here |
|---|---|---|
| start | released v5 student, staged unfreezing at update 2000 | from scratch, all groups train from update 0 |
| learning rate | per group, 1e-4 new encoders, 3e-5 pretrained, 1.8e-5 head | 1e-4 for all, linear warm-up over 1000 updates (user, 2026-11-30) |
| normalizers | v5's, frozen | recorded from collected (unmasked) observations until iteration 2000, then frozen |
| rollout | student only from iteration 1, 1024 worlds × 16 steps | teacher executes a share β of new episodes, β 1 → 0 over 1000 iterations; 4096 worlds × 4 steps |
| mode mix | 0.3 / 0.3 / 0.4 | 27k: 0.4 / 0.2 / 0.4 (dense / vr3pt / planner); now vr3pt / planner / object 0.2 / 0.4 / 0.4 (user) |
| VR head | dummy body 0.4 m above the pelvis | hw3's head (mid360) frame on `torso_link` (user) |
| hands | rubber_hand, wrist_yaw_link + (0.12, 0, 0) | same offset on mjlab's wrist_yaw_link |
| shape points | object mesh | union surface of the library's collision hulls, FPS 128 |
| teacher | ULTRA PPO 5800 | Supermimic privileged MLP, simref fine-tune iter_003250 (EMA actor) |
| physics | ProtoMotions' | Supermimic hw3 with its randomization, mjlab action contract |
| resets | failure-segment RSI | the teacher's `ReturnSampler` on env rewards |
| always-hidden v5 tokens | dense max-coords and joint grid, padded | not built (same output) |

Frames: the library is 50 Hz, one frame per control step. At a decision `cmd.time_steps` is the frame
the next state is scored against, so the current state is frame `time_steps - 1` and a slot `s` frames
ahead reads frame `time_steps - 1 + s` (clamped to the clip's last frame, its time staying `s · dt`).

## W&B dashboard

Project `supermimic_hoi_dagger`, laid out like ProtoMotions' multimodal DAgger runs
(`hoi-multimodal-dagger`), one row every 10 iterations (step = iteration). The per-mode charts (`mode/`, `fail_`, `eval/`) cover the trained modes only
(vr3pt, planner, object; dense is off):

- `train/`: `action_teacher_MSE` (student vs teacher action on the collected states, all modes),
  `mean_HOI_reward` (the env reward per step: the weighted sum of all 15 reward terms, body tracking
  and HOI, without mjlab's dt scaling), `loss`, `grad_norm`, `iteration`, `learner_updates`;
- `mode/<mode>/`: `success_rate`, `mean_episode_s`, `mean_failed_episode_s`, `episodes` of the
  training episodes that ended in the last 100 iterations (`EpisodeOutcomes`);
- `fail_<mode>/<cause>`: each failure cause's share of those episodes. Causes, first match wins, a
  failure over a coincident end: `bounds` = `nonfinite_state`, `fall` = `anchor_pos` / `anchor_ori`
  (torso height or tilt off the reference), `tracking` = `bad_object` (object off the reference
  relative to the torso), `failure_other` = any other failure term; `missing_hands` and
  `env_termination` have no counterpart in this env and stay 0;
- `eval/<mode>/` (every 1000 iterations) and `eval/teacher/` (step 0): pass rates (with and
  without the object orientation, see Evaluation), fall rate, mean first-failure time and mean
  body / object errors on the held-out clips;
- `system/`: `iteration_s`, `GPU_MiB`.

Everything else (per-mode MSE, beta, lr, timings, `HOI/<object>` statistics) goes to the run
directory's `progress.jsonl`, and every evaluation's full metrics to its
`eval_checkpoints/iter_*/eval_metrics.json`.

## Videos

`tools/hoi/render_student.py` replays the held-out evaluation with a saved `student.pt` in each
mode (`rollout`, cluster GPU), picks clips per object by one mode's verdict (`bundle`, default dense,
2 passing and 3 failing of 5 per object; `--select all` takes the clips that pass in the most modes)
and renders them locally with MuJoCo (`render`): one panel
per mode under a shared camera: the dense panel with the reference as a translucent blue ghost, the
vr3pt panel with the reference paths of the head and hands over a 1 s window (the last 0.5 s faint,
the next 0.5 s bright, the seven target slots as dots), the planner panel with its current and past
keyframes (pelvis with heading, hands, feet, object pose) in yellow, the object panel with the
object goals in yellow (the path of their origins with a dot per offset, the object at each goal fading
with the time ahead, one ghost for goals that coincide; `--modes vr3pt,planner,object`, the default
now). The clips are concatenated after a title card into one `all.mp4`. The replay is a new run of
the nondeterministic evaluation, so a few verdicts can differ from the in-training one.

## Evaluation

`StudentEvaluator` reuses `HoiEvaluator` (one world per held-out clip, nominal physics, first allowed
start frame, no early terminations, seed 42, the teacher's pass/fail rules) and plays the student in one
forced mode with clean inputs, every planner part visible, zero init noise. Dense mode is directly
comparable to the teacher (`run_teacher` plays it in the same harness: 80/84 in one run on
`simref_eval_20261127_02`, repeat mean 77.4). The evaluation is nondeterministic; compare repeat means
(`eval_student.py --repeats 8`).

A clip passes (`body_and_object_pose_pass`) when the mean body position error stays at most 0.5 m in
every frame (`phc_pass`) and the object is never more than 0.2 m or 45° off for longer than 0.3 s
(`object_pose_pass`). `object_position_pass` / `body_and_object_position_pass` apply the same 0.2 m,
0.3 s rule to the object position alone, ignoring its orientation. Report with every evaluation: the
phc pass rate, both pass rates (pose and position only), and the mean body and object position
errors.

Completion-gated planner (evaluation only, `KeyframeGate`; `eval_student.py --gate-max-holds N`,
`render_student.py rollout --gate-max-holds N`): at a keyframe's deadline (the final one a frame
early) the keyframe counts as reached when the worse hand is within 0.15 m of its hands and the object
within 0.15 m of its position. A missed keyframe is held up to N times: the reference clock goes back
1 s (not before the newest past keyframe or the episode start), so the countdown runs again and every
input is of a kind the student saw in training; then the next keyframe comes regardless. Scoring follows
the rewound clock, so the usual verdicts still fail a clip that falls behind once. The gate adds per
clip and per object `gate/completed_rate` (final keyframe reached), `gate/clean_rate` (every keyframe
reached), `gate/keyframe_reach_rate` (at all) and `gate/keyframe_first_rate` (at the first deadline),
`gate/holds_per_clip` and `gate/time_ratio`. N = 0 only measures: the ungated planner's numbers.
