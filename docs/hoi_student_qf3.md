# HOI student: QF3 with the teacher's world model as the critic (scaffold)

Code: `src/supermimic/learners/qf3.py` (actor-update math), `src/supermimic/student/wm_q.py` (Q_WM),
`src/supermimic/student/qf3.py` (runner), entry point `src/supermimic/scripts/train_student_qf3.py`, jobs
`tools/hoi/train_student_qf3.sbatch` and `smoke_student_qf3.sbatch`, tests `tests/test_student_qf3.py`.
Method: QF3 (arXiv 2610.08789, qf3-rl.github.io), with its TD critic replaced by Q_WM.

Status: framework only. How the world model's action gradient is trusted is open (below).

## What it does

It starts from the DAgger student (`--init_student`, iter_027000) and keeps the DAgger run's env,
reward, physics, libraries, inputs, sensor noise and `ReturnSampler` resets. The student's input
normalizers stay frozen. Nothing but the student is trained: the teacher's world model, EMA actor and
critic are frozen.

One iteration:

1. **Collect.** Every world takes `qf3.num_steps` (4) steps. The student acts from N(0, I) flow init
   noise (`qf3.collect_noise_scale` 1) with the model's 6 Euler steps; evaluation keeps zero noise.
   Each row stores:
   - the student's condition;
   - the executed action;
   - the teacher's label;
   - the world model's start state, read before the action as the teacher runner stores its replay:
     full state, previous raw action, command in flight, sim context and clip frame.
2. **Update.** `qf3.updates_per_iteration` (2) actor steps on `qf3.batch_size` (8192) rows: half from
   the rollout, half from the replay ring (`DaggerReplay`, mode-stratified, 131072 rows). Per row:
   - draw noise ε and a logit-normal flow time t (the DAgger loss's), with `x_t = (1 − t) ε + t a`;
   - the head's x0 at `x_t` (the student predicts the action, `x0 = x_t + (1 − t) v`);
   - QF3's one-step clipped prediction `â = a + clip(x0 − a, ±(1 − t) α)`, which equals
     `x_t + (1 − t)(u + clip(v − u, ±α))`: every coordinate stays within `(1 − t) α` of `a`, and a
     coordinate where the clip binds passes no Q gradient;
   - `g = dQ_WM/da` at `â` (`WorldModelQ.value_and_grad`), passed through `transform_q_grad`;
   - loss `q_weight · (−g · â) + fm_weight · L_fm(x0, a)`. The surrogate's gradient equals that of
     `−Q_WM(s, â)`; keeping `g` apart lets it be reshaped before it reaches the policy.
3. The rollout joins the ring.

`a` is the flow-matching target and the clip's centre: the executed action (`--qf3.target buffer`,
QF3's replay action) or the teacher's label (`--qf3.target teacher`).

## Q_WM

```
Q_WM(s, a) = Σ_{k<H} γ^k alive_k r_k + γ^H alive_H V(s_H)
s_0 = s,  a_0 = a,  a_k = teacher(s_k) for k ≥ 1,  s_{k+1} = f_WM(s_k, a_k)
```

This is the teacher's BPTT objective from one state with the first action given:
- world-model rewards;
- soft-termination survival (survival masking);
- the teacher run's `critic.pt` at the last state, clamped at `v_max`.

The teacher acts after `a`: the imagined states have no student inputs, and V is the teacher's value.
So Q_WM estimates the teacher's Q(s, a). By default `dQ/da` flows through the teacher's later actions
(the total derivative, as in the teacher's training and the trust test). `--wm_q.continuation_grad
false` holds them fixed instead.

The world model is built from the teacher checkpoint alone:
- `world_model.pt`: dynamics; hidden widths and the in-flight-command input are read from its weights;
- the representation and sim context of `Teacher`;
- `critic.pt`.

Defaults (H 32, γ 0.99, survival masking, termination softness 0.05) are the teacher runs'.

| setting | default | source |
|---|---|---|
| target and clip centre | executed action | QF3 |
| α (clip, velocity units), λ (`fm_weight`) | 1, 1 | placeholders: QF3 does not report them |
| flow-matching loss | x0 error, logit-normal t (the DAgger loss); `--qf3.fm_loss velocity` for QF3's | ours |
| condition dropout in the flow-matching term | none | as FPO++ |
| actor lr, AdamW betas, weight decay, grad-norm clip | 1e-5, (0.9, 0.95), 1e-4, 1 | the FPO++ runs |
| mode mix | dense / vr3pt / planner 0.3 / 0.2 / 0.5 | the FPO++ runs |
| collection | 4096 worlds × 4 steps, noise 1, 6 Euler steps | ours |
| Q_WM | teacher iter_003250's world model, actor and critic, H 32 | the teacher |

## Monitors

`qf3/` on W&B, every key in `progress.jsonl`:
- `q`: mean Q_WM at `â`.
- `q_grad_median`, `q_grad_max_over_median`: per-row `‖dQ/da‖` (its tail).
- `clip_fraction`: share of coordinates where the clip binds.
- `fm_loss`.
- `q_over_fm`: median over rows of the Q term's gradient norm on the head's x0 over the
  flow-matching term's. It says which term moves the head.

The evaluation charts are those of the FPO++ runs.

## Open: how the Q_WM gradient is handled

`transform_q_grad` (`--qf3.q_grad`) only has `none` so far. From the trust tests on the teacher
(ft1500, 5152 start states; memory and `wmtrust_20261209a_ft1500_step0`):
- The step-0 gradient's simulator trust is about the same as the whole rollout's: ~0.43 below the
  median G, ~0.17 at 1–3×, ~0 above 3×.
- Signs agree 76% / 61% / ~55%.
- Rows above 3× the median carry large norms with no signal.

Choices to make:
- a per-row cap or weight by the norm (relative to the batch median);
- normalization of the Q term's scale against λ;
- the horizon H;
- the continuation gradient;
- whether the WM or critic should be refit on student data.

## Running

```
sbatch -p batch -q normal --gres=gpu:l40s:1 tools/hoi/smoke_student_qf3.sbatch
sbatch tools/hoi/train_student_qf3.sbatch [--qf3.* / --wm_q.* overrides]
```

Defaults of both: train `simref_all_20261127_02`, evaluate `simref_eval_20261127_02`, teacher
iter_003250 of the simref fine-tune, start from iter_027000. A `--log_dir` holding `trainer_state.pt`
resumes; the replay ring starts empty again.
