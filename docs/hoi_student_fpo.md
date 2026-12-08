# HOI student: FPO++ fine-tuning on the env reward

Code: `src/supermimic/learners/fpo.py` (objective), `src/supermimic/student/fpo.py` (runner), entry
point `src/supermimic/scripts/train_student_fpo.py`, jobs `tools/hoi/train_student_fpo.sbatch` and
`smoke_student_fpo.sbatch`. Method: FPO++ (arXiv 2602.02481), checked against its reference code
(github.com/amazon-far/fpo-control, `isaaclab_fpo/algorithms/fpo.py` and the G1 motion-tracking config).

## What it does

It starts from the DAgger student (`--init_student`, default iter_027000) and keeps everything the
DAgger run used: the env, reward, physics, libraries, inputs, sensor noise and the `ReturnSampler`
resets. The student's input normalizers stay frozen.

One iteration:

1. **Collect.** Every world takes 24 steps. The student acts by 50 Euler steps from N(0, I) init noise.
   Evaluation keeps the deployed recipe: 6 steps, zero noise. Each executed action gets 16 (time, noise)
   pairs, with logit-normal times as in the DAgger loss. The x0 flow-matching loss of each pair under the
   collecting policy is stored (`l_old`). The teacher labels every state, for logging and for the
   optional teacher term.
2. **Advantages.** GAE (γ 0.99, λ 0.95) with the teacher run's critic, `critic.pt` next to the teacher
   checkpoint. Its input is the rep state, the world-model goal and the sim context, as the PPO
   runner's. Three zero-initialized input columns are appended for the student's mode (one-hot). The
   advantages are normalized over the rollout and clamped to ±5.
3. **Update.** 5 epochs × 4 minibatches. Each minibatch takes one critic step (MSE to the returns,
   lr 1e-4). From iteration 150 on it also takes one actor step (lr 1e-5) on the FPO++ surrogate:
   - The ratio is per pair: `ρ = exp(l_old − l_new)`. Both losses are clamped at 3. The log ratio is
     clamped at 3 in the forward pass only (straight-through).
   - The trust region is ASPO: PPO's clip (ε 0.01) for positive advantages, and SPO's
     `ρA − |A|/(2ε)(ρ−1)²` otherwise.
   - Gradients accumulate over 2048-sample chunks; the gradient norm is clipped at 1.
   - The encoder runs under bf16 autocast; the head and the losses are fp32.

Optimizer: AdamW, betas (0.9, 0.95), weight decay 1e-4, for both networks.

| setting | value | source |
|---|---|---|
| training sampler | 50 steps, noise 1 | user (2026-12-07) |
| deployed / evaluated sampler | 6 steps, zero noise | user |
| reward | the env's, unchanged (keeps `action_rate_l2` −0.1) | user |
| critic | teacher `critic.pt` + mode one-hot (zero columns), 150 warm-up iterations | user |
| mode mix | dense / vr3pt / planner 0.3 / 0.2 / 0.5 | user |
| lr actor / critic | 1e-5 / 1e-4 | FPO++ fine-tuning setting |
| clip, pairs per action, ratio | 0.01, 16, per pair + ASPO | FPO++ |
| loss / log-ratio / advantage clamps | 3 / 3 / ±5 | reference G1 tracking config |
| loss reduction | mean over the 29 action dims | reference G1 tracking config |
| loss form | x0 error with logit-normal t (the DAgger loss); `--fpo.ratio_loss velocity --fpo.ratio_times uniform` for the reference's | ours; the paper uses velocity with U(0, 1) |
| rollout | 4096 worlds × 24 steps, 5 epochs × 4 minibatches | ours / FPO++ |

The x0 loss equals (1 − t)² times the velocity loss at the same pair. Our ratio therefore moves less
for a given change of the policy than the paper's, most of all at pairs near the action.

## Switches (off by default)

- `--fpo.caps_weight W`: CAPS temporal smoothness. Each actor step adds W × the mean squared change
  of the deployed action (zero noise, 6 steps) between consecutive steps of an episode, over
  `--fpo.caps_pairs` (2048) random pairs. The gradient goes through the sampler.
- `--fpo.teacher_weight W`: W × the DAgger flow-matching loss (with its condition dropout) on the
  teacher's labels of the collected states.
- `--fpo.action_perturb_std S`: Gaussian noise on the executed and stored actions. The reference's
  tracking config uses 0.1.
- `--fpo.ratio_loss velocity`, `--fpo.ratio_times uniform`: the ratio's per-pair loss as the
  reference computes it, the velocity error (x0 error / (1 − t)) at t uniform on [0.005, 0.995].
- `--fpo.shuffle_advantages True` (diagnostic): permutes the advantages over the rollout, so the
  update has no signal left. Compared with a normal run, it shows how much of the policy's change
  comes from the signal and how much from noise.
- `--fpo.negate_advantages True` (diagnostic): flips the advantages' sign. If the signal is real,
  this degrades the policy much faster than the shuffled control.

## The first full run collapsed (2026-12-07)

Job 1594496, with all defaults, was cancelled at iteration 900:
- The critic warm-up was fine: explained variance 0.95, and the evaluation at iteration 100 was at the 27k baseline.
- From the first actor update (iteration 150) the policy drifted away monotonically:

  | iteration | 150 | 200 | 300 | 900 |
  |---|---|---|---|---|
  | `teacher_mse` | 0.18 | 0.70 | 2.6 | 8.5 |
  | training reward | 6.75 | 5.0 | 2.5 | −2.3 |

- Evaluation joint pass fell to 11 / 34 / 18 at iteration 200 and to 0 from iteration 300 on, when 90 % or more of the clips fell.
- The trust region saw little of this: the clip fraction was 0.02–0.1 and `ratio_dev` 0.002–0.004.

The `shift_*` and `dloss_*` monitors below measure that gap directly.

## Diagnostics and the end of the route (2026-12-07/08)

Short batch runs from 27k: 50 critic warm-up iterations, then the actor, evaluations every 50
iterations (joint pass, of 84, dense / vr3pt / planner). The iteration-50 evaluations of seven runs all
score the unchanged 27k actor and give the noise floor: joint 42 (40–45) / 60 (58–63) / 48 (48–49),
position only 47 / 65 / 52, phc 0.90 / 0.95 / 0.90, body error 0.139 / 0.075 / 0.130 m, object
position error 0.136 / 0.094 / 0.147 m.

Round 1 (iterations 50 → 100):

| run | `shift_a0` per iteration | training reward | `teacher_mse` | training action rate | eval joint |
|---|---|---|---|---|---|
| A defaults | 1e-3 | 6.73 → 4.35 | 0.19 → 0.86 | 1.84 → 4.35 | 40/58/48 → 7/19/13 |
| B velocity ratio, uniform t | 1.5e-4 | 6.84 → 6.78 | 0.18 → 0.23 | 1.73 → 1.67 | 43/60/48 → 37/57/41 |
| C actor lr 1e-6 | 1.4e-4 | 6.76 → 6.39 | 0.19 → 0.29 | 1.85 → 2.09 | 43/60/45 → 40/54/43 |
| D shuffled advantages | 7e-4 | 6.72 → 5.34 | 0.19 → 0.49 | 1.84 → 3.17 | 43/61/49 → 28/43/21 |

- The collapse reproduces (A), and the damage is jitter: the action rate rises in training and in
  evaluation.
- The x0 ratio is blind near the action. In A the per-pair x0 loss at t ≥ 0.9 changes by 2e-4 per
  iteration, the same change weighted as a velocity loss by about 1.0.
- The velocity ratio (B) picks less harmful directions, not only smaller steps: B and C move the policy
  equally far, but B loses far less reward and has no rising jitter. Still nothing improves.

Round 2:
- **E, negated advantages:** collapses much faster than A (iteration 100: training reward 2.4, eval
  joint 1/1/1 with 93–98 % falls), so the advantages do point somewhere. Reward lost per unit of
  cumulative `shift_a0` is 83 for E and 48 for A: the signal is about a quarter of the update's harm.
- **F, velocity ratio to iteration 200:** a steady decline, eval joint 45/59/49 → 28/42/31.
- **H, velocity ratio with training noise 0.5:** declines like F, 43/59/49 → 30/49/34 at iteration 150.
- **G, velocity ratio + `teacher_weight` 1, against I, the same with shuffled advantages:** the same.
  Training reward about 6.83 and 6.88, `teacher_mse` 0.19 → 0.137 and 0.130, action rate 1.84 → 1.65
  in both. Eval joint at iteration 150: G 49/61/48, I 47/60/45.

Every variant without the teacher term drifts down, and with it the RL term adds nothing measurable.
The route was dropped on 2026-12-08. The one gain, dense joint 47–49 in G and I against the floor's
40–45, comes from the teacher loss alone. Low-LR DAgger from 27k reproduces it but costs planner, see
`docs/hoi_student.md`, "Continuing a saved student".

## Monitors and the W&B dashboard

Project `fpo_plus`. W&B makes one chart per key and groups the charts in sections by the key's
prefix before the first `/`, in the order the keys first appear. Every metric is logged as three charts,
`<metric>_dense`, `<metric>_vr3pt`, `<metric>_planner`. The run config in W&B is a flat handful of
settings; the full config is the run directory's `fpo_cfg.json`.

| section | charts | when |
|---|---|---|
| `eval_pass` | `joint` (clips of 84 passing body and object pose), `joint_position` (object position only, clips), `phc` (rate) | every 100 iterations and at 0 |
| `eval_error` | `body_m`, `object_position_m` (mean errors), `fell` (rate) | same |
| `eval_smooth` | `action_rate` (executed action's squared change per step, summed over joints), `action_spread` (per-joint std of 16 noise-1 samples of the 6-step sampler; 27k: about 0.19 / 0.17 / 0.24), `reward_gap` (see below) | same |
| `train` | `reward` (env reward per step of the noisy training actions), `teacher_mse` (zero-noise action vs the teacher's), `action_rate` (zero-noise action's rate on the training inputs), `noise_dev` (RMS per joint of noisy minus zero-noise action), `iteration_s` | every 10 iterations |
| `fpo` | `surrogate`, `clip_fraction`, `ratio_dev` (mean \|ρ − 1\|), `grad_norm` (from the end of the critic warm-up), `value_loss`, `explained_variance`, `shift_a0` / `shift_sample` (see below); `caps_loss` / `teacher_loss` with their switches | same |
| `episodes` | `success`, `fall`, `object_lost` (bad_object): shares of the training episodes that ended in the last 20 iterations | same |

`reward_gap` is that mode's training reward since the previous evaluation (noisy actions, training clips)
minus its evaluation reward per step (deployed actions, held-out clips). It is a trend, not a level: the
two differ in clips, starts and terminations even at equal skill.

`shift_a0` and `shift_sample` measure how far one iteration's actor updates moved the policy. Before and
after the updates, `--fpo.probe_rows` (1024) rollout rows are re-sampled with the same noise. The
monitors are the mean squared change per action dimension of the deployed action (zero noise, 6 steps)
and of the collecting sampler's action (50 steps from the probe's noise-1 start).
`dloss_<x0|vel>_<noisy|mid|clean>` (in `progress.jsonl`) gives the mean |change| of the stored actions'
per-pair losses, which equals |log ρ|. It uses 8 uniform-time pairs per probe row, binned at t < 0.5,
0.5–0.9 and ≥ 0.9 (t = 1 is the action). Together they show where in flow time the update changed the
model, and what the ratio could see of it.

Everything else goes to the run directory's `progress.jsonl`, for example:
- `approx_kl` and `cfm_loss`;
- `ratio_dev_first` (the first chunk before any actor step; should read about 0);
- the per-mode training rewards;
- every failure cause;
- timings and `HOI/<object>` statistics.

Each evaluation's full metrics and the student go to `eval_checkpoints/iter_*/`. The iteration-0
directory has no `student.pt`, since it is the start. `eval_student.py --monitor-samples 16` gives the
same monitors for any saved student.

## Running

```
sbatch -p batch -q normal --gres=gpu:l40s:1 tools/hoi/smoke_student_fpo.sbatch   # smoke + full-size timing
sbatch tools/hoi/train_student_fpo.sbatch --run_name student-fpo-27k              # liu-compute
```

W&B project `fpo_plus`. A preempted job continues from `$RUN_DIR/trainer_state.pt`.
