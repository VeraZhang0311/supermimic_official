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
| loss form | x0 error with logit-normal t (the DAgger loss) | ours; the paper uses velocity with U(0, 1) |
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
| `fpo` | `surrogate`, `clip_fraction`, `ratio_dev` (mean \|ρ − 1\|), `grad_norm` (from the end of the critic warm-up), `value_loss`, `explained_variance`; `caps_loss` / `teacher_loss` with their switches | same |
| `episodes` | `success`, `fall`, `object_lost` (bad_object): shares of the training episodes that ended in the last 20 iterations | same |

`reward_gap` is that mode's training reward since the previous evaluation (noisy actions, training clips)
minus its evaluation reward per step (deployed actions, held-out clips). It is a trend, not a level: the
two differ in clips, starts and terminations even at equal skill.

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
