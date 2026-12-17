# Kuavo ACT post-training

The same entry point runs PPO and SAC in simulation and on the real robot.
Select the algorithm with [act_ppo.yaml](../../configs/post_train/act_ppo.yaml)
or [act_sac.yaml](../../configs/post_train/act_sac.yaml), then set `env.backend`
and `base.checkpoint`. The shipped profiles resize RGB to 640 × 480 in simulation
and 848 × 480 on the real robot. Startup checks each camera against the ACT
checkpoint's input shape. Use a checkpoint trained for the selected observation
and action contract.

## Set up the training host

Use the LeTools ROS and LeRobot training environment. Initialize the pinned
LeRobot checkout.

```bash
bash setup_post_train.sh
```

The [LeTools PPO trainer](ppo.py) implements direct-action PPO for ACT with
PyTorch. It adapts RL-100's action-chunk probability ratio and GAE.

## Train or collect episodes

```bash
python -m kuavo_model.post_train check
python -m kuavo_model.post_train train
python -m kuavo_model.post_train train --resume --checkpoint /path/to/checkpoints/last
```

`--config` precedes the subcommand. The default is
`configs/post_train/act_ppo.yaml`. Each online round collects at least 2048
executed control steps from complete episodes. An action chunk contributes its
actual number of executed steps. The episode that reaches the threshold runs to
completion before the update.

The default per-episode limits for both backends are 500 executed steps and
200 seconds after execution starts. At the default 10 Hz, 500 steps take about
50 seconds of control time. The time limit includes inference and pauses and
is checked between control calls. The ready timeout covers the preceding
task reset and readiness phase.

The default budget is 500 rounds, cumulative on resume. Each completed round
commits a native ACT export and the optimizer, counters, RNG and algorithm
state. `checkpoints/last` and `checkpoints/previous` point to the two latest
full recoveries. The first round has only `last`. At each 25-round evaluation
interval, `checkpoints/update_*` keeps the deployable ACT weights. SAC evaluates
those weights after the round commits.

Pass the run directory or its `checkpoints/last` path to `train --resume`
to continue the same run. Resume verifies the commit and uses the latest
complete recovery. If that recovery is damaged, it tries the preceding one.
For a legacy full checkpoint, pass its path explicitly to resume into a new
run. The older PPO and SAC training state formats are still supported.

### PPO

PPO uses `post_train_state.pt` for the critic, exploration scale and optimizer
states. Resume with the YAML used for the original environment contract.
`updates.jsonl` records one row per round. `epoch_losses` contains the mean
minibatch losses for each epoch, with a null Actor loss when no Actor minibatch
was updated. `mean_episode_return` averages the undiscounted return of complete
rollouts, and `success_rate` is the fraction of those rollouts that succeeded.
`entropy` is the updated policy's Gaussian entropy in nats for one normalized
action vector. `clip_fraction` is the fraction of Actor training samples whose
executed-chunk probability ratio fell outside the PPO clip interval. It is
null if there were no Actor optimizer steps.

The simulator must provide its usual evaluator and repeatable reset/ready
cycle. For a real robot, the backend publishes JSON requests on
`env.real.episode_topic`. A task node or an operator adapter responds on
`env.real.event_topic` with the same `episode_id` and an `event` of `ready`,
`success`, `failure` or `abort`. Readiness confirms that resetting the task
and its objects is complete. Outcomes belong to the active episode.

```json
{"episode_id":"<id from reset_requested>","event":"ready"}
```

Rollouts sample the normal ACT action prefix with Gaussian exploration in
model action space. The execution length comes from the ACT checkpoint
(`n_action_steps: 100` with the LeTools default). A checkpoint with native
temporal ensembling executes one action per observation. PPO applies Gaussian
exploration to the fused ACT mean and stores the pending predictions and counts
before each decision. During optimization it recomputes the current mean from
the saved history and the current ACT prediction. The value network also sees
that history. The PPO ratio uses the saved sampled actions and old
log-probabilities over the actually executed prefix. The critic
sees every valid completed episode. PPO applies the actor loss only to
successful episodes, which conditions the update on the observed task outcome.
The CVAE encoder remains frozen during this stage.

To collect and update in separate jobs, use the same checkpoint and backend
configuration for both. PPO collection defaults to the same control-step
budget as online training. Supply the entire completed collection as one PPO
batch. Use the resulting checkpoint for the next collection and pass
`--resume` to subsequent updates to keep the cumulative round count.

```bash
python -m kuavo_model.post_train collect --mode ppo
python -m kuavo_model.post_train train --rollouts /path/to/ppo_rollouts
```

### SAC

```bash
python -m kuavo_model.post_train --config configs/post_train/act_sac.yaml check
python -m kuavo_model.post_train --config configs/post_train/act_sac.yaml train
python -m kuavo_model.post_train --config configs/post_train/act_sac.yaml train \
  --resume --checkpoint /path/to/checkpoints/last
```

SAC fine-tunes the ACT action mean and keeps the CVAE encoder frozen during
online training. It samples a reparameterized tanh Gaussian centered on the ACT
prediction in bounded action coordinates. When the checkpoint enables native
temporal ensembling, SAC executes one action per observation and uses the
checkpoint's full prediction horizon and coefficient. Each episode resets the
ensemble. Replay carries the pending native predictions and counts. The actor
fuses its current differentiable prediction with that recorded context, and
the Q networks condition on the pending predictions and counts. Deterministic
evaluation uses the original ACT temporal ensembler. The two Q heads train on all valid
replay. The actor and temperature sample states from successful episodes with
`actor_state_sampling: success_only`. Use `all` for full replay state sampling.
Each action plan is stored with its executed rewards. For a block of `k` steps,
the target discounts each reward by its step index and bootstraps with
`gamma ** k`. Failure and success terminate the target. Step and wall-clock
timeouts bootstrap from the final observation.

Actor optimization, TD targets, temperature and entropy logging all use the
same tanh-corrected log probability averaged over the action steps and
dimensions. The default target entropy is -0.5 nats per action scalar, with
initial temperature 0.01. Every 25 rounds the runner exports the native ACT and
runs 10 deterministic evaluation attempts by default. These attempts go to
`evaluations.jsonl`, separately from training and replay. Each completed attempt
has a per-seed result alongside the evaluation export. Resume finishes any
missing attempts for the saved round before collecting more training data.
The recorded seed is the value passed to environment reset. The simulator
task controls scene resets.

To collect SAC rollouts separately and use them for one training round:

```bash
python -m kuavo_model.post_train --config configs/post_train/act_sac.yaml collect --mode sac
python -m kuavo_model.post_train --config configs/post_train/act_sac.yaml train \
  --rollouts /path/to/sac_rollouts
```

The recorded batch must meet the round's control-step budget. A standalone SAC
round that reaches the evaluation interval opens the configured backend for
evaluation. SAC accepts rollouts from multiple actor versions with the same
backend, observation, action and processor contract. Episode IDs are checked
against previous imports. Online and recorded batches contribute to the same
warmup and update counters on resume. The first 100 action chunks fill replay.
After warmup, each additional chunk schedules one gradient update by default.

SAC checkpoints store the twin Q networks, target networks, temperature,
optimizers, counters and replay index in `sac_state.pt`. The neighboring
`replay/` contains the indexed episode files. Keep the whole checkpoint when
moving or resuming a run. Replay keeps 4096 active chunks by default and stores
shared block-boundary observations once per episode. Episode files referenced
by either of the two full recovery points remain available through their
snapshots. Periodic evaluation exports contain the deployable model and
evaluation records.

## Refit ACT on successful deployment recordings

Sim and real use the same bag recorder and refit entry point. The recorder
checks the converter's required topics and closes one temporary bag per
episode. A successful episode with complete topic coverage is moved to
`success_bags/`. Failed, truncated and aborted episodes leave a result log.
`env.sim.bag_topic_aliases` and `env.real.bag_topic_aliases` map the canonical
converter topic to the actual live topic of the same type and units.

```bash
python -m kuavo_model.post_train collect --mode act --episodes 10 --checkpoint /path/to/pretrained_model
python -m kuavo_model.post_train refit --checkpoint /path/to/pretrained_model \
  --bags /path/to/success_bags --expert-dataset /path/to/expert/lerobot
```

`refit` also accepts a directory of manually selected successful bags.
`profile.json` next to a recorded `success_bags/` directory supplies the
conversion profile. For manually recorded bags, the selected backend's
parameters supply the profile. Refit converts the bags, checks compatibility
with the expert dataset, and initializes a fresh supervised ACT run from the
supplied weights. That stage updates the CVAE and exports its matching
processors with the trained weights.

To automate this only in simulation, enable `data_augmentation`, set
`after_actor_updates` and `expert_dataset`, and choose `output_root`. At the
first reached trigger the online run exports ACT, collects the configured
number of deterministic attempts with those weights, and uses that same
checkpoint to initialize supervised ACT refit with a new optimizer. The
resulting checkpoint can initialize another PPO or SAC run. Use the same
algorithm YAML before the `collect` or `refit` command to select its backend and
camera profile.
