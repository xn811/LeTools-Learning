# Kuavo ACT post-training

The same entry point runs simulation and real-robot post-training. Select
`env.backend` in [act_ppo.yaml](../../configs/post_train/act_ppo.yaml). Set the
checkpoint and that backend's Kuavo platform, hand, camera and ROS parameters.
Use a checkpoint trained for the same observation and action contract.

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
`configs/post_train/act_ppo.yaml`. Each PPO round collects at least 2048
executed control steps from complete episodes. An action chunk contributes its
actual number of executed steps. The episode that reaches the threshold runs to
completion before the update.

The default per-episode limits for both backends are 500 executed steps and
200 seconds after execution starts. At the default 10 Hz, 500 steps take about
50 seconds of control time. The time limit includes inference and pauses and
is checked between control calls. The ready timeout covers the preceding
task reset and readiness phase.

The default budget is 500 rounds, cumulative on resume. Every 25 rounds the
runner saves an evaluation checkpoint. It also saves at the end of training,
when returning a standalone PPO update to its caller, and before starting
automatic augmentation. `checkpoints/last` points to the latest saved checkpoint.
Each checkpoint includes a native ACT `pretrained_model` and a separate
`post_train_state.pt` with the critic, exploration scale and optimizer states.

`updates.jsonl` records one row per PPO round. `epoch_losses` contains the mean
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
(`n_action_steps: 100` with the LeTools default). PPO requires the LeTools
default `temporal_ensemble_coeff: null`. The PPO ratio uses the saved sampled
actions and old log-probabilities over the actually executed prefix. The critic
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
resulting checkpoint can start a new PPO run.
