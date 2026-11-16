# ICRA Task 1 Simulation Flywheel

This workflow collects simulation rosbag data for the existing LeTools data
conversion and DP no-depth offline BPPO training pipeline. The current
collector targets ICRA Task 1 with rq2f85 grippers; real-robot collection is
not covered by this implementation. Paths below are examples and must be
replaced for the local environment.

## Collect and inspect

Start the ICRA simulator, then run the collector with an existing simulation
deployment configuration and a local copy of the recording template
`configs/deploy/flywheel/icra_task1_sim_flywheel.yaml`. Set its `output_root`
to a writable location outside the repository.

```bash
python kuavo_deploy/src/scripts/script_auto_test_flywheel.py \
  --config /path/to/simulation_deploy.yaml \
  --flywheel-config /path/to/local_flywheel_record.yaml
```

Each collected episode has a rosbag and metadata. Inspect the results with:

```bash
python kuavo_data/flywheel/inventory.py /path/to/collection_run
```

The inventory reports `success`, `timeout`, or `invalid` based on metadata.
Review timeout outcomes before treating them as failures; invalid recordings
must not be treated as failed task attempts. Use successful trajectories for
BC training. This inventory does not independently inspect the simulator score.

## Convert and map

Convert the selected expert and flywheel bags using the existing
`kuavo_data/CvtRosbag2Lerobot.py` and retain the complete conversion log.
Prepare a source CSV with columns `bag_path,source,metadata_path`. Set `source`
to `flywheel` or `expert_success`; expert rows leave `metadata_path` empty
and must correspond to known successful demonstrations. Bag paths in the CSV
must match those recorded by the converter.

```bash
python kuavo_data/flywheel/conversion_map.py \
  --conversion-log /path/to/conversion.log \
  --sources /path/to/sources.csv \
  --dataset-root /path/to/lerobot_dataset \
  --output /path/to/episode_mapping.csv
```

The mapping tool checks the conversion log and per-episode frame counts.
Do not infer episode indices from bag names: conversion may reorder or skip
input bags. Check message timing and action alignment before using collected
data for training.

## Create mixed reward labels

```bash
python -m kuavo_model.rl100_bridge.dp_nodepth.bppo.tasks.icra_task1.outcomes_flywheel \
  --dataset-root /path/to/lerobot_dataset \
  --mapping /path/to/episode_mapping.csv \
  --output /path/to/reward_annotations.csv \
  --timeout-as-terminal
```

Successful trajectories receive reward 1 at the later stable gripper release.
The explicit flag treats a reviewed timeout as a fixed-horizon terminal at the
final converted frame, with reward 0 throughout. This is a modeling choice:
a truncated trajectory is not necessarily a terminal state. The command also
creates the adjacent `.exclusions.json` audit required by the BPPO loader.

For BC, train on successful data only. For mixed-outcome BPPO, use the
`configs/train/rl100_dp_nodepth/icra_task1/offline_bppo_flywheel.yaml` template
and set its paths and episode count for the selected dataset. See the
[BPPO guide](../../kuavo_model/rl100_bridge/dp_nodepth/bppo/README.md) for
training and the learned terminal classifier's limitations.

## Preserve and merge BPPO metadata

The following path preserves per-episode labels and source verification in a
sidecar so metadata merging and training do not have to read the raw bags.
Run it only after conversion and mapping, while the source bags and collection
metadata are still available:

```bash
python kuavo_data/flywheel/bppo_metadata.py \
  --repo-root /path/to/LeTools-Learning \
  --dataset-root /path/to/flywheel/lerobot \
  --mapping /path/to/episode_mapping.csv \
  --conversion-log /path/to/conversion.log \
  --sources /path/to/sources.csv \
  --timeout-as-terminal \
  --output /path/to/new/flywheel_bppo_metadata

python kuavo_data/flywheel/bppo_metadata.py \
  --repo-root /path/to/LeTools-Learning \
  --dataset-root /path/to/expert/lerobot \
  --expert-success \
  --output /path/to/new/expert_bppo_metadata
```

The first command explicitly treats reviewed, valid timeouts as zero-reward
fixed-horizon terminals. Omit `--timeout-as-terminal` to preserve them as
truncations excluded from the current training annotations. `--expert-success`
asserts that all selected expert episodes are known successes; it does not
verify the task outcome. Review flywheel successes independently as well.

For BC, select independently verified success episode indices and use the
installed LeRobot `split_dataset` to create a new success-only dataset. For
example, replace `VERIFIED_SUCCESS_INDICES` with the reviewed indices from
`metadata.json` (its outcome field alone is not independent success review):

```python
from collections import Counter
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import split_dataset
from kuavo_data.flywheel.bppo_metadata import dataset_episodes

source = Path('/path/to/flywheel/lerobot')
output = Path('/path/to/new/bc_subsets')
VERIFIED_SUCCESS_INDICES = [0, 1]  # Replace with reviewed episode indices.
dataset = LeRobotDataset(repo_id='local/flywheel', root=source, video_backend='pyav')
success = split_dataset(dataset, {'success': VERIFIED_SUCCESS_INDICES}, output_dir=output)['success']
_, source_episodes = dataset_episodes(source)
_, selected = dataset_episodes(success.root)
assert Counter(selected[i]['state_action_sha256'] for i in selected) == Counter(
    source_episodes[i]['state_action_sha256'] for i in VERIFIED_SUCCESS_INDICES
)
print('Success-only subset:', success.root)
# Reopen with the verified video backend before reading subset frames.
success_reader = LeRobotDataset(repo_id='local/flywheel_success', root=success.root, video_backend='pyav')
print('First subset sample keys:', list(success_reader[0]))
```

Before training BC, also decode and review the subset videos and verify episode
mapping and success labels; state/action fingerprints do not verify video.
Merge verified expert successes and this subset using the existing LeTools
merge function. For BPPO, separately merge expert successes and all valid
selected flywheel successes and timeouts. The existing merge does not filter
episodes by outcome. Exclude invalid and interrupted recordings from both
datasets. After merging the BPPO datasets, merge their sidecars using the same
source datasets:

```bash
python kuavo_data/flywheel/merge_bppo_metadata.py \
  --source /path/to/expert/lerobot /path/to/expert_bppo_metadata/metadata.json \
  --source /path/to/flywheel/lerobot /path/to/flywheel_bppo_metadata/metadata.json \
  --merged-dataset-root /path/to/merged_bppo/lerobot \
  --output /path/to/new/merged_bppo_metadata
```

Set `paths.terminal_annotations` to the resulting `reward_annotations.csv`
and set `task.excluded_episode_indices` to the indices in the adjacent
exclusions audit. The merge checks frame/state/action identities and rewrites
indices. It does not verify video content, action alignment, or task success.
Keep the LeRobot data, sidecar and audit together. Do not delete raw bags until
the intended subset's video, alignment, outcomes and training use have all been
verified; the sidecar does not archive every bag topic or invent online PPO
log-probabilities and value estimates.

## Training boundaries

The flywheel template sets `data.boundary_mode: full_chunk`: for the validated
two-observation, eight-action policy, it selects only complete action chunks
ending no later than the task terminal. A chunk ending at the terminal keeps
its success reward. The next observation beyond that terminal is replaced by
the terminal observation; this is a modeling convention, not a recorded
post-terminal transition. In the MLP dynamics path, the padded
observation's state-feature loss is masked while the reward loss remains active.
Configurations with
no boundary mode use `legacy` behavior, including existing expert-only setups.
The learned terminal model is experimental, especially for time-limit
truncations whose remaining time is not included in its inputs.

The training entry's `--check-only` loads one sample and imports components; it
does not run an optimizer update. An end-to-end smoke test must separately run
the intended Critic, Dynamics and BPPO training steps.
