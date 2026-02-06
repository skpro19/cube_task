---
name: generate-tb-json
description: Checks the current status of the training runs using Tensorboard logs
disable-model-invocation: true
---


## Instructions

- Get the user-specified TensorBoard folder from `logs/rl_games/reach_v1`, call it `<tb_folder>`
- In case,the user doesn't specify a specific TensorBoard folder, use the latest one.
- Convert the `tfevents` file in `<tb_folder>/summarise` to `.json` format using `scripts/tensorboard/export_tensorboard_to_json.py`.
- Copy the generated `json` file to `logs/latest_tb_<num_episodes>.json` where `<num_episodes>` needs to be read from the generated `json` file.


