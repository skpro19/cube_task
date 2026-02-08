# TensorBoard Data Extraction

## Scripts

### `export_tensorboard_to_json.py`
Extract TensorBoard data to JSON format.

**Flags:**
- `--logdir <path>`: Auto-find .tfevents file in directory
- `--output-dir <path>`: Custom output directory (default: logs/tensorboard/<parent_dir>)
- `--summary-only`: Print metrics summary without saving files
- `--combine`: Create single combined JSON instead of individual files

**Behavior:** Deletes existing output directory before creating new files (prevents silent overwrites)

**Examples:**
```bash
# Quick extraction with auto-directory
python scripts/tensorboard/export_tensorboard_to_json.py --logdir logs/rl_games/reach_v1/2026-01-23_10-35-23/summaries

# Summary only (no files saved)
python scripts/tensorboard/export_tensorboard_to_json.py --logdir logs/... --summary-only

# Single combined file
python scripts/tensorboard/export_tensorboard_to_json.py --logdir logs/... --combine
```

### `export_tensorboard_to_csv.py`
Extract TensorBoard data to CSV format.

**Flags:**
- `--logdir <path>`: Auto-find .tfevents file in directory
- `--output-dir <path>`: Custom output directory (default: logs/tensorboard/<parent_dir>)
- `--summary-only`: Print metrics summary without saving files
- `--combine`: Create single combined CSV instead of individual files

**Behavior:** Deletes existing output directory before creating new files (prevents silent overwrites)

**Examples:**
```bash
# Quick extraction with auto-directory
python scripts/tensorboard/export_tensorboard_to_csv.py --logdir logs/rl_games/reach_v1/2026-01-23_10-35-23/summaries

# Summary only (no files saved)
python scripts/tensorboard/export_tensorboard_to_csv.py --logdir logs/... --summary-only

# Single combined file
python scripts/tensorboard/export_tensorboard_to_csv.py --logdir logs/... --combine
```

## Key Metrics
- `rewards/iter`: Episode rewards per iteration
- `losses/a_loss`, `losses/c_loss`: Actor/critic losses
- `performance/step_fps`: Training speed
- `episode_lengths/iter`: Episode lengths