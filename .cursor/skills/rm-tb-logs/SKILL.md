---
name: rm-tb-logs
description: Remove TensorBoard logs older than a specified date. Use when cleaning up old RL training logs in logs/rl_games/ directory, given a folder name in format YYYY-MM-DD_HH-MM-SS/summaries.
---

# Remove Old TensorBoard Logs

## Purpose
This skill helps clean up old RL training logs from the `logs/rl_games/` directory by removing folders older than a specified reference date.

## Usage
When given a folder name in the format `2026-02-10_17-16-38/summaries`, this skill will:
1. Extract the date `2026-02-10_17-16-38` from the folder name
2. Find all folders in `logs/rl_games/` directory
3. Delete folders that are older than the reference date

## Safety Notes
- Always backup important logs before running cleanup operations
- Always preview what will be deleted before running deletion commands
- Use with caution in production environments

## Instructions

When given a folder name like `2026-02-10_17-16-38/summaries`:

1. **Extract the reference date**: Take `2026-02-10_17-16-38` from the folder name
2. **Navigate to logs directory**: Go to `logs/rl_games/`
3. **List all subdirectories**: Find all folders in that directory
4. **Compare dates**: Delete folders older than the reference date

## Example Process

For folder name `2026-02-10_17-16-38/summaries`:
- Reference date: `2026-02-10_17-16-38`
- Target directory: `logs/rl_games/`
- Delete folders with modification dates before `2026-02-10 17:16:38`

## Safety First

- Always list folders before deleting: `ls -la logs/rl_games/`
- Use `find` with `-mtime` to identify old folders
- Test with `echo` before running actual deletion commands
- Consider backing up important logs first

## Example Commands

```bash
# List folders in logs directory
ls -la logs/rl_games/

# Find folders older than 2 days (adjust -mtime as needed)
find logs/rl_games/ -maxdepth 1 -type d -mtime +2

# Safe preview of what would be deleted
find logs/rl_games/ -maxdepth 1 -type d -mtime +2 -exec echo "Would delete: {}" \;

# Actually delete (use with caution!)
find logs/rl_games/ -maxdepth 1 -type d -mtime +2 -exec rm -rf {} \;
```