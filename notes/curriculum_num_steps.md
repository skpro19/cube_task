# Understanding `num_steps` in IsaacLab Curriculum Configurations

## Overview

When configuring curricula in IsaacLab, the `num_steps` parameter is crucial but can be confusing. This document explains how it works and provides examples.

## Key Concepts

### Environment Steps vs RL Training Steps

IsaacLab curricula use **environment steps**, not RL training iterations.

- **Environment Steps**: Each time the simulation advances (one action → observation cycle)
- **RL Training Steps**: Each time the RL algorithm performs an optimization update

### Parallel Environments Matter

With parallel environments (`--num_envs=N`), you get N environment steps per RL training iteration.

## The `num_steps` Parameter

In curriculum configurations like `CurriculumTermCfg`, `num_steps` counts **environment steps**, not RL training steps.

```python
# Example curriculum
ee_near_cube_threshold = CurrTerm(
    func=mdp.modify_term_cfg,
    params={
        "address": "rewards.ee_near_cube.params.distance_threshold",
        "modify_fn": mdp.linear_decay_curriculum,
        "modify_params": {
            "initial_value": 0.10,
            "final_value": 0.02,
            "num_steps": 100_000,  # ← This is ENVIRONMENT steps
            "param_name": "ee_near_cube_threshold",
        }
    }
)
```

## Examples

### Example 1: Training with 4096 Environments

**Setup:**
- `--num_envs=4096`
- `max_epochs: 1500` (in RL-Games config)
- Curriculum: `num_steps = 4_096_000`

**Calculation:**
```
Training epochs to complete curriculum = num_steps / num_envs
                                       = 4,096,000 / 4,096
                                       = 1,000 training epochs
```

**What happens:**
- Curriculum completes at ~67% of total training (1000/1500 epochs)
- The threshold decays from 0.10 to 0.02 over the first 2/3 of training

### Example 2: Training with 64 Environments

**Setup:**
- `--num_envs=64`
- Same curriculum: `num_steps = 100_000`

**Calculation:**
```
RL training steps to complete = 100,000 / 64
                             ≈ 1,562 RL training steps
```

**What happens:**
- Curriculum takes much longer to complete
- Same total environment steps (100k), but spread over more RL iterations

### Example 3: Achieving Specific RL Training Duration

**Goal:** Curriculum should last 100 RL training steps

**With 4096 environments:**
```
num_steps = desired_RL_steps × num_envs
         = 100 × 4,096
         = 409,600 environment steps
```

**With 64 environments:**
```
num_steps = 100 × 64 = 6,400 environment steps
```

## Common Pitfall

**❌ Wrong assumption:**
```python
# Thinking: "This will take 10 million RL training steps"
"num_steps": 10_000_000,  # Actually takes ~2,441 RL steps with 4096 envs!
```

**✅ Correct approach:**
```python
# Desired: 100 RL training steps with 4096 envs
"num_steps": 100 * 4096,  # = 409,600 environment steps
```

## How to Choose `num_steps`

1. **Decide timeline in RL training steps** (what matters for your experiment)
2. **Calculate:** `num_steps = desired_RL_steps × num_envs`
3. **Consider typical values:** IsaacLab curricula often use 10k-120k environment steps

## Verification

Monitor curriculum progress in training logs. The `linear_decay_curriculum` function prints progress like:
```
[100000 | 50.0% | ee_near_cube_threshold | 0.060 => 0.050]
```

The percentage shows curriculum completion based on environment steps.