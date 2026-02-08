# IsaacLab MDP Structure

## Core MDP Library
**Path:** `/ssd-500/IsaacLab/source/isaaclab/isaaclab/envs/mdp/`
- Fundamental, reusable MDP functions for all tasks
- Generic commands, actions, observations, rewards, etc.

## Task-Specific MDP Extensions
**Pattern:** `isaaclab_tasks/manager_based/{domain}/{task}/mdp/`

### Key Task MDP Folders:
- **Reach:** `/ssd-500/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach/mdp/`
  - Position/orientation tracking rewards

- **Locomotion:** `/ssd-500/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/`
  - Feet air time, slip penalties

- **Pick-Place:** `/ssd-500/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/pick_place/mdp/`
  - Grasp and placement functions

- **Classic Control:** `/ssd-500/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/classic/cartpole/mdp/`
  - Cartpole balancing rewards

## Design Pattern
Each task MDP:
1. Imports core MDP functions
2. Adds domain-specific custom functions
3. Extends generic functions with task logic

This enables **modular composition** of RL environments while allowing task-specific customization.