# Livestreaming Commands
This file is meant to be a  template for running scripts in headless / livestreaming mode. 
The `zero_agent.py` file can be replaced with any other relevant script, say `train.py` or `play.py`


## headless with livestreaming
```bash
source /ssd-500/IsaacLab/env_isaaclab/bin/activate && cd /ssd-500/isaaclab_projects/reach_task && \
export PUBLIC_IP=3.215.196.56 && \
python scripts/rl_games/zero_agent.py --task Template-Reach-Task-v0 --num_envs 1 --livestream 1
```


# headless only 
```bash
source /ssd-500/IsaacLab/env_isaaclab/bin/activate && cd /ssd-500/isaaclab_projects/reach_task && \
export PUBLIC_IP=3.215.196.56 && \
python scripts/zero_agent.py --task Template-Reach-Task-v0 --num_envs 10 --headless
```