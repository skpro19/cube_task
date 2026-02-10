- add bin asset
+ add target marker
+ add `ObservationCfg` terms
- add `RewardsCfg` terms
- add redundant observations
    * end-effector pose
    * ee-object distance
    * gripper state etc
+ actioncfg scale
- add grasp-specific reward
- add noise terms in `PolicyCfg`
+ fix terminal reward issue
- cache isaaclab assets
- add termination for hitting joint_pos_limits
- cube fall penalty

- stages
    + curriculum learning + reach cube`
    * reach and stay near cube
    * lift cube
    * lift and hold cube 
