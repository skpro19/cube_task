# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.envs.mdp import JointPositionActionCfg, BinaryJointPositionActionCfg, UniformPoseCommandCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg, CollisionPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

from . import mdp

##
# Pre-defined configs
##
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG  # isort: skip


##
# Scene definition
##


@configclass
class CubeTaskSceneCfg(InteractiveSceneCfg):
    """Configuration for the cube task scene with a robot and a cube object.
    This is the abstract base implementation, the exact scene is defined in the derived classes
    which need to set the target object, robot and end-effector frames
    """

    # Franka Panda robot
    robot = FRANKA_PANDA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # end-effector sensor: will be populated by agent env cfg
    # ee_frame: FrameTransformerCfg = MISSING

    # Cube as target object
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, 0.0, 0.055], rot=[1, 0, 0, 0]),
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
            scale=(0.8, 0.8, 0.8),
            rigid_props=RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
                disable_gravity=False,
            ),
        ),
    )

    # Table
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.6, 0, 0], rot=[0.707, 0, 0, 0.707]),
        spawn=UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"),
    )


    # plane
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, -1.05]),
        spawn=GroundPlaneCfg(),
    )

    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )

    # goal_marker = RigidObjectCfg(
    #     prim_path="{ENV_REGEX_NS}/GoalMarker",
    #     spawn=sim_utils.SphereCfg(
    #         radius=0.02,
    #         rigid_props=RigidBodyPropertiesCfg(
    #             kinematic_enabled=True,
    #         ),
    #         collision_props=CollisionPropertiesCfg(
    #             collision_enabled=False,
    #         ),
    #         visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
    #     ),
    #     debug_vis=True,
    #     # init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 1.0)),
    #     init_state=RigidObjectCfg.InitialStateCfg(pos=[0.8, 0.1, 0.02])
    # )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    # Franka arm action
    arm_action = JointPositionActionCfg(
        asset_name="robot", 
        joint_names=["panda_joint.*"], 
        scale=1.0,
        debug_vis=True,
        use_default_offset=True,

    )
    # Franka gripper action
    gripper_action = BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_finger.*"],
        open_command_expr={"panda_finger_.*": 0.04},
        close_command_expr={"panda_finger_.*": 0.0},
        debug_vis=True,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot")})
        cube_pos = ObsTerm(func=mdp.object_position_in_robot_root_frame, params={"object_cfg": SceneEntityCfg("cube")})
        # goal_marker_pos = ObsTerm(func=mdp.object_position_in_robot_root_frame, params={"object_cfg": SceneEntityCfg("goal_marker")})
        action = ObsTerm(func=mdp.last_action)

        
        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_cube_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("cube"),
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.1, 0.1),
            "velocity_range": (0, 0),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
   


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # reward for ee moving closer to the cube (linear)
    ee_cube_distance_linear = RewTerm(
        func=mdp.ee_cube_distance_reward_linear,
        weight=0.1,
        params={
            "robot_cfg": SceneEntityCfg(name="robot", body_names=["panda_hand"]),
            "cube_cfg": SceneEntityCfg(name="cube")
        }
    )

    # reward for ee moving closer to the cube (tanh-based fine-grained)
    ee_cube_distance_tanh = RewTerm(    
        func=mdp.ee_cube_distance_reward_tanh,
        weight=0.2,
        params={
            "std": 0.2,
            "robot_cfg": SceneEntityCfg(name="robot", body_names=["panda_hand"]),
            "cube_cfg": SceneEntityCfg(name="cube")
        }
    )

    # reward for ee reaching near the cube
    ee_near_cube = RewTerm(
        func=mdp.ee_near_cube_reward,
        weight=10.0,
        params={
            "distance_threshold": 0.10,
            "robot_cfg": SceneEntityCfg(name="robot", body_names=["panda_hand"]),
            "cube_cfg": SceneEntityCfg(name="cube")
        }
    )

   
    # regularization terms
    action_rate_l2 = RewTerm(
        func=mdp.action_rate_l2,
        weight=-0.001,
    )

    joint_vel_l2 = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.001,
        params={"asset_cfg": SceneEntityCfg("robot")}
    )

    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-0.001,
        params={"asset_cfg": SceneEntityCfg("robot")}
    )

    # terminal rewards
  


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Time out
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    
    # (2) Task success - terminate when cube reaches goal
    # task_success = DoneTerm(
    #     func=mdp.task_success,
    #     params={
    #         "distance_threshold": 0.05,
    #         "cube_cfg": SceneEntityCfg("cube"),
    #         # "goal_cfg": SceneEntityCfg("goal_marker")
    #     }
    # )

    # (3) End-effector near cube
    ee_near_cube = DoneTerm(
        func=mdp.ee_near_cube,
        params={
            "distance_threshold": 0.10,
            "robot_cfg": SceneEntityCfg(name="robot", body_names=["panda_hand"]),
            "cube_cfg": SceneEntityCfg(name="cube")
        }
    )

    # (4) Robot base to cube distance out of range
    # COMMENTED OUT: This termination was preventing successful grasping
    # by terminating episodes when cube got within 0.4 of robot base
    # base_cube_distance_out_of_range = DoneTerm(
    #     func=mdp.base_cube_distance_out_of_range,
    #     params={
    #         "min_distance": 0.1,  # Reduced from 0.4 to allow closer grasping
    #         "max_distance": 0.7,
    #         "robot_cfg": SceneEntityCfg(name="robot"),
    #         "cube_cfg": SceneEntityCfg(name="cube")
    #     }
    # )

    # # (5) Joint position limits
    # joint_pos_out_of_limit = DoneTerm(
    #     func=mdp.joint_pos_out_of_limit,
    #     params={"asset_cfg": SceneEntityCfg("robot")}
    # )


##
# Curriculum configuration
##


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    # Curriculum for tightening ee_near_cube reward threshold
    ee_near_cube_reward_threshold = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.ee_near_cube.params.distance_threshold",
            "modify_fn": mdp.linear_decay_curriculum,
            "modify_params": {
                "initial_value": 0.10,
                "final_value": 0.02,
                "num_steps": 10*100*100*100,
            }
        }
    )

    # Curriculum for tightening ee_near_cube termination threshold
    ee_near_cube_termination_threshold = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "terminations.ee_near_cube.params.distance_threshold",
            "modify_fn": mdp.linear_decay_curriculum,
            "modify_params": {
                "initial_value": 0.10,
                "final_value": 0.02,
                "num_steps": 10*100*100*100,
            }
        }
    )


##
# Environment configuration
##


@configclass
class CubeTaskEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: CubeTaskSceneCfg = CubeTaskSceneCfg(num_envs=4096, env_spacing=4.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    # commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.episode_length_s = 10
        # viewer settings
        self.viewer.eye = (8.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation

        self.sim.physx.bounce_threshold_velocity = 0.2
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625