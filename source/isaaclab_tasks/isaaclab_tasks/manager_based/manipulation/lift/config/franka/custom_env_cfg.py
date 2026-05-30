# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom Franka cube-lift environments for the eye-in-hand vision project.

This module defines an incremental progression toward a vision-based policy,
all built on top of the stock joint-position lift baseline so the manipulation
dynamics, rewards, and actions stay identical:

1. ``FrankaCubeLiftCustomEnvCfg``  - baseline + wrist (eye-in-hand) camera in the
   scene. Observations are unchanged, so behavior matches the stock baseline.
   Use this to verify the camera renders and training is unaffected.
2. ``FrankaCubeLiftCameraEnvCfg``  - adds the wrist-camera image *features* to the
   policy observations while KEEPING the privileged object pose. Use this to
   verify the vision pipeline trains before removing the privileged signal.
3. ``FrankaCubeLiftVisionEnvCfg``  - removes the privileged object pose, so the
   policy must rely on proprioception + the wrist camera (the Phase 2 goal).

Image features are extracted with a frozen pre-trained encoder (ResNet18) via
``mdp.image_features``. This produces a flat feature vector that concatenates
with proprioception, so the existing MLP-based PPO config works without changes.

Note: any camera-based task must be launched with the ``--enable_cameras`` flag.
"""

import isaaclab.sim as sim_utils
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.manipulation.lift import mdp

from .joint_pos_env_cfg import FrankaCubeLiftEnvCfg


##
# Observation configurations
##


@configclass
class CameraObservationsCfg:
    """Observations with proprioception, privileged object pose, AND wrist-camera features.

    This is the intermediate step: the policy still receives the true object
    position, but the wrist-camera features are added so the vision pipeline can
    be validated before the privileged signal is removed.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        object_position = ObsTerm(func=mdp.object_position_in_robot_root_frame)
        target_object_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
        actions = ObsTerm(func=mdp.last_action)
        wrist_cam = ObsTerm(
            func=mdp.image_features,
            params={"sensor_cfg": SceneEntityCfg("wrist_cam"), "data_type": "rgb", "model_name": "resnet18"},
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class VisionObservationsCfg:
    """Vision-based observations: proprioception + wrist-camera features only.

    The privileged ``object_position`` term is intentionally removed so the
    policy must infer the object location from the wrist camera (Phase 2 goal).
    The goal pose command is kept since it is part of the task specification,
    not privileged perception.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        target_object_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
        actions = ObsTerm(func=mdp.last_action)
        wrist_cam = ObsTerm(
            func=mdp.image_features,
            params={"sensor_cfg": SceneEntityCfg("wrist_cam"), "data_type": "rgb", "model_name": "resnet18"},
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


##
# Environment configurations
##


@configclass
class FrankaCubeLiftCustomEnvCfg(FrankaCubeLiftEnvCfg):
    """Baseline custom variant with an eye-in-hand camera (observations unchanged).

    Manipulation behavior matches the stock baseline. A wrist camera is mounted
    on ``panda_hand`` and added to the scene, but it is not yet wired into the
    policy observations.
    """

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Eye-in-hand camera mounted on the Franka wrist (panda_hand).
        # Pose offset follows the Isaac Lab Franka stack visuomotor reference.
        self.scene.wrist_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_hand/wrist_cam",
            update_period=0.0,
            height=120,
            width=160,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 2.0)
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(0.13, 0.0, -0.15), rot=(-0.70614, 0.03701, 0.03701, -0.70614), convention="ros"
            ),
        )

        # Camera rendering quality/stability settings.
        self.num_rerenders_on_reset = 3


@configclass
class FrankaCubeLiftCameraEnvCfg(FrankaCubeLiftCustomEnvCfg):
    """Custom variant that adds wrist-camera features while keeping privileged obs."""

    observations: CameraObservationsCfg = CameraObservationsCfg()


@configclass
class FrankaCubeLiftVisionEnvCfg(FrankaCubeLiftCustomEnvCfg):
    """Vision-based variant: proprioception + wrist camera, no privileged object pose."""

    observations: VisionObservationsCfg = VisionObservationsCfg()


##
# Play / evaluation variants
##


@configclass
class FrankaCubeLiftCustomEnvCfg_PLAY(FrankaCubeLiftCustomEnvCfg):
    """Play/eval variant of the baseline custom task."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class FrankaCubeLiftCameraEnvCfg_PLAY(FrankaCubeLiftCameraEnvCfg):
    """Play/eval variant of the camera + privileged task."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class FrankaCubeLiftVisionEnvCfg_PLAY(FrankaCubeLiftVisionEnvCfg):
    """Play/eval variant of the vision-only task."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
