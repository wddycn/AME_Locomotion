"""Actuator, external-force and scan randomization for XLL training."""

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.noise import AdditiveUniformNoiseCfg


def elevation_height_noise(data: torch.Tensor, cfg: AdditiveUniformNoiseCfg) -> torch.Tensor:
    """Apply uniform height noise to the Z coordinate of each AME XYZ sample."""
    output = data.clone()
    height = output[..., 2::3]
    height.add_(torch.empty_like(height).uniform_(cfg.n_min, cfg.n_max))
    return output


def randomize_actuator_group_parameters(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    armature: list[tuple[float, float]],
    friction: list[tuple[float, float]],
    viscous_friction: list[tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Randomize identified actuator parameters independently per joint."""
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=asset.device)

    joint_ids = asset_cfg.joint_ids
    num_joints = asset.num_joints if isinstance(joint_ids, slice) else len(joint_ids)

    def sample(value_range: list[tuple[float, float]]) -> torch.Tensor:
        bounds = torch.as_tensor(value_range, dtype=torch.float32, device=asset.device)
        if bounds.shape != (num_joints, 2):
            raise ValueError("Expected one actuator parameter range per selected joint")
        return bounds[:, 0] + torch.rand((len(env_ids), num_joints), device=asset.device) * (
            bounds[:, 1] - bounds[:, 0]
        )

    armature_values = sample(armature)
    friction_values = sample(friction)
    viscous_friction_values = sample(viscous_friction)
    asset.write_joint_armature_to_sim(armature_values, joint_ids=joint_ids, env_ids=env_ids)
    asset.write_joint_friction_coefficient_to_sim(
        friction_values,
        joint_dynamic_friction_coeff=friction_values,
        joint_viscous_friction_coeff=viscous_friction_values,
        joint_ids=joint_ids,
        env_ids=env_ids,
    )


def apply_periodic_external_force_torque(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    period_step: int,
    force_range: tuple[float, float],
    torque_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Apply a random persistent wrench every ``period_step`` event calls."""
    if not hasattr(env, "external_force_call_count") or env.external_force_call_count is None:
        env.external_force_call_count = 0

    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    num_bodies = len(asset_cfg.body_ids) if isinstance(asset_cfg.body_ids, list) else asset.num_bodies
    shape = (len(env_ids), num_bodies, 3)
    if env.external_force_call_count % period_step == 0:
        forces = math_utils.sample_uniform(*force_range, shape, asset.device)
        torques = math_utils.sample_uniform(*torque_range, shape, asset.device)
    else:
        forces = torch.zeros(shape, device=asset.device)
        torques = torch.zeros(shape, device=asset.device)

    asset.permanent_wrench_composer.set_forces_and_torques(
        forces=forces,
        torques=torques,
        env_ids=env_ids,
        body_ids=asset_cfg.body_ids,
    )
    env.external_force_call_count += 1
