"""Joint Stage-2 fine-tuning on Stage-3 stakes and random tire fields."""

from copy import deepcopy

import torch
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
from isaaclab.terrains import MeshRailsTerrainCfg
from isaaclab.envs.mdp.commands import UniformVelocityCommand

from ame_locomotion.tasks.manager_based.ame_locomotion import mdp
from ame_locomotion.tasks.manager_based.ame_locomotion.terrains.stage3_terrain_cfg import STAGE3_STAKES_TERRAINS_CFG
from . import stage3, tire_task
from ame_locomotion.tasks.manager_based.ame_locomotion.terrains.terrain_cfg import ROUGH_TERRAINS_CFG
from ame_locomotion.tasks.manager_based.ame_locomotion.terrains.stair_bridge_cfg import StairBridgeTerrainCfg
from ame_locomotion.tasks.manager_based.ame_locomotion.terrains.mixed_gaps_cfg import CurriculumGapTerrainCfg
from ame_locomotion.tasks.manager_based.ame_locomotion.terrains.log_bridge_cfg import LogBridgeTerrainCfg
from ame_locomotion.tasks.manager_based.ame_locomotion.terrains.tire_field_cfg import TireFieldTerrainCfg
from .velocity_env_cfg_xll import XLLAMETireArrayEnvCfg, XLLStage3RewardsCfg


def terrain_mask(env, name):
    """Match the generator's cumulative-proportion column assignment."""
    cfg = env.scene.terrain.cfg.terrain_generator
    total = sum(term.proportion for term in cfg.sub_terrains.values())
    position = env.scene.terrain.terrain_types.float() / cfg.num_cols + 0.001
    lower = 0.0
    for key, term in cfg.sub_terrains.items():
        upper = lower + term.proportion / total
        if key == name:
            return (position >= lower) & (position < upper)
        lower = upper
    raise ValueError(f"Unknown terrain: {name}")


def tire_mask(env):
    return terrain_mask(env, "tires")


def stakes_mask(env):
    return terrain_mask(env, "stakes3") | bridge_mask(env) | stair_mask(env)


def bridge_mask(env):
    return terrain_mask(env, "log_bridge")


def rails_mask(env):
    return terrain_mask(env, "rails")


def gaps_mask(env):
    return terrain_mask(env, "hf_gaps")


def stair_mask(env):
    return terrain_mask(env, "stair_bridge")


class StakesTireVelocityCommand(UniformVelocityCommand):
    """Keep Stage3 commands on stakes, and slower forward commands on tires."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        tire_ids = ids[tire_mask(self._env)[ids]]
        self.vel_command_b[tire_ids, 0] = 0.3 + 0.4 * torch.rand(tire_ids.numel(), device=self.device)
        rough_ids = ids[terrain_mask(self._env, 'random_rough')[ids]]
        self.is_heading_env[rough_ids] = False
        self.vel_command_b[rough_ids, 0] = -1.0 + 2.5 * torch.rand(rough_ids.numel(), device=self.device)
        self.vel_command_b[rough_ids, 1] = -1.0 + 2.0 * torch.rand(rough_ids.numel(), device=self.device)
        self.vel_command_b[rough_ids, 2] = -1.0 + 2.0 * torch.rand(rough_ids.numel(), device=self.device)


class StakesTireStopVelocityCommand(StakesTireVelocityCommand):
    """Twenty percent of rough-ground command segments include a sudden stop."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if not hasattr(self, '_stop_delay'):
            self._stop_delay = torch.full((self.num_envs,), float('inf'), device=self.device)
            self._stop_hold = torch.zeros(self.num_envs, device=self.device)
        # Clear schedules on episode resets and ordinary command resampling.
        self._stop_delay[ids] = float('inf')
        rough_ids = ids[terrain_mask(self._env, 'random_rough')[ids]]
        selected = rough_ids[torch.rand(rough_ids.numel(), device=self.device) < 0.20]
        self.is_standing_env[selected] = False
        slow = selected[self.vel_command_b[selected, :2].norm(dim=1) < 0.3]
        self.vel_command_b[slow, 0] = 0.4
        self._stop_delay[selected] = 2.0 + 2.0 * torch.rand(selected.numel(), device=self.device)
        self._stop_hold[selected] = 2.0 + torch.rand(selected.numel(), device=self.device)

    def _update_command(self):
        super()._update_command()
        if not hasattr(self, '_stop_delay'):
            return
        self._stop_delay -= self._env.step_dt
        stopped = self._stop_delay <= 0.0
        self.vel_command_b[stopped] = 0.0
        finished = self._stop_delay <= -self._stop_hold
        # Sample the next motion command on the next manager update.
        self.time_left[finished] = 0.0
        self._stop_delay[finished] = float('inf')


def masked_tire_term(
    env, term_name: str, asset_cfg=None, sensor_cfg=None,
    contact_threshold: float = 1.0, tire_surface_height: float = 0.07,
    min_forward_speed: float = 0.20,
):
    # ManagerBase validates every signature parameter, including **kwargs.
    if term_name in ("tire_success", "outside_tire_lane"):
        result = getattr(tire_task, "tire_course_success" if term_name == "tire_success" else term_name)(env)
    else:
        params = dict(asset_cfg=asset_cfg, sensor_cfg=sensor_cfg,
                      contact_threshold=contact_threshold,
                      tire_surface_height=tire_surface_height)
        if term_name == "safe_tire_array_foot_contacts":
            params["min_forward_speed"] = min_forward_speed
        result = getattr(tire_task, term_name)(env, **params)
    return result * tire_mask(env)


def masked_pit_contact(
    env, sensor_cfg, asset_cfg, contact_threshold: float = 1.0,
    low_height: float = -0.1,
):
    return stage3.pit_foot_contact(
        env, sensor_cfg=sensor_cfg, asset_cfg=asset_cfg,
        contact_threshold=contact_threshold, low_height=low_height,
    ) * stakes_mask(env)


def mixed_terrain_levels(env, env_ids):
    """Keep Stage3 travel rules; require tire travel and clean support to advance."""
    terrain = env.scene.terrain
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    mask = tire_mask(env)
    stake_ids, tire_ids = ids[stakes_mask(env)[ids]], ids[mask[ids]]
    rail_ids = ids[(rails_mask(env) | gaps_mask(env))[ids]]
    if rail_ids.numel():
        mdp.terrain_levels_vel(env, rail_ids)
    if stake_ids.numel():
        mdp.terrain_levels_vel(env, stake_ids)
    if tire_ids.numel():
        robot = env.scene["robot"]
        distance = torch.norm(robot.data.root_pos_w[tire_ids, :2] - env.scene.env_origins[tire_ids, :2], dim=1)
        command = env.command_manager.get_command("base_velocity")[tire_ids, :2]
        progress = terrain.terrain_levels[tire_ids].float() / max(terrain.cfg.terrain_generator.num_rows - 1, 1)
        threshold = 0.15 - 0.10 * progress
        clean = torch.zeros_like(distance, dtype=torch.bool)
        if hasattr(env, "_field_steps"):
            steps = env._field_steps[tire_ids].clamp_min(1)
            clean = (env._field_surface_sum[tire_ids] / steps < threshold) & (env._field_steps[tire_ids] >= 20)
        move_up = (distance > 2.0) & clean
        move_down = (distance < command.norm(dim=1) * env.max_episode_length_s * 0.5) & ~move_up
        tire_stats = {
            "tires_distance": distance.mean(),
            "tires_upgrade_rate": move_up.float().mean(),
            "tires_contact_threshold": threshold.mean(),
        }
        if hasattr(env, "termination_manager"):
            tire_stats["tires_base_contact_rate"] = env.termination_manager.get_term("base_contact")[tire_ids].float().mean()
        terrain.update_env_origins(tire_ids, move_up, move_down)
    stats = {"mean": terrain.terrain_levels.float().mean()}
    if tire_ids.numel():
        stats.update(tire_stats)
    for label, selected in (("tires", mask), ("stakes", terrain_mask(env, "stakes3")), ("bridge", bridge_mask(env)), ("rails", rails_mask(env)), ("gaps", gaps_mask(env)), ("stair_bridge", stair_mask(env)), ("rough", terrain_mask(env, "random_rough"))):
        if selected.any():
            stats[label + "_level"] = terrain.terrain_levels[selected].float().mean()
            velocity = env.scene["robot"].data.root_lin_vel_b[selected, :2]
            command = env.command_manager.get_command("base_velocity")[selected, :2]
            stats[label + "_velocity_error"] = (velocity - command).norm(dim=1).mean()
    if hasattr(env, "_field_steps"):
        if tire_ids.numel():
            stats["tires_surface_contact_ratio"] = (env._field_surface_sum[tire_ids] / env._field_steps[tire_ids].clamp_min(1)).mean()
        env._field_steps[ids] = 0
        env._field_surface_sum[ids] = 0
    return stats


def field_foot_contacts(env, asset_cfg, sensor_cfg, ground: bool = False):
    """Score all contacting feet across the field, without a route window."""
    feet = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids]
    height = feet[..., 2] - env.scene.env_origins[:, 2:3]
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids]
    contact = forces.norm(dim=-1) > 1.0
    elevated = height > 0.04
    selected = contact & (~elevated if ground else elevated)
    score = selected.float().sum(dim=1) / contact.sum(dim=1).clamp_min(1)
    if not ground:
        if not hasattr(env, "_field_steps"):
            env._field_steps = torch.zeros(env.num_envs, device=env.device)
            env._field_surface_sum = torch.zeros(env.num_envs, device=env.device)
        # Count support only outside the guaranteed empty spawn disk.
        local_xy = feet[..., :2] - env.scene.env_origins[:, None, :2]
        clearance = env.scene.terrain.cfg.terrain_generator.sub_terrains["tires"].spawn_clearance
        in_field = local_xy.norm(dim=-1) >= clearance
        support = contact & in_field
        observed = support.any(dim=1) & tire_mask(env)
        field_ratio = (support & elevated).float().sum(dim=1) / support.sum(dim=1).clamp_min(1)
        env._field_steps += observed.float()
        env._field_surface_sum += field_ratio * observed
    if ground:
        # Ground support is rewarded only while following a nonzero command.
        command = env.command_manager.get_command("base_velocity")[:, :2]
        velocity = env.scene["robot"].data.root_lin_vel_b[:, :2]
        tracking = torch.exp(-((velocity - command) ** 2).sum(dim=1) / 0.16)
        moving = (velocity.norm(dim=1) / 0.2).clamp(0, 1)
        score = score * tracking * moving
    return score * tire_mask(env)


@configclass
class XLLAMEStakesTireEnvCfg(XLLAMETireArrayEnvCfg):
    """Equal terrain allocation, shared observations/actions and forward commands."""

    rewards: XLLStage3RewardsCfg = XLLStage3RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        terrain = self.scene.terrain.terrain_generator
        # One generator requires a shared tile size. Keep the stakes' original
        # 8 m length (travel curriculum) and enough room for the complete array.
        terrain.size = (8.0, 8.0)
        terrain.num_rows = 10
        # Exact 5:5:3:3:3 allocation without enlarging the collision mesh.
        terrain.num_cols = 25
        terrain.horizontal_scale = 0.05
        terrain.border_width = STAGE3_STAKES_TERRAINS_CFG.border_width
        self.scene.terrain.max_init_terrain_level = 1
        self.episode_length_s = 20.0
        tires = TireFieldTerrainCfg(proportion=0.5, dimension_levels=terrain.num_rows)
        stakes = deepcopy(STAGE3_STAKES_TERRAINS_CFG.sub_terrains['stakes3'])
        tires.proportion = stakes.proportion = 5.0 / 25
        bridge = LogBridgeTerrainCfg(
            proportion=3.0 / 25, border_width=stakes.border_width,
            horizontal_scale=stakes.horizontal_scale, vertical_scale=stakes.vertical_scale,
            slope_threshold=stakes.slope_threshold, platform_width=stakes.platform_width,
            holes_depth_range=(-1.2, -0.08), holes_depth_levels=terrain.num_rows,
        )
        stakes.holes_depth_levels = terrain.num_rows
        rails = MeshRailsTerrainCfg(
            proportion=3.0 / 25, rail_height_range=(0.05, 0.32),
            rail_thickness_range=(0.1, 0.1), platform_width=2.0,
        )
        gaps = CurriculumGapTerrainCfg(
            proportion=3.0 / 25, gap_width_range=(0.2, 0.6), platform_width=2.0,
            border_width=0.25, gap_depth=-1.2, gap_depth_range=(-1.2, -0.3),
            gap_depth_levels=terrain.num_rows, ground_width_range=(0.5, 0.5),
            ground_height_max=0.03,
        )
        stair = StairBridgeTerrainCfg(
            proportion=3.0 / 25, border_width=stakes.border_width,
            platform_width=stakes.platform_width, holes_depth_range=(-1.2, -0.08),
            holes_depth_levels=terrain.num_rows,
        )
        rough = deepcopy(ROUGH_TERRAINS_CFG.sub_terrains['random_rough'])
        rough.proportion = 3.0 / 25
        terrain.sub_terrains = {'tires': tires, 'stakes3': stakes, 'log_bridge': bridge, 'rails': rails, 'hf_gaps': gaps, 'stair_bridge': stair, 'random_rough': rough}
        self.curriculum.terrain_levels = CurrTerm(func=mixed_terrain_levels)
        self.rewards.pit_foot_contact.func = masked_pit_contact
        self.commands.base_velocity.class_type = StakesTireStopVelocityCommand
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_heading_envs = 1.0
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 1.5)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        for name, ground in (('safe_tire_array_foot_contacts', True),
                             ('tire_surface_foot_contacts', False)):
            term = getattr(self.rewards, name)
            term.func = field_foot_contacts
            term.params = {k: term.params[k] for k in ('asset_cfg', 'sensor_cfg')}
            term.params['ground'] = ground
        self.rewards.tire_surface_foot_contacts.weight = -5.0
        self.rewards.tire_success = None
        self.rewards.outside_tire_lane = None
        self.terminations.tire_success = None
        self.terminations.outside_tire_lane = None



def distribute_playback_terrains(env, env_ids):
    """Assign one robot per tile, covering all rows and both terrain families."""
    terrain = env.scene.terrain
    rows, cols = terrain.terrain_origins.shape[:2]
    ids = torch.arange(env.num_envs, device=env.device)
    # Alternate families so small --num_envs values still show both types.
    width = cols // 7
    columns = (ids % 7) * width + (ids // 7) % width
    levels = (ids // cols) % rows
    terrain.terrain_types[:] = columns
    terrain.terrain_levels[:] = levels
    terrain.env_origins[:] = terrain.terrain_origins[levels, columns]


@configclass
class XLLAMEStakesTirePlayEnvCfg(XLLAMEStakesTireEnvCfg):
    """Display both terrain families without perturbations or curriculum."""

    enable_training_randomization: bool = False

    def __post_init__(self):
        super().__post_init__()
        # Three independent tiles per family per level: 10 * 5 * 3 robots.
        self.scene.num_envs = 210
        self.scene.terrain.terrain_generator.num_cols = 21
        self.events.distribute_playback = EventTerm(
            func=distribute_playback_terrains, mode="startup",
        )
        # Equal display allocation, independent of training proportions.
        for term in self.scene.terrain.terrain_generator.sub_terrains.values():
            term.proportion = 1.0 / 7
        # Generator curriculum determines column types; manager curriculum
        # remains disabled below, keeping playback levels fixed.
        self.scene.terrain.terrain_generator.curriculum = True
        self.scene.terrain.terrain_generator.seed = 42
        self.scene.terrain.max_init_terrain_level = 0
        self.curriculum.terrain_levels = None
        self.observations.policy.enable_corruption = False
        self.observations.policy.height_scan.params['noise'] = False
        for name in ('physics_material', 'add_base_mass', 'base_com',
                     'base_external_force_torque', 'push_robot'):
            setattr(self.events, name, None)
        self.events.reset_robot_joints.params['position_range'] = (1.0, 1.0)
        self.events.reset_robot_joints.params['velocity_range'] = (0.0, 0.0)
        self.commands.base_velocity.class_type = StakesTireStopVelocityCommand
        self.commands.base_velocity.ranges.lin_vel_x = (0.6, 0.6)
