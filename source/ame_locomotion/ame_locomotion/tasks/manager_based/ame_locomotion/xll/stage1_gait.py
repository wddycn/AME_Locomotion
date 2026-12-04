"""Stage1 rough-ground rehearsal without changing obstacle commands."""
import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from ame_locomotion.tasks.manager_based.ame_locomotion import mdp


def rough_gait_mask(env):
    cfg = env.scene.terrain.cfg.terrain_generator
    position = env.scene.terrain.terrain_types.float() / cfg.num_cols + .001
    total = sum(term.proportion for term in cfg.sub_terrains.values())
    lower = 0.
    for name, term in cfg.sub_terrains.items():
        upper = lower + term.proportion / total
        if name == 'random_rough':
            return (position >= lower) & (position < upper)
        lower = upper
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)


class Stage1GaitVelocityCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        ids = ids[rough_gait_mask(self._env)[ids]]
        self.is_heading_env[ids] = False
        # General-motion ranges; lateral range expanded for Stage1 rehearsal.
        self.vel_command_b[ids, 0] = -1.0 + 2.5 * torch.rand(ids.numel(), device=self.device)
        self.vel_command_b[ids, 1] = -1.0 + 2.0 * torch.rand(ids.numel(), device=self.device)
        self.vel_command_b[ids, 2] = -1.0 + 2.0 * torch.rand(ids.numel(), device=self.device)


def stage1_gait_curriculum(env, env_ids):
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    rough = rough_gait_mask(env)
    obstacle_ids = ids[~rough[ids]]
    if obstacle_ids.numel():
        mdp.terrain_levels_vel(env, obstacle_ids)
    # Rehearsal ground keeps its initial noise level: displacement is not
    # a suitable curriculum for valid turning and sideways commands.
    return env.scene.terrain.terrain_levels.float().mean()
