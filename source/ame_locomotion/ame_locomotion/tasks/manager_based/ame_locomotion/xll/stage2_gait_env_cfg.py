"""Stage2-only gait rehearsal, isolated from downstream obstacle tasks."""
from copy import deepcopy
from isaaclab.utils import configclass
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from ame_locomotion.tasks.manager_based.ame_locomotion.terrains.terrain_cfg import ROUGH_TERRAINS_CFG
from .velocity_env_cfg_xll import XLLAMEStage2EnvCfg, XLLAMEStage2PlayEnvCfg
from .stage1_gait import Stage1GaitVelocityCommand, stage1_gait_curriculum


def add_stage2_gait_ground(cfg, playback=False):
    terrain = cfg.scene.terrain.terrain_generator
    # Preserve the original 20 obstacle columns and append three gait columns.
    for term in terrain.sub_terrains.values():
        term.proportion *= 20.0 / 23.0
    rough = deepcopy(ROUGH_TERRAINS_CFG.sub_terrains['random_rough'])
    rough.proportion = 3.0 / 23.0
    terrain.sub_terrains['random_rough'] = rough
    terrain.num_cols = 23
    # Deterministic column families are required by terrain-specific commands.
    terrain.curriculum = True
    cfg.commands.base_velocity.class_type = Stage1GaitVelocityCommand
    cfg.curriculum.terrain_levels = None if playback else CurrTerm(func=stage1_gait_curriculum)


@configclass
class XLLAMEStage2GaitEnvCfg(XLLAMEStage2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        add_stage2_gait_ground(self)


@configclass
class XLLAMEStage2GaitPlayEnvCfg(XLLAMEStage2PlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        add_stage2_gait_ground(self, playback=True)
