"""Stage2 concentric gaps with a separate pit-depth curriculum."""
import numpy as np
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass
from .loco_hf_terrains import concentric_gap_terrain
from .loco_hf_terrains_cfg import HfConcentricGapTerrainCfg


def curriculum_gap_height_field(difficulty, cfg):
    # Reuse the raw Stage2 layout. Its implementation fixes the pit to -2 m;
    # replace only those samples, preserving the platform and ground noise.
    field = concentric_gap_terrain.__wrapped__(difficulty, cfg)
    pit = field == -int(2.0 / cfg.vertical_scale)
    level = min(int(difficulty * cfg.gap_depth_levels), cfg.gap_depth_levels - 1)
    first, last = cfg.gap_depth_range
    depth = first + (last - first) * level / max(cfg.gap_depth_levels - 1, 1)
    field[pit] = round(depth / cfg.vertical_scale)
    return field


@height_field_to_mesh
def curriculum_gap_terrain(difficulty, cfg):
    return curriculum_gap_height_field(difficulty, cfg)


@configclass
class CurriculumGapTerrainCfg(HfConcentricGapTerrainCfg):
    function = curriculum_gap_terrain
    gap_depth_range: tuple = (-1.2, -0.3)
    gap_depth_levels: int = 10
