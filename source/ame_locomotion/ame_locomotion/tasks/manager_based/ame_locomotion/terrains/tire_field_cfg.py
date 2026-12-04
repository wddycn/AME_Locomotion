"""Uniform-size tangent tire squares with a diameter/height curriculum."""
import numpy as np
import trimesh
from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass


def tire_dimensions(difficulty, cfg):
    level = min(max(int(difficulty * cfg.dimension_levels), 0), cfg.dimension_levels - 1)
    progress = level / max(cfg.dimension_levels - 1, 1)
    outer = cfg.outer_diameter_range[0] + progress * np.ptp(cfg.outer_diameter_range)
    inner = cfg.inner_diameter_range[1] - progress * np.ptp(cfg.inner_diameter_range)
    height = cfg.height_range[0] + progress * np.ptp(cfg.height_range)
    return outer, inner, height


def tire_field_terrain(difficulty, cfg):
    origin = np.array([cfg.size[0] / 2, cfg.size[1] / 2, 0.0])
    ground = trimesh.creation.box(extents=(*cfg.size, 0.1))
    ground.apply_translation((*origin[:2], -0.05))
    meshes = [ground]
    outer, inner, height = tire_dimensions(difficulty, cfg)
    ring = trimesh.creation.annulus(r_min=inner/2, r_max=outer/2, height=height, sections=64)
    for x in np.arange(cfg.margin+outer/2, cfg.size[0]-cfg.margin-outer/2+1e-8, outer):
        for y in np.arange(cfg.margin+outer/2, cfg.size[1]-cfg.margin-outer/2+1e-8, outer):
            if np.linalg.norm(np.array([x,y])-origin[:2]) < cfg.spawn_clearance+outer/2:
                continue
            mesh = ring.copy()
            mesh.apply_translation((x,y,height/2))
            meshes.append(mesh)
    return meshes, origin


@configclass
class TireFieldTerrainCfg(SubTerrainBaseCfg):
    function = tire_field_terrain
    outer_diameter_range: tuple = (0.500, 0.600)
    inner_diameter_range: tuple = (0.300, 0.360)
    height_range: tuple = (0.090, 0.190)
    dimension_levels: int = 10
    margin: float = 0.55
    spawn_clearance: float = 1.0
