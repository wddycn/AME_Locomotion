"""Central platform with four continuous narrow bridges over Stage3 pits."""
import numpy as np
import trimesh
from isaaclab.terrains.height_field import HfTerrainBaseCfg
from isaaclab.utils import configclass


def log_bridge_terrain(difficulty, cfg):
    """Use exact mesh dimensions, avoiding 50 mm height-field quantization."""
    level = min(int(difficulty * cfg.holes_depth_levels), cfg.holes_depth_levels - 1)
    low, high = cfg.holes_depth_range
    depth = low + (high - low) * level / max(cfg.holes_depth_levels - 1, 1)
    width = np.random.uniform(*cfg.bridge_width_range)
    sx, sy = cfg.size
    platform = cfg.platform_width
    border = cfg.border_width
    if not 0 < border < min(sx, sy) / 2:
        raise ValueError("Bridge border_width must fit inside the tile.")
    # Partition at every feature edge so platform, bridge and border share
    # vertices. No overlapping boxes or coplanar internal collision faces.
    xs = sorted(set([0., border, sx/2-platform/2, sx/2-width/2,
                     sx/2+width/2, sx/2+platform/2, sx-border, sx]))
    ys = sorted(set([0., border, sy/2-platform/2, sy/2-width/2,
                     sy/2+width/2, sy/2+platform/2, sy-border, sy]))
    nx, ny = len(xs)-1, len(ys)-1
    raised = np.zeros((nx, ny), dtype=bool)
    for i in range(nx):
        for j in range(ny):
            x, y = (xs[i]+xs[i+1])/2, (ys[j]+ys[j+1])/2
            raised[i,j] = (x < border or x > sx-border or y < border or y > sy-border
                           or abs(x-sx/2) < width/2 or abs(y-sy/2) < width/2
                           or (abs(x-sx/2) < platform/2 and abs(y-sy/2) < platform/2))
    vertices, faces = [], []

    def quad(points):
        start = len(vertices)
        vertices.extend(points)
        faces.extend([(start, start+1, start+2), (start, start+2, start+3)])

    bottom = depth - 0.1
    for i in range(nx):
        for j in range(ny):
            x0, x1, y0, y1 = xs[i], xs[i+1], ys[j], ys[j+1]
            z = 0.0 if raised[i,j] else depth
            corners = [(x0,y0), (x1,y0), (x1,y1), (x0,y1)]
            quad([(x,y,z) for x,y in corners])
            quad([(x,y,bottom) for x,y in reversed(corners)])
            for edge, (di,dj) in enumerate(((0,-1),(1,0),(0,1),(-1,0))):
                ni,nj = i+di,j+dj
                outside = not (0 <= ni < nx and 0 <= nj < ny)
                a, b = corners[edge], corners[(edge+1)%4]
                if outside:
                    quad([(*a,bottom), (*b,bottom), (*b,depth), (*a,depth)])
                if raised[i,j] and (outside or not raised[ni,nj]):
                    quad([(*a,depth), (*b,depth), (*b,0.0), (*a,0.0)])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    mesh.fix_normals()
    return [mesh], np.array([sx / 2, sy / 2, 0.0])



@configclass
class LogBridgeTerrainCfg(HfTerrainBaseCfg):
    function = log_bridge_terrain
    bridge_width_range: tuple = (0.350, 0.420)
    platform_width: float = 2.0
    holes_depth_range: tuple = (-1.2, -0.08)
    holes_depth_levels: int = 10
