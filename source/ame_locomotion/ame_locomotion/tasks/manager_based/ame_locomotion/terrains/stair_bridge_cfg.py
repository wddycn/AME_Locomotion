"""Four stair bridges: three rises, a summit platform, three descents."""
import numpy as np
import trimesh
from isaaclab.utils import configclass
from .log_bridge_cfg import LogBridgeTerrainCfg


def stair_bridge_terrain(difficulty, cfg):
    width = np.random.uniform(*cfg.bridge_width_range)
    rise = np.random.uniform(*cfg.step_height_range)
    tread = np.random.uniform(*cfg.step_depth_range)
    sx, sy = cfg.size
    p, landing = cfg.platform_width, cfg.summit_length
    level = min(int(difficulty * cfg.holes_depth_levels), cfg.holes_depth_levels - 1)
    first, last = cfg.holes_depth_range
    pit = first + (last-first)*level/max(cfg.holes_depth_levels-1, 1)
    end = 6*tread + landing
    if end > min(sx,sy)/2-p/2-cfg.border_width:
        raise ValueError('Stair bridge does not fit between spawn platform and border')
    offsets = [0, tread, 2*tread, 3*tread, 3*tread+landing,
               4*tread+landing, 5*tread+landing, end]
    def coordinates(size):
        values = [0., cfg.border_width, size-cfg.border_width, size,
                  size/2-width/2, size/2+width/2]
        for sign in (-1,1):
            values.extend(size/2+sign*(p/2+v) for v in offsets)
        return sorted(set(values))
    xs,ys=coordinates(sx),coordinates(sy)
    heights=np.full((len(xs)-1,len(ys)-1),pit)
    def route_height(distance):
        if distance < tread: return rise
        if distance < 2*tread: return 2*rise
        if distance < 3*tread+landing: return 3*rise
        if distance < 4*tread+landing: return 2*rise
        if distance < 5*tread+landing: return rise
        return 0.
    for i in range(len(xs)-1):
        for j in range(len(ys)-1):
            x,y=(xs[i]+xs[i+1])/2,(ys[j]+ys[j+1])/2
            dx,dy=abs(x-sx/2),abs(y-sy/2)
            if x<cfg.border_width or x>sx-cfg.border_width or y<cfg.border_width or y>sy-cfg.border_width:
                heights[i,j]=0
            elif dx<p/2 and dy<p/2: heights[i,j]=0
            elif dy<width/2: heights[i,j]=route_height(dx-p/2)
            elif dx<width/2: heights[i,j]=route_height(dy-p/2)
    vertices,faces=[],[]
    bottom=pit-.1
    zlevels=sorted(set([bottom]+heights.flatten().tolist()))
    def quad(points):
        k=len(vertices);vertices.extend(points);faces.extend([(k,k+1,k+2),(k,k+2,k+3)])
    nx,ny=heights.shape
    for i in range(nx):
        for j in range(ny):
            corners=[(xs[i],ys[j]),(xs[i+1],ys[j]),(xs[i+1],ys[j+1]),(xs[i],ys[j+1])]
            top=heights[i,j]
            quad([(*v,top) for v in corners]);quad([(*v,bottom) for v in reversed(corners)])
            for edge,(di,dj) in enumerate(((0,-1),(1,0),(0,1),(-1,0))):
                ni,nj=i+di,j+dj
                neighbor=heights[ni,nj] if 0<=ni<nx and 0<=nj<ny else bottom
                if top<=neighbor: continue
                a,b=corners[edge],corners[(edge+1)%4]
                zs=[v for v in zlevels if neighbor<=v<=top]
                for lo,hi in zip(zs,zs[1:]): quad([(*a,lo),(*b,lo),(*b,hi),(*a,hi)])
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=True)
    mesh.fix_normals()
    return [mesh],np.array([sx/2,sy/2,0.])


@configclass
class StairBridgeTerrainCfg(LogBridgeTerrainCfg):
    function = stair_bridge_terrain
    bridge_width_range: tuple = (0.780, 0.820)
    step_height_range: tuple = (0.100, 0.140)
    step_depth_range: tuple = (0.300, 0.340)
    summit_length: float = 0.5
