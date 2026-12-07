#!/usr/bin/env python3
"""PRE-95 irregular whole-plan UFAD scenes; no repeated 25-target modules.

Usage: python3 simulation/irregular_ufad/generate.py --scale 100 --type mixed --seed 1
Use --all to build five distinct evaluation footprints at 25/50/100 targets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections import deque
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CONFIG = ROOT / "config/irregular_ufad"
OUTPUT = HERE / "generated"
BASE_ASSETS = ROOT / "simulation/scaled_ufad/assets"
TEMPLATE = ROOT / "simulation/reference/scene_apartment.xml"
CELL = 0.6
RES = 0.02
OFFSET = (-0.3, -0.3)
HEIGHT = 0.4
WALL = 0.06
OPEN = 0.05
TYPES = ("open", "central", "dispersed", "bent", "mixed")
SIZES = {25: (16, 13), 50: (25, 17), 100: (36, 27)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def mapped(x, y):
    return (round(x + OFFSET[0], 5), round(y + OFFSET[1], 5))


def fmt(values):
    return " ".join(f"{v:.6f}".rstrip("0").rstrip(".") if v else "0" for v in values)


def rect_geom(body, name, bounds, z0, z1, *, material=None, rgba=None, collision=True, occluders=None):
    x0, y0, x1, y1 = bounds
    attrs = {"name": name, "type": "box", "pos": fmt(((x0+x1)/2, (y0+y1)/2, (z0+z1)/2)),
             "size": fmt(((x1-x0)/2, (y1-y0)/2, (z1-z0)/2)),
             "group": "0" if collision else "1", "contype": "1" if collision else "0",
             "conaffinity": "1" if collision else "0"}
    if material:
        attrs["material"] = material
    if rgba:
        attrs["rgba"] = rgba
    ET.SubElement(body, "geom", attrs)
    if occluders is not None and collision and z1 > 0.05:
        occluders.append({"id": name, "min": [x0, y0, z0], "max": [x1, y1, z1]})


def shape_cells(scale, kind, seed):
    """A single connected footprint generated from one global shape grammar."""
    nx, ny = SIZES[scale]
    rng = np.random.default_rng(seed * 1009 + scale * 17 + TYPES.index(kind))
    cells = set()
    for i in range(nx):
        for j in range(ny):
            keep = True
            if kind == "open":
                keep = not (i > int(nx*.77) and j > int(ny*.79))
            elif kind == "central":
                keep = not (i < int(nx*.14) and j > int(ny*.76))
            elif kind == "dispersed":
                keep = not ((i > int(nx*.83) and j > int(ny*.72)) or
                            (i < int(nx*.13) and j > int(ny*.64)))
            elif kind == "bent":
                keep = j < int(ny*.57) or i > int(nx*.48)
                keep &= not (i > int(nx*.85) and j < int(ny*.19))
            else:
                keep = not ((i > int(nx*.75) and j > int(ny*.78)) or
                            (i < int(nx*.24) and j > int(ny*.67)) or
                            (i > int(nx*.88) and j < int(ny*.21)))
            if keep:
                cells.add((i, j))
    # Seed-dependent boundary edits, always connected to a retained neighbour.
    for _ in range(max(2, nx // 7)):
        i = int(rng.integers(2, nx-2))
        for j in (0, ny-1):
            if (i, j) in cells and (i-1, j) in cells and (i+1, j) in cells:
                if rng.random() < .5:
                    cells.remove((i, j))
                break
    return cells, (nx, ny)


def core_rectangles(cells, size, kind, seed):
    nx, ny = size
    rng = np.random.default_rng(seed * 7919 + TYPES.index(kind)*101 + nx)
    counts={25:{"open":1,"central":1,"dispersed":2,"bent":1,"mixed":2},
            50:{"open":2,"central":2,"dispersed":3,"bent":2,"mixed":3},
            100:{"open":2,"central":4,"dispersed":5,"bent":4,"mixed":6}}
    count=counts[{(16,13):25,(25,17):50,(36,27):100}[size]][kind]
    cores = []
    anchors = [(0.35, .52), (.66, .53), (.48, .29), (.73, .77)]
    if kind == "central":
        anchors[0] = (.49, .48)
    for k in range(count):
        ax, ay = anchors[(k + seed) % len(anchors)] if kind != "central" or k else anchors[0]
        w = 3 + (k + seed) % 2
        h = 2 + (k + seed // 2) % 2
        found = None
        for _ in range(120):
            cx = int(round(ax * nx + rng.integers(-2, 3)))
            cy = int(round(ay * ny + rng.integers(-2, 3)))
            x0, y0 = cx-w//2, cy-h//2
            r = (x0, y0, x0+w, y0+h)
            rim = {(i,j) for i in range(x0-2,x0+w+2) for j in range(y0-2,y0+h+2)}
            if min(x0,y0) < 3 or x0+w > nx-3 or y0+h > ny-3:
                continue
            if not rim.issubset(cells):
                continue
            if any(not (r[2]+3 < c[0] or c[2]+3 < r[0] or r[3]+3 < c[1] or c[3]+3 < r[1]) for c in cores):
                continue
            found = r
            break
        if found is None:
            options=[(i,j,i+w,j+h) for i in range(3,nx-w-2) for j in range(3,ny-h-2)]
            rng.shuffle(options)
            for r in options:
                x0,y0,x1,y1=r
                rim={(i,j) for i in range(x0-2,x1+2) for j in range(y0-2,y1+2)}
                if not rim.issubset(cells): continue
                if any(not (r[2]+3 < c[0] or c[2]+3 < r[0] or r[3]+3 < c[1] or c[3]+3 < r[1]) for c in cores): continue
                found=r
                break
        if found:
            cores.append(found)
    if not cores:
        # Keep a real service boundary even in the smallest L-shaped layout.
        for x0 in range(3,nx-5):
            for y0 in range(3,ny-4):
                r=(x0,y0,x0+3,y0+2)
                rim={(i,j) for i in range(x0-2,x0+5) for j in range(y0-2,y0+4)}
                if rim.issubset(cells):
                    cores.append(r)
                    break
            if cores:
                break
    return cores


def edges(cells):
    result = []
    for i,j in sorted(cells):
        for side,ni,nj in (("west",i-1,j),("east",i+1,j),("south",i,j-1),("north",i,j+1)):
            if (ni,nj) not in cells:
                result.append((f"outer_{i}_{j}_{side}",side,i,j))
    return result


def edge_spec(edge):
    name,side,i,j = edge
    if side == "west":
        return i*CELL,j*CELL,(j+1)*CELL,(1,0)
    if side == "east":
        return (i+1)*CELL,j*CELL,(j+1)*CELL,(-1,0)
    if side == "south":
        return j*CELL,i*CELL,(i+1)*CELL,(0,1)
    return (j+1)*CELL,i*CELL,(i+1)*CELL,(0,-1)


def core_edges(cores):
    out=[]
    for k,(x0,y0,x1,y1) in enumerate(cores):
        for side in ("west","east","south","north"):
            if side in ("west","east"):
                fixed=(x0 if side=="west" else x1)*CELL
                for j in range(y0,y1):
                    out.append((f"core{k}_{side}_{j}",side,fixed,j*CELL,(j+1)*CELL,(-1,0) if side=="west" else (1,0)))
            else:
                fixed=(y0 if side=="south" else y1)*CELL
                for i in range(x0,x1):
                    out.append((f"core{k}_{side}_{i}",side,fixed,i*CELL,(i+1)*CELL,(0,-1) if side=="south" else (0,1)))
    return out


def build_geometry(scale, kind, seed):
    cells,size=shape_cells(scale,kind,seed)
    cores=core_rectangles(cells,size,kind,seed)
    blocked={(i,j) for x0,y0,x1,y1 in cores for i in range(x0,x1) for j in range(y0,y1)}
    free=cells-blocked
    outer=[]
    for edge in edges(cells):
        fixed,lo,hi,normal=edge_spec(edge)
        outer.append((edge[0],edge[1],fixed,lo,hi,normal))
    all_edges=outer+core_edges(cores)
    return cells,free,cores,outer,all_edges,size


def occupancy(cells,free,cores,all_edges):
    nx=max(i for i,_ in cells)+1
    ny=max(j for _,j in cells)+1
    origin=(OFFSET[0]-.25,OFFSET[1]-.25)
    width=math.ceil((nx*CELL+.5)/RES)
    height=math.ceil((ny*CELL+.5)/RES)
    grid=np.ones((height,width),dtype=bool)
    def block(x0,y0,x1,y1,value=True):
        c0=max(0,int(math.floor((x0-origin[0])/RES)));c1=min(width,int(math.ceil((x1-origin[0])/RES)))
        r0=max(0,int(math.floor((y0-origin[1])/RES)));r1=min(height,int(math.ceil((y1-origin[1])/RES)))
        if c1>c0 and r1>r0: grid[r0:r1,c0:c1]=value
    for i,j in free:
        x0,y0=mapped(i*CELL,j*CELL)
        block(x0,y0,x0+CELL,y0+CELL,False)
    for _,side,fixed,lo,hi,_ in all_edges:
        if side in ("west","east"):
            x,y0=mapped(fixed,lo);_,y1=mapped(fixed,hi)
            block(x-WALL/2,y0,x+WALL/2,y1)
        else:
            x0,y=mapped(lo,fixed);x1,_=mapped(hi,fixed)
            block(x0,y-WALL/2,x1,y+WALL/2)
    posts={(i,j) for ci,cj in cells for i,j in ((ci,cj),(ci+1,cj),(ci,cj+1),(ci+1,cj+1))}
    for i,j in posts:
        x,y=mapped(i*CELL,j*CELL)
        block(x-.025,y-.025,x+.025,y+.025)
    return grid,origin,posts


def mark_conduits(grid, origin, targets):
    """The physical conduit extends beyond its wall; retain it in the 2D map."""
    for t in targets:
        x,y=t["target_xy"]
        nx,ny=t["host_normal_map_xy"]
        for along in np.linspace(-.075,.075,9):
            px,py=x+along*nx,y+along*ny
            c0=max(0,int((px-.026-origin[0])/RES));c1=min(grid.shape[1],math.ceil((px+.026-origin[0])/RES))
            r0=max(0,int((py-.026-origin[1])/RES));r1=min(grid.shape[0],math.ceil((py+.026-origin[1])/RES))
            grid[r0:r1,c0:c1]=True


def clear(grid,origin,x,y,radius=.17):
    c=int((x-origin[0])/RES);r=int((y-origin[1])/RES);step=math.ceil(radius/RES)
    if c-step<0 or r-step<0 or c+step>=grid.shape[1] or r+step>=grid.shape[0]:
        return False
    a=grid[r-step:r+step+1,c-step:c+step+1]
    yy,xx=np.ogrid[-step:step+1,-step:step+1]
    return not np.any(a & (xx*xx+yy*yy <= (radius/RES)**2))


def select_targets(scale,kind,seed,all_edges,grid,origin):
    rng=np.random.default_rng(seed*2143+scale*31+TYPES.index(kind))
    candidates=[]
    for name,side,fixed,lo,hi,(nx,ny) in all_edges:
        c=(lo+hi)/2
        x,y=mapped(fixed,c) if side in ("west","east") else mapped(c,fixed)
        gx,gy=x+.85*nx,y+.85*ny
        if not clear(grid,origin,gx,gy):
            continue
        # a target near a corner or behind another air boundary has poor V1 visibility.
        candidates.append((name,side,x,y,nx,ny,gx,gy))
    if len(candidates)<scale:
        raise ValueError(f"only {len(candidates)} accessible penetration candidates for {scale}")
    # Anchor clusters produce uneven target density while a small spread set
    # prevents every requested target landing in one convenient corner.
    rng.shuffle(candidates)
    chosen=[]
    spread_count={25:4,50:7,100:10}[scale]
    for _ in range(spread_count):
        scored=[]
        for c in candidates:
            if c in chosen: continue
            near=min((math.hypot(c[2]-p[2],c[3]-p[3]) for p in chosen),default=4.0)
            score=min(near,3.0)+rng.random()*.45
            scored.append((score,c))
        chosen.append(max(scored,key=lambda x:x[0])[1])
    anchors=[candidates[int(i)] for i in rng.choice(len(candidates),size=4,replace=False)]
    extent_x=max(c[2] for c in candidates)-min(c[2] for c in candidates)
    extent_y=max(c[3] for c in candidates)-min(c[3] for c in candidates)
    sigma=max(1.5,min(extent_x,extent_y)*.19)
    while len(chosen)<scale:
        eligible=[]
        weights=[]
        for c in candidates:
            if c in chosen or any(math.hypot(c[2]-p[2],c[3]-p[3])<.5 for p in chosen):
                continue
            bump=sum(math.exp(-((c[2]-a[2])**2+(c[3]-a[3])**2)/(2*sigma*sigma)) for a in anchors)
            eligible.append(c)
            weights.append(.12+2.2*bump)
        if not eligible:
            raise ValueError(f"not enough separated candidates: {len(chosen)}/{scale}")
        probabilities=np.array(weights)/sum(weights)
        chosen.append(eligible[int(rng.choice(len(eligible),p=probabilities))])
    # Give spatially stable IDs, independent of enumeration of geometry edges.
    chosen.sort(key=lambda c:(round(c[2]/3),round(c[3]/3),c[2],c[3]))
    targets=[]
    for idx,(name,side,x,y,nx,ny,gx,gy) in enumerate(chosen,1):
        tid=f"P{idx:03d}"
        yaw=round(math.atan2(y-gy,x-gx),5)
        views=[]
        for shift in (0,-.2,.2):
            tx,ty=-ny,nx
            vx,vy=round(gx+shift*tx,5),round(gy+shift*ty,5)
            if not clear(grid,origin,vx,vy): continue
            views.append({"id":f"{tid}_V{len(views)+1}","body_goal":{"x":vx,"y":vy,"yaw":round(math.atan2(y-vy,x-vx),5)},
                          "head_yaw_rad":0.0,"head_pitch":0.0,"head_pitch_rad":0.0,
                          "priority":len(views)+1,"validation_status":"static_map_only"})
        targets.append({"id":tid,"zone":"whole_plan","host_boundary":name,"surface_type":"outer" if name.startswith("outer") else "core",
                        "host_position_map_m":[x,y,.2],"host_normal_map_xy":[nx,ny],"target_xy":[x,y],
                        "opening_dimensions_m":[.1,.1],"viewpoints":views,"roi_hint":None})
    return targets


def subsets(targets,seed):
    """Nested, spatially distributed lists selected before truth or camera results."""
    rng=np.random.default_rng(seed+88001)
    points=np.array([t["target_xy"] for t in targets])
    chosen=[]
    while len(chosen)<len(targets):
        if not chosen:
            i=int(rng.integers(len(targets)))
        else:
            d=np.min(np.linalg.norm(points[:,None,:]-points[np.array(chosen)][None,:,:],axis=2),axis=1)
            d[chosen]=-1
            i=int(np.argmax(d+rng.random(len(d))*.05))
        chosen.append(i)
    return {str(n):[targets[i]["id"] for i in chosen[:n]] for n in (25,50,100) if n<=len(targets)}


def wall_pieces(body,name,side,fixed,lo,hi,target,occluders):
    coord=(lo+hi)/2
    intervals=[("lower",lo,hi,0,.15),("upper",lo,hi,.25,HEIGHT)]
    if target:
        intervals += [("left",lo,coord-OPEN,.15,.25),("right",coord+OPEN,hi,.15,.25)]
    else:
        intervals += [("middle",lo,hi,.15,.25)]
    for label,a,b,z0,z1 in intervals:
        if b-a<=1e-6: continue
        if side in ("west","east"):
            x,y0=mapped(fixed,a);_,y1=mapped(fixed,b)
            bounds=(x-WALL/2,y0,x+WALL/2,y1)
        else:
            x0,y=mapped(a,fixed);x1,_=mapped(b,fixed)
            bounds=(x0,y-WALL/2,x1,y+WALL/2)
        rect_geom(body,f"{name}_{label}",bounds,z0,z1,material="mat_wall",occluders=occluders)


def world(cells,free,cores,all_edges,posts,targets,states,out):
    root=ET.Element("mujoco",{"model":out.name})
    assets=ET.SubElement(root,"asset")
    for tex,name in (("concrete","floor"),("painted_wall","wall"),("galvanized_metal","metal"),("panel_underside","panel"),("cable_sheath","cable"),("sealant","sealant")):
        ET.SubElement(assets,"texture",{"type":"2d","name":f"tex_{name}","file":f"{tex}.png"})
        ET.SubElement(assets,"material",{"name":f"mat_{name}","texture":f"tex_{name}","texuniform":"true","texrepeat":"4 4","specular":"0.1","shininess":"0.1"})
    ET.SubElement(assets,"mesh",{"name":"continuous_seal","file":"continuous_square_seal.obj"})
    body=ET.SubElement(root,"worldbody")
    ET.SubElement(body,"light",{"name":"ufad_light","pos":"4 4 0.35","dir":"0 0 -1","directional":"false","diffuse":"0.7 0.7 0.7","ambient":"0.35 0.35 0.35"})
    occluders=[]
    for i,j in sorted(cells):
        x0,y0=mapped(i*CELL,j*CELL)
        rect_geom(body,f"floor_{i}_{j}",(x0,y0,x0+CELL,y0+CELL),-.1,0,material="mat_floor")
        if (i,j)!=(0,0):
            rect_geom(body,f"panel_{i}_{j}",(x0,y0,x0+CELL,y0+CELL),.4,.425,material="mat_panel",occluders=None)
    for i,j in sorted(posts):
        x,y=mapped(i*CELL,j*CELL)
        ET.SubElement(body,"geom",{"name":f"pedestal_{i}_{j}","type":"cylinder","pos":fmt((x,y,.2)),"size":"0.02 0.2","material":"mat_metal","group":"0","contype":"1","conaffinity":"1"})
        occluders.append({"id":f"pedestal_{i}_{j}","min":[x-.02,y-.02,0],"max":[x+.02,y+.02,.4]})
    by_edge={t["host_boundary"]:t for t in targets}
    for name,side,fixed,lo,hi,_ in all_edges:
        wall_pieces(body,name,side,fixed,lo,hi,by_edge.get(name),occluders)
    for t in targets:
        tid=t["id"];x,y,z=t["host_position_map_m"];nx,ny=t["host_normal_map_xy"]
        bounds=(x+nx*.033-.002,y-.065,x+nx*.033+.002,y+.065) if nx else (x-.065,y+ny*.033-.002,x+.065,y+ny*.033+.002)
        rect_geom(body,f"{tid}_plate",bounds,z-.065,z+.065,rgba="0.38 0.41 0.42 1",collision=False)
        quat="0.70710678 0 0.70710678 0" if nx else "0.70710678 -0.70710678 0 0"
        ET.SubElement(body,"geom",{"name":f"{tid}_conduit","type":"cylinder","pos":fmt((x,y,z)),"size":"0.025 0.075","quat":quat,"material":"mat_cable","group":"0","contype":"1","conaffinity":"1"})
        if states[tid]=="sealed":
            q=(.70710678,0,.70710678*nx,0) if nx else (.70710678,-.70710678*ny,0,0)
            ET.SubElement(body,"geom",{"name":f"{tid}_continuous_seal","type":"mesh","mesh":"continuous_seal","pos":fmt((x+nx*.039,y+ny*.039,z)),"quat":fmt(q),"material":"mat_sealant","group":"1","contype":"0","conaffinity":"0"})
    return root,occluders


def write_map(grid,origin,out):
    raw=np.where(grid,0,254).astype(np.uint8)[::-1]
    pgm=out/"map.pgm";pgm.write_bytes(f"P5\n{raw.shape[1]} {raw.shape[0]}\n255\n".encode()+raw.tobytes())
    yaml=out/"map.yaml";yaml.write_text(f"image: map.pgm\nmode: trinary\nresolution: {RES}\norigin: [{origin[0]:.4f}, {origin[1]:.4f}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    return pgm,yaml


def render_plan(grid,origin,targets,home,out):
    img=Image.fromarray(np.where(grid[::-1],32,247).astype(np.uint8),"L").convert("RGB")
    img=img.resize((img.width*2,img.height*2),Image.Resampling.NEAREST)
    d=ImageDraw.Draw(img)
    for t in targets:
        x,y=t["target_xy"]
        px=round((x-origin[0])/RES*2);py=round((grid.shape[0]-(y-origin[1])/RES)*2)
        d.ellipse((px-4,py-4,px+4,py+4),fill=(232,115,42))
    hx,hy=home["x"],home["y"]
    px=round((hx-origin[0])/RES*2);py=round((grid.shape[0]-(hy-origin[1])/RES)*2)
    d.rectangle((px-7,py-7,px+7,py+7),fill=(16,145,122))
    img.save(out)


def build(scale,kind,seed,split="evaluation"):
    scene_id=f"I{scale}_{kind}_{seed:02d}"
    cells,free,cores,outer,all_edges,size=build_geometry(scale,kind,seed)
    grid,origin,posts=occupancy(cells,free,cores,all_edges)
    home={"x":0.0,"y":0.0,"yaw":0.0}
    if not clear(grid,origin,home["x"],home["y"]):
        raise ValueError("home does not clear collision geometry")
    targets=select_targets(scale,kind,seed,all_edges,grid,origin)
    mark_conduits(grid,origin,targets)
    sets=subsets(targets,seed)
    rng=np.random.default_rng(seed*9721+scale*13)
    missing=set(rng.choice([t["id"] for t in targets],size=scale//5,replace=False))
    states={t["id"]:("missing" if t["id"] in missing else "sealed") for t in targets}
    out=OUTPUT/scene_id/"realistic";out.mkdir(parents=True,exist_ok=True)
    root,occluders=world(cells,free,cores,all_edges,posts,targets,states,out)
    ET.indent(root,space="  ")
    world_path=out/"world.xml";world_path.write_text(ET.tostring(root,encoding="unicode")+"\n")
    template=TEMPLATE.read_text();needle='<include file="apartment.xml" />'
    if template.count(needle)!=1: raise RuntimeError("reference wrapper changed")
    scene=out/"scene.xml";scene.write_text(template.replace(needle,'<include file="world.xml" />'))
    for item in ("concrete.png","painted_wall.png","galvanized_metal.png","panel_underside.png","cable_sheath.png","sealant.png"):
        shutil.copyfile(BASE_ASSETS/"textures"/item,out/item)
    shutil.copyfile(BASE_ASSETS/"meshes"/"continuous_square_seal.obj",out/"continuous_square_seal.obj")
    pgm,yaml=write_map(grid,origin,out)
    plan=out.parent/"floorplan.png";render_plan(grid,origin,targets,home,plan)
    CONFIG.mkdir(parents=True,exist_ok=True)
    truth_path=CONFIG/f"{scene_id}_truth.json"
    truth_path.write_text(json.dumps({"schema_version":1,"scene_id":scene_id,"truth_seed":seed*9721+scale*13,
                                      "targets":{tid:{"state":state} for tid,state in states.items()}},indent=2)+"\n")
    # Candidate mounts come from accessible floor-panel centres, not from observed model accuracy.
    candidates=[]
    for i,j in sorted(free):
        x,y=mapped((i+.5)*CELL,(j+.5)*CELL)
        if clear(grid,origin,x,y,.17) and (i+j)%4==seed%4:
            candidates.append({"id":f"M_{i}_{j}","x":x,"y":y,"z":.2})
    manifest={"schema_version":1,"scene_id":scene_id,"scale":scale,"layout_family":f"irregular_{kind}_{seed:02d}",
              "split":split,"seeds":{"geometry":seed,"appearance":9411,"target_selection":seed*2143+scale*31+TYPES.index(kind),
                                      "inspection_set":seed+88001,"truth":seed*9721+scale*13},
              "appearance_profile":"realistic","appearance_asset_family":"procedural_ufad_9411",
              "coordinate_frames":{"design_to_map_offset_m":list(OFFSET),"map_resolution_m":RES,"map_origin_m":list(origin),
                                   "map_width_cells":int(grid.shape[1]),"map_height_cells":int(grid.shape[0])},
              "home":home,"inspection_sets":sets,
              "geometry":{"floor_cells":[[i,j] for i,j in sorted(cells)],
                          "core_rects":[list(mapped(x0*CELL,y0*CELL))+list(mapped(x1*CELL,y1*CELL)) for x0,y0,x1,y1 in cores],
                          "outer_edges":[{"id":name,"side":side,"start":list(mapped(fixed,lo) if side in ("west","east") else mapped(lo,fixed)),
                                           "end":list(mapped(fixed,hi) if side in ("west","east") else mapped(hi,fixed))}
                                          for name,side,fixed,lo,hi,_ in outer],
                          "occluder_boxes_map_m":occluders},
              "installable_camera_candidates":candidates,
              "assets":{"mjcf":rel(scene),"map_pgm":rel(pgm),"map_yaml":rel(yaml),
                        "profiles":{"realistic":{"mjcf":rel(scene),"world":rel(world_path),"map_pgm":rel(pgm),"map_yaml":rel(yaml)}},
                        "truth":rel(truth_path),"floorplan":rel(plan),"texture_manifest":rel(BASE_ASSETS/"material_manifest.json")},
              "targets":targets}
    path=CONFIG/f"{scene_id}_manifest.json";path.write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"{scene_id}: {len(cells)} floor cells, {len(cores)} cores, {len(targets)} targets, {grid.shape[1]}x{grid.shape[0]} map, {len(candidates)} mount candidates")
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale",type=int,choices=(25,50,100),default=100)
    p.add_argument("--type",choices=TYPES,default="mixed")
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--split",choices=("development","evaluation"),default="evaluation")
    p.add_argument("--all",action="store_true")
    args=p.parse_args()
    if args.all:
        for scale in (25,50,100):
            for i,kind in enumerate(TYPES,1):
                build(scale,kind,i,"evaluation")
    else:
        build(args.scale,args.type,args.seed,args.split)


if __name__=="__main__":
    main()
