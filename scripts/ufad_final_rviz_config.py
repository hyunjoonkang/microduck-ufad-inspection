#!/usr/bin/env python3
"""Fit RViz to the exact manifest-selected occupancy map (including irregular layouts)."""
import argparse
from pathlib import Path
import re
import yaml
from PIL import Image

def main():
    p=argparse.ArgumentParser();p.add_argument('--map',type=Path,required=True);p.add_argument('--template',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();meta=yaml.safe_load(a.map.read_text())
    with Image.open(a.map.parent/meta['image']) as im:w,h=im.size
    width,height=w*meta['resolution'],h*meta['resolution']
    x,y=meta['origin'][0]+width/2,meta['origin'][1]+height/2
    distance=max(1.3*width,1.9*height)
    pattern=r'(?m)^(      Distance: ).*\n(      Focal Point:\n)(        X: ).*\n(        Y: ).*$'
    replacement=f'\\g<1>{distance:.2f}\n\\g<2>\\g<3>{x:.2f}\n\\g<4>{y:.2f}'
    text,count=re.subn(pattern,replacement,a.template.read_text(),count=1)
    if count!=1:raise ValueError('RViz orbit view missing in template')
    a.out.write_text(text);print(f'RViz map center=({x:.2f},{y:.2f}), distance={distance:.2f}m')
if __name__=='__main__':main()
