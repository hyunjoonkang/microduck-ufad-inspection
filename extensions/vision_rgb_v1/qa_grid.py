"""Visual QA contact sheet for newly rendered RGB and offline segmentation boxes."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
from PIL import Image, ImageDraw


def build_grid(dataset: Path, out: Path, *, per_bucket: int=2) -> dict:
    if out.exists(): raise FileExistsError(out)
    manifest=json.loads((dataset/'manifest.json').read_text())
    buckets=defaultdict(list)
    for row in manifest['rows']:
        arm='B' if row['view'].startswith('B') else row['view']
        buckets[(row['split'],row['state'],arm)].append(row)
    selected=[]
    for key in sorted(buckets): selected.extend(buckets[key][:per_bucket])
    tile_w,tile_h=480,300; cols=4; rows=(len(selected)+cols-1)//cols
    canvas=Image.new('RGB',(cols*tile_w,max(1,rows)*tile_h),(255,255,255))
    for i,row in enumerate(selected):
        source=Image.open(dataset/row['image']).convert('RGB')
        draw=ImageDraw.Draw(source)
        for tid,box in row['all_visible_boxes'].items():
            color=(255,68,35) if tid==row['target_id'] else (25,207,207)
            draw.rectangle(box,outline=color,width=3)
        source.thumbnail((tile_w-12,tile_h-32))
        x=(i%cols)*tile_w+6;y=(i//cols)*tile_h+25
        canvas.paste(source,(x,y))
        label=f"{row['scene_id']} {row['target_id']} {row['view']} {row['state']} {row['split']}"
        ImageDraw.Draw(canvas).text((x,(i//cols)*tile_h+5),label,fill=(0,0,0))
    out.parent.mkdir(parents=True,exist_ok=True);canvas.save(out)
    summary={'image':str(out),'tiles':len(selected),'buckets':{str(k):len(v) for k,v in buckets.items()},
             'legend':'orange=requested target; cyan=other visible assembly'}
    out.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--per-bucket',type=int,default=2)
    a=p.parse_args()
    print(json.dumps(build_grid(a.dataset,a.out,per_bucket=a.per_bucket)))


if __name__=='__main__':main()
