"""Train independent detector/classifier from official checkpoints on current scenes."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path

from .dataset import SCENES, sha256

OFFICIAL = {'detector': 'yolo26n.pt', 'classifier': 'yolo26n-cls.pt'}
OFFICIAL_SHA256 = {
    'detector': '9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef',
    'classifier': '0dd6f8dbc448870ac98a3cbb7156f923f7ce21fed3755d4019169ffffd279e81',
}


@contextmanager
def chdir(path: Path):
    previous=Path.cwd()
    os.chdir(path)
    try: yield
    finally: os.chdir(previous)


def train(dataset: Path, out: Path, *, epochs: int, seed: int, device: str, batch: int) -> dict:
    from ultralytics import YOLO, __version__ as ultralytics_version
    import torch
    out=out.resolve()
    if out.exists(): raise FileExistsError(out)
    dataset = dataset.resolve(); manifest_path=dataset/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    if not manifest['sources'] or any(scene not in SCENES for scene in manifest['sources']):
        raise ValueError('dataset does not use only allowlisted current scenes')
    if min(manifest['audit']['images_by_split'].values()) == 0:
        raise ValueError('each physical holdout partition needs images')
    out.mkdir(parents=True)
    provenance={'issue':'PRE-106','dataset_manifest':str(manifest_path),
                'dataset_manifest_sha256':sha256(manifest_path),
                'official_initial_checkpoints':OFFICIAL,'resume':False,
                'ultralytics_version':ultralytics_version,'torch_version':torch.__version__,
                'epochs':epochs,'seed':seed,'device':device,'batch':batch,
                'project_weights_used':False,
                'training_view_exposes_test':False,
                'runtime_image_id':os.environ.get('UFAD_VISION_IMAGE_ID'),
                'cuda_device_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    provenance['extension_code_sha256']={name:sha256(Path(__file__).with_name(name)) for name in
        ('pipeline.py','dataset.py','train.py','evaluate.py')}
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    # Some Ultralytics versions automatically run a final validation against
    # classification/test when that directory exists. Keep the holdout wholly
    # outside the trainer's dataset view until our explicit frozen evaluation.
    training_cls=out/'training_classification'
    training_cls.mkdir()
    for split in ('train','val'):
        (training_cls/split).symlink_to(dataset/'classification'/split, target_is_directory=True)
    training_det=out/'training_detection.yaml'
    training_det.write_text('path: '+str(dataset/'detection')+
        '\ntrain: images/train\nval: images/val\nnames:\n  0: penetration_assembly\n')
    # Ultralytics downloads official starting weights into cwd. Keep that write
    # inside the new extension output, never in the source repository root.
    with chdir(out):
        for role, name in OFFICIAL.items():
            model = YOLO(name)
            ckpt=Path(model.ckpt_path).resolve()
            if not ckpt.exists() or ckpt.name != name: raise ValueError(f'official checkpoint mismatch {ckpt}')
            provenance[role+'_checkpoint_sha256']=sha256(ckpt)
            if provenance[role+'_checkpoint_sha256'] != OFFICIAL_SHA256[role]:
                raise ValueError(f'official checkpoint bytes differ from the frozen training recipe: {role}')
            provenance[role+'_checkpoint_path']=str(ckpt)
            (out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
            taskdata = training_det if role=='detector' else training_cls
            fixed_crop_kwargs = ({'scale':0.0,'fliplr':0.0,'flipud':0.0,'erasing':0.0,
                                  'auto_augment':None,'hsv_h':0.0,'hsv_s':0.0,'hsv_v':0.0}
                                 if role=='classifier' else {})
            model.train(data=str(taskdata), epochs=epochs, imgsz=640 if role=='detector' else 224,
                        batch=batch, seed=seed, device=device, project=str(out), name=role,
                        exist_ok=False, pretrained=True, resume=False, workers=2, verbose=True,
                        **fixed_crop_kwargs)
            provenance[role+'_best_sha256']=sha256(out/role/'weights'/'best.pt')
            (out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    return provenance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--seed',type=int,default=106)
    p.add_argument('--device',default='cpu')
    p.add_argument('--batch',type=int,default=8)
    args=p.parse_args()
    result=train(args.dataset,args.out,epochs=args.epochs,seed=args.seed,device=args.device,batch=args.batch)
    print(json.dumps(result))


if __name__=='__main__': main()
