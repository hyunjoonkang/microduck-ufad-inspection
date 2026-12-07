"""Offline target-identity audit using saved render state, after RGB decisions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from extensions.vision_rgb_v1.dataset import sha256
from extensions.vision_rgb_v1.evaluate import iou
from .replay import validate_source

ROOT = Path(__file__).resolve().parents[2]


def plate_boxes(seg, model, target_ids):
    """Largest connected plate region; ignore isolated segmentation pixels."""
    import cv2
    import mujoco
    import numpy as np
    boxes = {}
    object_type = int(mujoco.mjtObj.mjOBJ_GEOM)
    for tid in target_ids:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{tid}_plate')
        if gid < 0:
            continue
        mask = ((seg[:, :, 0] == gid) & (seg[:, :, 1] == object_type)).astype(np.uint8)
        if int(mask.sum()) < 20:
            continue
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            x, y, width, height, area = map(int, stats[largest])
            if area >= 20:
                boxes[tid] = [x, y, x + width, y + height]
    return boxes


def match_identity(target_id, assessment, boxes, threshold=.5):
    row = {'target_id': target_id, 'selected_identity': 'none',
           'selected_target_id': None, 'selected_iou': None,
           'requested_visible': target_id in boxes, 'visible_plate_boxes': boxes}
    if assessment and assessment.get('selected_index') is not None:
        candidate = assessment['candidates'][assessment['selected_index']]['xyxy']
        similarities = {tid: iou(candidate, box) for tid, box in boxes.items()}
        winner = max(similarities, key=similarities.get) if similarities else None
        overlap = similarities[winner] if winner else None
        selected = ('requested_target' if winner == target_id else 'other_target') \
            if winner and overlap >= threshold else 'unmatched_box'
        row.update(selected_identity=selected, selected_target_id=winner,
                   selected_iou=overlap, selected_box=candidate)
    return row


def validate_provenance(source, replay, source_path, manifest_path):
    if replay['source_result_sha256'] != sha256(source_path):
        raise ValueError('replay does not match the acquisition result')
    if replay['scene_id'] != source['scene_id']:
        raise ValueError('replay scene mismatch')
    expected = source.get('source', {}).get('manifest_sha256')
    if expected and expected != sha256(manifest_path):
        raise ValueError('scene manifest changed after acquisition')
    manifest = json.loads(manifest_path.read_text())
    if manifest['scene_id'] != source['scene_id']:
        raise ValueError('manifest scene mismatch')
    for rel, digest in source.get('runtime', {}).get('scene_asset_hashes', {}).items():
        if sha256(ROOT / rel) != digest:
            raise ValueError(f'scene asset changed: {rel}')
    assets = manifest['assets']['profiles']['realistic']
    for key, hash_keys in [('world', ('world_sha256',)), ('mjcf', ('mjcf_sha256', 'scene_sha256'))]:
        metadata = source.get('source', {})
        expected_values = {metadata[name] for name in hash_keys if metadata.get(name)}
        if len(expected_values) > 1:
            raise ValueError(f'inconsistent source hashes for {key}')
        expected = next(iter(expected_values), None)
        if expected and sha256(ROOT / assets[key]) != expected:
            raise ValueError(f'scene {key} changed after acquisition')
    return manifest


def audit(source_path: Path, replay_path: Path, manifest_path: Path, out: Path,
          *, max_mean_pixel_difference: float = 1.0) -> dict:
    """The audit cannot alter image decisions. Pose and segmentation stay here."""
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import mujoco
    import numpy as np
    from PIL import Image
    from evaluation.final_camera.runtime import SceneRuntime
    if out.exists():
        raise FileExistsError(out)
    source = json.loads(source_path.read_text())
    replay = json.loads(replay_path.read_text())
    ids, source_rows = validate_source(source)
    manifest = validate_provenance(source, replay, source_path, manifest_path)
    if [r['requested_target_id'] for r in replay['records']] != ids:
        raise ValueError('replay target list mismatch')
    fixed = source['method'] in ('A0', 'A1', 'A2', 'A4')
    if not fixed and source['method'] != 'B':
        raise ValueError('only A0/A1/A2/A4/B acquisitions are supported')
    runtime = SceneRuntime(ROOT, manifest)
    rows = []
    try:
        if fixed:
            for record in replay['records']:
                if record['capture_status'] != 'captured':
                    continue
                tid = record['requested_target_id']
                cam = source_rows[tid]['attempts'][-1]['camera']
                rot = np.array(cam['camera_rotation_map_rowmajor']).reshape(3, 3)
                runtime.spec.worldbody.add_camera(name='audit_' + tid,
                    pos=cam['camera_position_map_m'],
                    xyaxes=list(rot[:, 0]) + list(rot[:, 1]), fovy=cam['camera_fovy_deg'])
            runtime.model = runtime.spec.compile()
            runtime.set_optics()
            runtime.data = mujoco.MjData(runtime.model)
            runtime.data.qpos[:] = runtime.model.key_qpos[runtime.model.key('STAND').id]
            runtime.data.qpos[:2] = 1000.
        with mujoco.Renderer(runtime.model, 360, 640) as renderer:
            for record in replay['records']:
                tid = record['requested_target_id']
                if record['capture_status'] != 'captured':
                    rows.append({'target_id': tid, 'selected_identity': 'not_captured'})
                    continue
                image_path = Path(record['image_path'])
                if sha256(image_path) != record['image_sha256']:
                    raise ValueError(f'RGB changed after replay: {tid}')
                if fixed:
                    camera = 'audit_' + tid
                else:
                    attempts = source_rows[tid].get('attempts') or []
                    matching = [a for a in attempts if a.get('image_sha256') == record['image_sha256']]
                    if not matching:
                        raise ValueError(f'no matching acquisition attempt for {tid}')
                    sample = matching[-1]['image_meta']['qpos_nearest_sample']
                    qpos = np.array(sample[1:], dtype=float)
                    if len(qpos) != runtime.model.nq:
                        raise ValueError(f'qpos length mismatch: {tid}')
                    runtime.data.qpos[:] = qpos
                    camera = 'head_camera'
                mujoco.mj_forward(runtime.model, runtime.data)
                renderer.disable_segmentation_rendering()
                renderer.update_scene(runtime.data, camera=camera)
                rgb = renderer.render().copy()
                with Image.open(image_path) as image:
                    old = np.array(image.convert('RGB'))
                if old.shape != rgb.shape:
                    raise ValueError(f'image dimensions differ for {tid}')
                difference = np.abs(rgb.astype(float) - old.astype(float))
                mean_difference = float(difference.mean())
                # Unlike the original sampled audit, check every reconstructed frame.
                if mean_difference > max_mean_pixel_difference:
                    raise ValueError(f'render mismatch {tid}: mean pixel difference {mean_difference:.4f}')
                renderer.enable_segmentation_rendering()
                renderer.update_scene(runtime.data, camera=camera)
                boxes = plate_boxes(renderer.render().copy(), runtime.model,
                                    {t['id'] for t in manifest['targets']})
                row = match_identity(tid, record['assessment'], boxes)
                row['mean_abs_pixel_difference'] = mean_difference
                rows.append(row)
    finally:
        runtime.close()
    report = {'schema_version': 1, 'scene_id': source['scene_id'],
              'source_result_sha256': sha256(source_path), 'replay_sha256': sha256(replay_path),
              'manifest_sha256': sha256(manifest_path),
              'method': 'offline saved-pose plate segmentation; largest component; IoU >= 0.5',
              'max_mean_pixel_difference': max_mean_pixel_difference, 'rows': rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.result, args.replay, args.manifest, args.out)
    print(json.dumps({'scene': report['scene_id'], 'audited_targets': len(report['rows'])}))


if __name__ == '__main__':
    main()
