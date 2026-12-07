"""RGB-only inference. Mission identifiers and poses are deliberately absent here."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol
import json
import math
import time

from PIL import Image, ImageFilter, ImageOps, ImageStat


@dataclass(frozen=True)
class Candidate:
    xyxy: tuple[float, float, float, float]
    confidence: float


class Detector(Protocol):
    def detect(self, image: Image.Image) -> list[Candidate]: ...


class Classifier(Protocol):
    def classify(self, image: Image.Image) -> dict[str, float]: ...


@dataclass(frozen=True)
class Policy:
    detector_confidence: float = 0.35
    classifier_confidence: float = 0.95
    min_box_side_px: int = 12
    edge_margin_px: int = 2
    center_radius_fraction: float = 0.35
    ambiguity_gap: float = 0.08
    crop_margin_fraction: float = 0.18
    input_size: int = 224
    min_mean_luma: float = 14.0
    max_mean_luma: float = 246.0
    min_edge_variance: float = 0.0
    # Frozen seed-106 operating policy; calibration is validation-only.


def load_policy(path: Path | None) -> Policy:
    return Policy(**json.loads(path.read_text())) if path else Policy()


def _score(candidate: Candidate, width: int, height: int) -> float:
    x0, y0, x1, y1 = candidate.xyxy
    cx = (x0 + x1) / (2 * width)
    cy = (y0 + y1) / (2 * height)
    distance = math.hypot((cx - .5) * 2, (cy - .5) * 2)
    return candidate.confidence - .2 * distance


def _crop(image: Image.Image, box: tuple[float, float, float, float], policy: Policy) -> Image.Image:
    x0, y0, x1, y1 = box
    margin = max(x1 - x0, y1 - y0) * policy.crop_margin_fraction
    image = image.crop((max(0, int(x0 - margin)), max(0, int(y0 - margin)),
                        min(image.width, math.ceil(x1 + margin)), min(image.height, math.ceil(y1 + margin))))
    side = max(image.size)
    padded = ImageOps.pad(image, (side, side), method=Image.Resampling.BILINEAR,
                          color=(114, 114, 114), centering=(.5, .5))
    return padded.resize((policy.input_size, policy.input_size), Image.Resampling.BILINEAR)


def assess_rgb(image: Image.Image, detector: Detector, classifier: Classifier,
               policy: Policy = Policy()) -> tuple[dict, Image.Image | None]:
    """Return assessment and exact classifier input. No sidecar or map is read."""
    start = time.monotonic()
    image = image.convert('RGB')
    w, h = image.size
    raw = detector.detect(image)
    candidates = [c for c in raw if c.confidence >= policy.detector_confidence
                  and all(math.isfinite(v) for v in c.xyxy)
                  and 0 <= c.xyxy[0] < c.xyxy[2] <= w
                  and 0 <= c.xyxy[1] < c.xyxy[3] <= h]
    result = {'schema_version': 1, 'status': 'hold', 'reason': None, 'prediction': None,
              'confidence': None, 'selected_index': None,
              'candidates': [asdict(c) for c in candidates], 'image_size': [w, h]}
    crop = None
    candidate_assessments = []
    candidate_crops = []
    for candidate in candidates:
        x0, y0, x1, y1 = candidate.xyxy
        item = {'reason': None, 'probabilities': None}
        candidate_crop = None
        if min(x1-x0, y1-y0) < policy.min_box_side_px:
            item['reason'] = 'small_detection'
        elif min(x0, y0, w-x1, h-y1) <= policy.edge_margin_px:
            item['reason'] = 'edge_clipped'
        else:
            candidate_crop = _crop(image, candidate.xyxy, policy)
            mean = sum(ImageStat.Stat(candidate_crop).mean) / 3
            variance = ImageStat.Stat(candidate_crop.convert('L').filter(ImageFilter.FIND_EDGES)).var[0]
            item.update(mean_luma=mean, edge_variance=variance)
            if not policy.min_mean_luma <= mean <= policy.max_mean_luma:
                item['reason'] = 'exposure'
            elif variance < policy.min_edge_variance:
                item['reason'] = 'blur'
            else:
                probabilities = classifier.classify(candidate_crop)
                if set(probabilities) != {'sealed', 'missing'}:
                    raise ValueError('classifier must return sealed and missing probabilities')
                item['probabilities'] = probabilities
        candidate_assessments.append(item)
        candidate_crops.append(candidate_crop)
    result['candidate_assessments'] = candidate_assessments
    if not candidates:
        result['reason'] = 'no_detection'
    else:
        central = [(i, c, _score(c, w, h)) for i, c in enumerate(candidates)
                   if math.hypot(((c.xyxy[0] + c.xyxy[2]) / (2*w) - .5) * 2,
                                 ((c.xyxy[1] + c.xyxy[3]) / (2*h) - .5) * 2)
                   <= policy.center_radius_fraction * 2]
        central.sort(key=lambda row: row[2], reverse=True)
        if not central:
            result['reason'] = 'no_central_target'
        elif len(central) > 1 and central[0][2] - central[1][2] < policy.ambiguity_gap:
            result['reason'] = 'ambiguous_target'
        else:
            i, _, _ = central[0]
            result['selected_index'] = i
            crop = candidate_crops[i]
            item = candidate_assessments[i]
            if item['reason']:
                result['reason'] = item['reason']
            else:
                probabilities = item['probabilities']
                result['probabilities'] = probabilities
                label = max(probabilities, key=probabilities.get)
                result['confidence'] = probabilities[label]
                if probabilities[label] < policy.classifier_confidence:
                    result['reason'] = 'low_class_confidence'
                else:
                    result.update(status='assessed', reason=None, prediction=label)
    result['latency_s'] = time.monotonic() - start
    return result, crop


class UltralyticsDetector:
    def __init__(self, weights: Path, confidence: float = .1, image_size: int = 640):
        from ultralytics import YOLO
        self.model = YOLO(str(weights)); self.confidence = confidence; self.image_size = image_size

    def detect(self, image: Image.Image) -> list[Candidate]:
        result = self.model.predict(image, imgsz=self.image_size, conf=self.confidence, verbose=False)[0]
        return [Candidate(tuple(map(float, xyxy)), float(conf)) for xyxy, conf in
                zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist())]


class UltralyticsClassifier:
    def __init__(self, weights: Path):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))

    def classify(self, image: Image.Image) -> dict[str, float]:
        result = self.model.predict(image, verbose=False)[0]
        scores = result.probs.data.cpu().tolist()
        named = {str(result.names[i]): float(score) for i, score in enumerate(scores)}
        return {name: named[name] for name in ('sealed', 'missing')}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--detector', type=Path, required=True)
    parser.add_argument('--classifier', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--policy-json', type=Path, default=Path(__file__).resolve().parents[2] / 'config/vision/policy_seed106.json')
    args = parser.parse_args()
    if args.out.exists(): raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    image = Image.open(args.image)
    policy=load_policy(args.policy_json)
    assessment, crop = assess_rgb(image, UltralyticsDetector(args.detector),
                                  UltralyticsClassifier(args.classifier),policy)
    (args.out/'assessment.json').write_text(json.dumps(assessment, indent=2) + '\n')
    if crop is not None: crop.save(args.out/'classifier_input.png')
    print(json.dumps(assessment))


if __name__ == '__main__': main()
