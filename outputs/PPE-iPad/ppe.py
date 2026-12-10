import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
PARTS = ('helmet', 'vest')
STATES = ('not_worn', 'worn', 'unknown')
DETECT_SIZE = 640
FEATURE_SIZE = 224
FEATURE_LAYERS = tuple(f'/model.{index}/cv2/act/Mul' for index in (4, 6, 8, 9))


def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def letterbox(frame, side):
    height, width = frame.shape[:2]
    scale = min(side / width, side / height)
    target = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (side - target[0]) // 2, (side - target[1]) // 2
    image = np.full((side, side, 3), 114, np.uint8)
    image[y:y + target[1], x:x + target[0]] = cv2.resize(frame, target, interpolation=cv2.INTER_LINEAR)
    return image, scale, x, y


def tensor(image):
    return np.ascontiguousarray(image[None, :, :, ::-1].transpose(0, 3, 1, 2), dtype=np.float32) / 255


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return intersection / max(1, area - intersection)


def region(frame, box, part):
    left, top, right, bottom = box[:4]
    height = bottom - top
    width = right - left
    upper, lower = (-.09, .39) if part == 'helmet' else (.13, .70)
    return frame[max(0, int(top + upper * height)): min(frame.shape[0], math.ceil(top + lower * height)),
                 max(0, int(left - .04 * width)): min(frame.shape[1], math.ceil(right + .04 * width))]


def gear_evidence(box, gear, part):
    left, top, right, bottom = box[:4]
    height = bottom - top
    width = right - left
    target_y = .12 if part == 'helmet' else .36
    tolerance = .20 if part == 'helmet' else .31
    candidates = []
    for x1, y1, x2, y2, score, kind in gear:
        if PARTS[int(kind)] != part:
            continue
        y = ((y1 + y2) / 2 - top) / height
        x = ((x1 + x2) / 2 - left) / width
        if -.06 <= x <= 1.06 and abs(y - target_y) < tolerance:
            align = max(0, 1 - abs(y - target_y) / tolerance)
            candidates.append((float(score), align, min(2.0, (x2 - x1) / width)))
    return np.asarray(max(candidates, default=(0., 0., 0.)), dtype=np.float32)


class Vision:
    def __init__(self, path=MODELS / 'model.xml'):
        cv2.setNumThreads(1)
        core = ov.Core()
        settings = {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_NUM_THREADS': 4,
                    'NUM_STREAMS': '1', 'INFERENCE_PRECISION_HINT': 'f32'}
        original = core.read_model(path)
        self.detector = core.compile_model(original, 'CPU', settings).create_infer_request()
        by_name = {node.friendly_name: node for node in original.get_ordered_ops()}
        features = ov.Model([by_name[name].output(0) for name in FEATURE_LAYERS], original.get_parameters())
        features.reshape([1, 3, FEATURE_SIZE, FEATURE_SIZE])
        self.backbone = core.compile_model(features, 'CPU', settings).create_infer_request()

    def features(self, frame, scene=False):
        # Fill the scene input so portrait framing does not supply padding as a class cue.
        image = cv2.resize(frame, (FEATURE_SIZE, FEATURE_SIZE)) if scene else letterbox(frame, FEATURE_SIZE)[0]
        self.backbone.infer({0: tensor(image)})
        features = []
        for index in range(len(FEATURE_LAYERS)):
            layer = self.backbone.get_output_tensor(index).data[0]
            features.extend((layer.mean(axis=(1, 2)), layer.max(axis=(1, 2))))
            for rows in np.array_split(layer, 2, axis=1):
                features.extend(section.mean(axis=(1, 2)) for section in np.array_split(rows, 2, axis=2))
        return np.concatenate(features).astype(np.float32)

    def detect(self, frame):
        image, scale, pad_x, pad_y = letterbox(frame, DETECT_SIZE)
        self.detector.infer({0: tensor(image)})
        pred = self.detector.get_output_tensor(0).data[0].T
        if pred.shape[1] != 7:
            raise ValueError(f'Unexpected PPE detector output {pred.shape}')
        rows = []
        for kind, threshold in enumerate((.20, .20, .25)):
            conf = pred[:, kind + 4]
            selected = (conf >= threshold) & (pred[:, 4:].argmax(axis=1) == kind)
            xywh, conf = pred[selected, :4].copy(), conf[selected]
            if not len(xywh):
                continue
            xywh[:, :2] -= xywh[:, 2:] / 2
            keep = cv2.dnn.NMSBoxes(xywh.tolist(), conf.tolist(), threshold, .55)
            for index in np.asarray(keep, dtype=int).ravel():
                x, y, w, h = xywh[index]
                x1, x2 = np.clip((np.array([x, x + w]) - pad_x) / scale, 0, frame.shape[1])
                y1, y2 = np.clip((np.array([y, y + h]) - pad_y) / scale, 0, frame.shape[0])
                minimum_height = max(8, .10 * frame.shape[0]) if kind == 2 else 8
                if x2 - x1 >= 8 and y2 - y1 >= minimum_height:
                    rows.append((x1, y1, x2, y2, float(conf[index]), kind))
        return sorted(rows, key=lambda row: row[4], reverse=True)

    def person_features(self, frame, person, gear, part):
        return np.concatenate((self.features(region(frame, person, part)), gear_evidence(person, gear, part)))


def probabilities(features, model):
    z = np.clip((features - model['mean']) / model['scale'], -8, 8)
    score = z @ model['weight'] + model['bias']
    exp = np.exp(score - score.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def gear_status(probs, settings):
    absent, worn, unclear = probs
    if absent >= settings['absence'] and absent > max(worn, unclear):
        return 'not_worn'
    if worn >= settings['worn'] and worn > max(absent, unclear):
        return 'worn'
    return 'unknown'


def scene_status(score, settings):
    if score >= settings['construction']:
        return 'construction'
    if score <= settings['general']:
        return 'general'
    return 'unknown'


class Engine:
    def __init__(self):
        self.vision = Vision()
        self.settings = json.loads((MODELS / 'thresholds.json').read_text(encoding='utf-8'))
        self.models = {}
        for name in ('scene', *PARTS):
            with np.load(MODELS / f'{name}.npz', allow_pickle=False) as data:
                self.models[name] = {k: data[k] for k in data.files}

    def analyze(self, frame):
        start = time.perf_counter()
        height, width = frame.shape[:2]
        prob = float(probabilities(self.vision.features(frame, scene=True), self.models['scene'])[1])
        scene = scene_status(prob, self.settings['scene'])
        people = []
        if scene == 'construction':
            boxes = self.vision.detect(frame)
            gear = [row for row in boxes if row[-1] != 2]
            for person in (row for row in boxes if row[-1] == 2):
                xmin, ymin, xmax, ymax, confidence, _ = person
                states = {}
                margins = {'helmet': ymin > height * .012, 'vest': True}
                for part in PARTS:
                    part_crop = region(frame, person, part)
                    if not margins[part] or (ymax - ymin) < .195 * height or min(part_crop.shape[:2]) < 28:
                        states[part] = {'state': 'unknown', 'confidence': None}
                        continue
                    score = probabilities(self.vision.person_features(frame, person, gear, part), self.models[part])
                    state = gear_status(score, self.settings[part])
                    states[part] = {'state': state, 'confidence': round(float(score[STATES.index(state)]), 3)}
                people.append({'box': [round(float(v), 6) for v in (xmin / width, ymin / height,
                               xmax / width, ymax / height)], 'confidence': round(confidence, 3), **states})
        warning = scene == 'construction' and any(p[k]['state'] == 'not_worn' for p in people for k in PARTS)
        return {'scene': scene, 'constructionScore': round(prob, 3), 'people': people, 'warning': warning,
                'elapsedMs': round((time.perf_counter() - start) * 1000)}
