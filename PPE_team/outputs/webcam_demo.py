import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
from collections import deque
from functools import lru_cache
from dataclasses import dataclass, field

BASE = Path(__file__).resolve().parent.parent
WORK = BASE / "work"
os.environ.setdefault("YOLO_CONFIG_DIR", str(WORK / "yolo-settings"))
os.environ.setdefault("MPLCONFIGDIR", str(WORK / "mpl-settings"))
sys.path.insert(0, str(WORK / "restored" / "CPU_재측정"))
import benchmark
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from ultralytics import YOLO
from ast import literal_eval

TITLE = "PPE live - laptop webcam"
NAMES = ("Helmet", "Vest", "Person")
COLORS = ((55, 205, 250), (110, 220, 80), (245, 170, 70))
HELMET_CONF = 0.40
VEST_CONF = 0.55


def overlap(a, b):
    intersection = np.maximum(0, np.minimum(a[2:4], b[2:4]) - np.maximum(a[:2], b[:2])).prod()
    area = (a[2:4] - a[:2]).prod() + (b[2:4] - b[:2]).prod()
    return intersection / max(area - intersection, 1e-6)


def same_person_box(a, b):
    size_a, size_b = a[2:4] - a[:2], b[2:4] - b[:2]
    w, h = np.minimum(size_a, size_b)
    intersection = np.maximum(0, np.minimum(a[2:4], b[2:4]) - np.maximum(a[:2], b[:2])).prod()
    x_distance = abs((a[0] + a[2]) - (b[0] + b[2])) / 2
    return (w > 0 and h > 0
            and intersection >= 0.80 * min(size_a.prod(), size_b.prod())
            and x_distance <= 0.33 * w and abs(a[3] - b[3]) <= 0.08 * h)


def person_boxes(boxes):
    candidates = sorted((b for b in boxes if b[5] == 2), key=lambda b: b[4], reverse=True)
    kept = []
    for candidate in candidates:
        if not any(same_person_box(candidate, existing) for existing in kept):
            kept.append(candidate)
    return kept


def corroborate_people(people, poses):
    if len(poses) == 0:
        return people
    pairs = []
    for i, person in enumerate(people):
        for j, pose in enumerate(poses):
            iou = overlap(person, pose)
            if iou >= 0.40:
                pairs.append((iou, i, j))
    matched, used = set(), set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in matched and j not in used:
            matched.add(i)
            used.add(j)
    return [people[i] for i in sorted(matched)] if matched else people


class VestVerifier:
    def __init__(self):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.model = ort.InferenceSession(str(WORK / "safetyvision_download.onnx"), options,
                                          providers=["CPUExecutionProvider"])
        self.input_name = self.model.get_inputs()[0].name
        names = literal_eval(self.model.get_modelmeta().custom_metadata_map["names"])
        by_name = {v.lower(): k for k, v in names.items()}
        self.gear_classes = ((by_name["hardhat"], by_name["no-hardhat"]),
                             (by_name["safety vest"], by_name["no-safety vest"]))
        self.classes = len(names)

    def detect_gear(self, image):
        tensor = benchmark.preprocess(image).numpy()
        prediction = self.model.run(None, {self.input_name: tensor})[0]
        return benchmark.non_max_suppression(benchmark.torch.from_numpy(prediction), conf_thres=0.15,
                    iou_thres=0.50, nc=self.classes, classes=[c for pair in self.gear_classes for c in pair])[0].numpy()

    def confirm(self, image, candidates):
        if not candidates:
            return []
        found = self.detect_gear(image)
        return [b for b in candidates if matching_score(b, found, self.gear_classes[1][0], 0.30) >= 0.40]


def matching_score(box, detections, class_id, min_iou):
    return max((other[4] for other in detections
                if other[5] == class_id and overlap(box, other) >= min_iou), default=0.)


def confirmed_gear(gear, reverse, auxiliary, class_pairs, helmet_conf):
    confirmed = []
    for box in gear:
        cls = int(box[5])
        yes, no = class_pairs[cls]
        positive = matching_score(box, auxiliary, yes, 0.30)
        negative = matching_score(box, auxiliary, no, 0.30)
        if negative >= 0.50 and negative >= positive:
            continue
        if cls == 0:
            flip = matching_score(box, reverse, cls, 0.45)
            strong = min(box[4], flip) >= max(0.65, helmet_conf)
            extent = max(box[2]-box[0], box[3]-box[1])
            small = extent <= 50
            small_agreement = (small and min(box[4], flip) >= max(0.50, helmet_conf)
                               and positive >= 0.40 and negative < 0.35)
            if strong or small_agreement or (flip >= 0.35 and positive >= 0.70):
                confirmed.append(box)
            elif extent <= 96 and positive >= 0.70 and box[4] >= max(0.25, helmet_conf - 0.15) and negative < 0.35:
                # Two independent detectors agree on position; use the lower
                # supporting confidence to avoid treating either as certainty.
                recovered = box.copy()
                recovered[4] = min(positive, (box[4] + positive) / 2)
                confirmed.append(recovered)
        elif positive >= 0.40:
            confirmed.append(box)
    return confirmed


def confirm_distant_helmets(image, people, gear, confirmed, forward, verifier, helmet_conf):
    # Give a small head enough pixels for a second view. Pack up to four
    # workers into one inference, then map accepted boxes back to the frame.
    helmets = [b for b in confirmed if b[5] == 0]
    pending = []
    for person in people:
        x, y, X, Y = person[:4]
        w, h = X-x, Y-y
        if not (40 <= h <= 150 and 12 <= w <= 90 and person[4] >= .50):
            continue
        if any(x <= (b[0]+b[2])/2 <= X and y-.08*h <= (b[1]+b[3])/2 <= y+.28*h for b in helmets):
            continue
        pending.append(person)
    if not pending:
        return []
    atlas = np.full_like(image, 114)
    tiles = []
    for i, person in enumerate(sorted(pending, key=lambda b: -b[4])[:4]):
        x, y, X, Y = person[:4]
        side = int(np.clip(.9*(Y-y), 64, 160))
        left = int(np.clip((x+X-side)/2, 0, image.shape[1]-side))
        top = int(np.clip(y-.32*side, 0, image.shape[0]-side))
        tx, ty = i%2*320, i//2*320
        atlas[ty:ty+320,tx:tx+320] = cv2.resize(image[top:top+side,left:left+side], (320,320))
        tiles.append((person, left, top, side, tx, ty))
    primary = benchmark.detect(forward, atlas, .25).numpy()
    if not any(b[5] == 0 for b in primary):
        return []
    auxiliary = verifier.detect_gear(atlas)
    yes, no = verifier.gear_classes[0]
    recovered = []
    full = [b for b in gear if b[5] == 0]
    for person, left, top, side, tx, ty in tiles:
        x, y, X, Y = person[:4]
        for b in primary:
            if b[5] != 0 or b[4] < helmet_conf or not (tx <= b[0] < b[2] <= tx+320 and ty <= b[1] < b[3] <= ty+320):
                continue
            mapped = b.copy()
            mapped[:4] = (b[:4]-[tx,ty,tx,ty])*(side/320)+[left,top,left,top]
            cx, cy = (mapped[:2]+mapped[2:4])/2
            if not (x <= cx <= X and y-.08*(Y-y) <= cy <= y+.25*(Y-y)
                    and max(mapped[2:4]-mapped[:2]) <= 38):
                continue
            pos = matching_score(b, auxiliary, yes, .35)
            neg = matching_score(b, auxiliary, no, .25)
            full_score = matching_score(mapped, full, 0, .25)
            if neg >= .30 or not (pos >= .40 or (pos >= .18 and full_score >= .25)):
                continue
            if not any(overlap(mapped, other) >= .30 for other in helmets + recovered):
                recovered.append(mapped)
            break
    return recovered


def verify_candidates(image, boxes, forward, pose_model, helmet_conf, vest_conf=VEST_CONF, *, vest_verifier=None):
    people = person_boxes(boxes)
    if len(people) > 1:
        result = pose_model.predict(image, imgsz=640, device="cpu", conf=0.35,
                                    iou=0.45, verbose=False)[0]
        people = corroborate_people(people, result.boxes.data.numpy())
    thresholds = (max(0.25, helmet_conf - 0.05), max(0.25, vest_conf - 0.05))
    if vest_verifier is not None:
        thresholds = (max(0.25, helmet_conf - 0.15), thresholds[1])
    gear = [b for b in boxes if b[5] in (0, 1) and b[4] >= thresholds[int(b[5])]]
    if vest_verifier is not None:
        reverse = []
        if any(b[5] == 0 for b in gear):
            flipped = np.ascontiguousarray(image[:, ::-1])
            reverse = benchmark.detect(forward, flipped, 0.25).numpy().copy()
            reverse[:, [0, 2]] = image.shape[1] - reverse[:, [2, 0]]
        auxiliary = vest_verifier.detect_gear(image) if gear else []
        confirmed = confirmed_gear(gear, reverse, auxiliary, vest_verifier.gear_classes, helmet_conf)
        return people + confirmed + confirm_distant_helmets(image, people, gear, confirmed, forward,
                                                           vest_verifier, helmet_conf)
    verified = []
    if gear:
        flipped = np.ascontiguousarray(image[:, ::-1])
        reverse = benchmark.detect(forward, flipped, min(thresholds)).numpy().copy()
        reverse[:, [0, 2]] = image.shape[1] - reverse[:, [2, 0]]
        for box in gear:
            scores = [alt[4] for alt in reverse if alt[5] == box[5]
                      and alt[4] >= thresholds[int(box[5])] and overlap(box, alt) >= 0.45]
            if scores:
                box = box.copy()
                box[4] = min(box[4], max(scores))
                verified.append(box)
    return people + verified


@dataclass
class PPETrack:
    box: np.ndarray
    hits: deque = field(default_factory=lambda: deque(maxlen=7))
    strong_small_hits: deque = field(default_factory=lambda: deque(maxlen=4))
    confirmed: bool = False
    misses: int = 0
    last_seen: float = 0.0


class PPEOverlay:
    def __init__(self, helmet_conf, vest_conf):
        self.thresholds = (helmet_conf, vest_conf)
        self.tracks = []

    def update(self, boxes, now):
        visible = [b for b in boxes if b[5] == 2]
        gear = [b for b in boxes if int(b[5]) in (0, 1)]
        # A crop verification on CPU can take longer than the usual expiry.
        # Keep small-helmet history through two missed samples but suppress
        # stale display coordinates until a fresh observation matches again.
        def still_current(track):
            age = now - track.last_seen
            if age <= .30:
                return True
            box = track.box
            if age > 3.0 or box[5] != 0 or max(box[2:4]-box[:2]) > 38:
                return False
            return track.misses < 2 or any(b[5] == 0 and b[4] >= self.thresholds[0]
                                           and overlap(box, b) >= .35 for b in gear)
        self.tracks = [t for t in self.tracks if still_current(t)]
        candidates = []
        for i, track in enumerate(self.tracks):
            cls = int(track.box[5])
            threshold = self.thresholds[cls] - (0.05 if track.confirmed else 0)
            for j, box in enumerate(gear):
                if box[5] == cls and box[4] >= threshold:
                    iou = overlap(track.box, box)
                    if iou >= 0.35:
                        candidates.append((iou, i, j))
        matches, used = {}, set()
        for _, i, j in sorted(candidates, reverse=True):
            if i not in matches and j not in used:
                matches[i] = j
                used.add(j)
        retained = []
        for i, track in enumerate(self.tracks):
            matched = i in matches
            track.hits.append(matched)
            if matched:
                box = gear[matches[i]]
                track.box = box.copy()
                track.last_seen, track.misses = now, 0
                track.strong_small_hits.append(box[5] == 0 and box[4] >= .75
                                               and max(box[2:4]-box[:2]) <= 38)
                track.confirmed |= sum(track.hits) >= 5 or sum(track.strong_small_hits) >= 3
            else:
                track.strong_small_hits.append(False)
                track.misses += 1
            if track.misses <= 2:
                retained.append(track)
                if track.confirmed and now - track.last_seen <= .30:
                    visible.append(track.box)
        for j, box in enumerate(gear):
            if j not in used and box[4] >= self.thresholds[int(box[5])]:
                track = PPETrack(box.copy(), last_seen=now)
                track.hits.append(True)
                track.strong_small_hits.append(box[5] == 0 and box[4] >= .75
                                               and max(box[2:4]-box[:2]) <= 38)
                retained.append(track)
        self.tracks = retained
        return visible


def open_camera(index):
    if sys.platform == "win32":
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)
    elif sys.platform == "darwin":
        backends = (cv2.CAP_AVFOUNDATION, cv2.CAP_ANY)
    else:
        backends = (cv2.CAP_V4L2, cv2.CAP_ANY)
    for api in backends:
        camera = cv2.VideoCapture(index, api)
        if camera.isOpened():
            ok, frame = camera.read()
            if ok and frame is not None:
                return camera, frame
        camera.release()
    raise RuntimeError("카메라 입력을 열 수 없습니다. 카메라를 사용하는 다른 앱을 닫고 다시 실행하세요.")


def letterbox(frame):
    h, w = frame.shape[:2]
    scale = min(640 / w, 640 / h)
    width, height = round(w * scale), round(h * scale)
    left, top = (640 - width) // 2, (640 - height) // 2
    image = np.full((640, 640, 3), 114, np.uint8)
    image[top:top+height, left:left+width] = cv2.resize(frame, (width, height))
    return image, width, height, left, top


def glass_markers(visible):
    people = [b for b in visible if b[5] == 2]
    markers = [(p, {}) for p in people]
    for box in visible:
        cls = int(box[5])
        if cls == 2:
            continue
        center = (box[:2] + box[2:4]) / 2
        choices = []
        for index, (person, _) in enumerate(markers):
            size = np.maximum(person[2:4] - person[:2], 1)
            x, y = (center - person[:2]) / size
            low, high, expected = (-0.15, 0.48, 0.13) if cls == 0 else (0.10, 0.91, 0.45)
            # A partial person box can stop at the temple while the helmet
            # still overlaps it. Keep the margin narrow when people compete.
            margin = 0.12 if cls == 0 and len(people) == 1 else 0.04
            if -margin <= x <= 1 + margin and low <= y <= high:
                choices.append(((x - 0.5)**2 + (y - expected)**2, index))
        if choices:
            items = markers[min(choices)[1]][1]
            if cls not in items or box[4] > items[cls][4]:
                items[cls] = box
    return markers


@lru_cache(maxsize=64)
def _gear_badge(mask, em):
    # Rasterize at 3x once; live frames only blend the small cached tile.
    s = 3
    size = em * s
    font = ImageFont.truetype(str(Path(os.environ.get("WINDIR", "C:/Windows"))
                                  / "Fonts" / "malgunbd.ttf"), size)
    groups = [(i, name) for i, name in enumerate(("안전모", "조끼")) if mask & (1 << i)]
    groups = groups or [(2, "미확인")]
    pad = round(.57 * size)
    gap = round(.20 * size)
    icon = round(.98 * size)
    divider = round(.63 * size)
    height = round(1.83 * size)
    width = pad*2 + sum(icon + gap + round(font.getlength(t)) for _, t in groups) + divider*(len(groups)-1)
    # Separate the optical rim from the smoked glass. Only the inside of the
    # lens refracts the video; pixels around the halo stay in focus.
    inset = 3*s
    boundary = (inset, inset, width-1-inset, height-1-inset)
    radius = round(.40*size)
    mask_img = Image.new("L", (width, height))
    ImageDraw.Draw(mask_img).rounded_rectangle(boundary, radius=radius, fill=255)
    yy, xx = np.mgrid[0:height, 0:width]
    u, v = xx/width, yy/height
    gleam = np.exp(-((u+.35*v-.29)/.22)**2)
    gradient = np.stack((23+37*(1-v)+20*gleam, 42+42*(1-v)+22*gleam,
                         76+39*(1-v)+22*gleam, 152+30*v), axis=-1).astype(np.uint8)
    pane = Image.fromarray(gradient)
    pane.putalpha(Image.fromarray((gradient[:,:,3]*(np.asarray(mask_img)/255)).astype(np.uint8)))
    rim = Image.new("L", (width, height))
    ImageDraw.Draw(rim).rounded_rectangle(boundary, radius=radius, outline=215, width=2*s)
    tile = Image.new("RGBA", (width, height), (83, 200, 255, 0))
    tile.putalpha(rim.filter(ImageFilter.GaussianBlur(1.65*s)))
    tile = Image.alpha_composite(tile, pane)
    d = ImageDraw.Draw(tile)
    d.rounded_rectangle(boundary, radius=radius, outline=(167, 222, 255, 222), width=s)
    d.line((inset+radius, inset, width*.41, inset), fill=(236, 253, 255), width=s)
    d.line((width*.72, height-1-inset, width-inset-radius, height-1-inset),
           fill=(137, 233, 255), width=s)
    x = pad
    for j, (kind, label) in enumerate(groups):
        if j:
            mid = x + divider//2
            d.line((mid+2*s, height*.31, mid-2*s, height*.69), fill=(175, 217, 243, 175), width=s)
            x += divider
        y = (height-icon)//2
        unit = icon/24
        def pts(coords):
            return [(round(x+a*unit), round(y+b*unit)) for a,b in coords]
        def line(coords, color, thick=1.65):
            d.line(pts(coords), fill=color, width=max(1,round(unit*thick)), joint="curve")
        if kind == 0:
            ink = (168, 249, 255)
            d.arc(pts([(3,5),(21,25)]), 180, 360, fill=ink, width=round(unit*1.9))
            line([(10,10),(10,4),(14,4),(14,10)], ink)
            line([(2,15),(22,15),(22,18),(2,18),(2,15)], ink)
        elif kind == 1:
            ink = (255, 224, 161)
            line([(6,3),(9,3),(12,8),(15,3),(18,3),(18,7),(21,11),
                  (21,21),(3,21),(3,11),(6,7),(6,3)], ink, 1.85)
            for coords in [[(12,8),(12,21)],[(4,12),(10,15)],[(14,15),(20,12)]]:
                line(coords, ink, 1.45)
        else:
            ink = (200, 211, 215)
            d.ellipse(pts([(2,2),(22,22)]), outline=ink, width=round(unit*1.65))
            line([(8.6,9),(10,7),(13.6,7),(15.2,9),(14.6,11),(12,13),(12,14.5)],ink)
            d.ellipse(pts([(11,16.5),(13,18.5)]), fill=ink)
        x += icon + gap
        d.text((x, height/2+s), label, font=font, anchor="lm", fill=(20, 46, 71, 210))
        d.text((x, height/2), label, font=font, anchor="lm", fill=(247, 253, 255))
        x += round(font.getlength(label))
    tile = tile.resize((round(width/s), round(height/s)), Image.Resampling.LANCZOS)
    rgba = np.asarray(tile).astype(np.uint16)
    a = rgba[:, :, 3:4]
    lens = np.asarray(mask_img.resize(tile.size, Image.Resampling.LANCZOS)).astype(np.uint16)[:,:,None]
    return rgba[:, :, 2::-1]*a, 255-a, lens


def draw_glass(frame, markers, width, height, left, top):
    h, w = frame.shape[:2]
    if not markers:
        return []
    em = max(18, round(min(h, w) * .048))
    padding = max(3, round(em / 4))
    def screen_box(box):
        return np.rint((box[:4] - np.array([left, top, left, top])) *
                       np.array([w/width, h/height, w/width, h/height])).astype(int)

    def shared_area(a, b):
        return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))

    heads = []
    for person, items in markers:
        if 0 in items:
            heads.append(screen_box(items[0]))
        else:
            x, y, X, Y = screen_box(person)
            mid = (x + X) // 2
            radius = max(1, (X - x) // 6)
            heads.append((mid-radius, y, mid+radius, y+max(1, (Y-y)//4)))
    occupied = []
    screen_people = [screen_box(person) for person, _ in markers]
    for index in sorted(range(len(markers)), key=lambda i: markers[i][0][0]):
        person, items = markers[index]
        tint, through, lens = _gear_badge(int(0 in items) + 2*int(1 in items), em)
        bh, bw = through.shape[:2]
        x, y, X, Y = screen_box(person)
        hx, hy, hX, hY = heads[index]
        cx = (x + X) // 2
        above = min(y, hy) - bh - padding
        side_y = max(y, (hy+hY-bh)//2)
        head_cx = (hx+hX)//2
        positions = [(head_cx-bw//2, hy-bh-padding), (cx-bw//2, above),
                     (head_cx-bw//2, hy-bh-2*padding),
                     (min(hX+padding,w-bw), hy-bh-padding), (hx-bw-padding, hy-bh-padding),
                     (hX+padding, side_y), (hx-bw-padding, side_y),
                     (cx-bw//2, hY+padding), (cx-bw//2, above-bh-padding),
                     (cx-bw//2, Y+padding)]
        # Slide along the same overhead row before moving down toward a face.
        for delta in (.12, -.12, .25, -.25, .4, -.4):
            positions.append((head_cx-bw//2+round(delta*bw), hy-bh-padding))
        boxes = []
        for px, py in positions:
            px = int(np.clip(px, 0, max(0, w-bw)))
            py = int(np.clip(py, 0, max(0, h-bh)))
            boxes.append((px, py, px+bw, py+bh))
        def layout_cost(b):
            # An off-centre badge over a neighbour reads as that neighbour's.
            dx = (b[0]+b[2])*.5-head_cx
            dy = b[3]-(hy-padding)
            bystander = sum(shared_area(b,screen_people[j]) for j in range(len(markers)) if j != index)
            below = 2*dy*dy if b[1] >= hY else 0
            return (sum(shared_area(b,r) for r in occupied),
                    sum(shared_area(b,r) for r in heads), dx*dx+dy*dy+below+3*bystander)
        rect = min(boxes, key=layout_cost)
        occupied.append(rect)
        px, py, right, bottom = rect
        roi = frame[py:bottom, px:right]
        rh, rw = roi.shape[:2]
        soft = cv2.GaussianBlur(roi, (7,7), 1.7)
        mix = lens[:rh,:rw]
        glass = (soft*mix + roi*(255-mix) + 127) // 255
        roi[:] = (tint[:rh,:rw] + glass * through[:rh,:rw] + 127) // 255
    return occupied


def annotate(frame, forward, overlay, pose_model, vest_verifier):
    image, width, height, left, top = letterbox(frame)
    boxes = benchmark.detect(forward, image, 0.25).numpy()
    boxes = verify_candidates(image, boxes, forward, pose_model, *overlay.thresholds,
                              vest_verifier=vest_verifier)
    visible = overlay.update(boxes, time.monotonic())
    draw_yolo_boxes(frame, visible, width, height, left, top)


def draw_yolo_boxes(frame, visible, width, height, left, top):
    h, w = frame.shape[:2]
    for x1, y1, x2, y2, score, cls in visible:
        x1, x2 = np.clip(np.rint((np.array([x1, x2]) - left) * w / width), 0, w-1).astype(int)
        y1, y2 = np.clip(np.rint((np.array([y1, y2]) - top) * h / height), 0, h-1).astype(int)
        if x2 <= x1 or y2 <= y1:
            continue
        k = int(cls)
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS[k], 2)
        cv2.putText(frame, f"{NAMES[k]} {score:.2f}", (x1, max(18, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[k], 2, cv2.LINE_AA)


def save_metrics(path, rows, info):
    path.mkdir(parents=True, exist_ok=False)
    fields = ("frame", "capture_ms", "detect_draw_ms", "display_call_ms", "loop_ms")
    with (path / "frames.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
    timings = np.array(rows)[:, 1:]
    info.update(frames=len(rows), fps=1000 / timings[:, -1].mean(),
                median_ms=dict(zip(fields[1:], np.median(timings, axis=0).tolist())),
                p95_ms=dict(zip(fields[1:], np.percentile(timings, 95, axis=0).tolist())))
    (path / "summary.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--detail", action="store_true", help="Add runtime statistics above the detection boxes")
    parser.add_argument("--precision", choices=("INT8", "FP32"), default="INT8")
    parser.add_argument("--vest-conf", type=float, default=VEST_CONF, help="Vest-only display threshold")
    parser.add_argument("--helmet-conf", type=float, default=HELMET_CONF, help="Helmet-only display threshold")
    parser.add_argument("--measure", type=int, default=0, help="Number of frames after warm-up")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(not 0.25 <= threshold <= 1 for threshold in (args.helmet_conf, args.vest_conf)):
        parser.error("PPE thresholds must be between 0.25 and 1")
    if args.measure < 0 or (bool(args.measure) != bool(args.output)):
        parser.error("--measure requires a positive frame count and --output")
    if args.output and args.output.exists():
        parser.error("Use a new output directory")
    benchmark.configure()
    name = f"OpenVINO {args.precision}"
    forward = benchmark.backend(name)
    pose_model = YOLO(WORK / "yolo11n-pose.pt")
    vest_verifier = VestVerifier()
    overlay = PPEOverlay(args.helmet_conf, args.vest_conf)
    camera, frame = open_camera(args.camera)
    try:
        h, w = frame.shape[:2]
        info = dict(model=name, camera_index=args.camera, backend=camera.getBackendName(),
                    width=w, height=h, input_size=640, threads=4, confidence=0.25, nms_iou=0.70,
                    warmup=12, helmet_conf=args.helmet_conf, vest_conf=args.vest_conf,
                    overlay_rule="5 of 7 matches or 3 of 4 high-confidence small helmets; display hold <=2 misses and <=0.30s",
                    bbox_coordinates="original webcam frame",
                    scope="read() through imshow() and waitKey(1); excludes sensor and physical display latency")
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
        history, rows = deque(maxlen=30), []
        count = 0
        while True:
            start = time.perf_counter_ns()
            ok, frame = camera.read()
            captured = time.perf_counter_ns()
            if not ok or frame is None:
                raise RuntimeError("웹캠에서 프레임을 읽지 못했습니다.")
            annotate(frame, forward, overlay, pose_model, vest_verifier)
            fps = f"{1000 * len(history) / sum(history):.1f} FPS" if history else "Starting"
            if args.detail:
                text = f"{args.precision} | {fps} | Helmet {args.helmet_conf:.2f} / Vest {args.vest_conf:.2f} | 5/7 | Q: close"
                cv2.rectangle(frame, (0, 0), (w, 30), (35, 35, 35), -1)
                cv2.putText(frame, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
            painted = time.perf_counter_ns()
            cv2.imshow(TITLE, frame)
            key = cv2.waitKey(1) & 255
            end = time.perf_counter_ns()
            elapsed = (end - start) / 1e6
            history.append(elapsed)
            count += 1
            if args.measure and count > 12:
                rows.append((count-12, (captured-start)/1e6, (painted-captured)/1e6, (end-painted)/1e6, elapsed))
                if len(rows) == args.measure:
                    save_metrics(args.output, rows, info)
                    break
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
