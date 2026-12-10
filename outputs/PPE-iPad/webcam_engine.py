"""Run the desktop webcam's detector, verifiers, overlay and renderer on browser frames."""
import os
import sys
import time
from collections import deque

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
team = Path(sys.executable).resolve().parent.parent
sys.path.insert(0, str(team / "outputs"))
import webcam_demo as demo
from ensemble import GearEnsemble
from helmet_appearance import HelmetAppearance


def shift_helmet(box, previous, gray):
    cv = demo.cv2
    height, width = gray.shape
    x, y, r, b = box[:4].round().astype(int)
    x, y, r, b = max(0,x), max(0,y), min(width,r), min(height,b)
    if min(r-x, b-y) < 8:
        return False
    patch = previous[y:b, x:r]
    if patch.std() < 9:
        return False
    pad = min(72, max(10, max(r-x, b-y)//2))
    left, top = max(0,x-pad), max(0,y-pad)
    region = gray[top:min(height,b+pad), left:min(width,r+pad)]
    scores = cv.matchTemplate(region, patch, cv.TM_CCOEFF_NORMED)
    _, quality, _, (dx, dy) = cv.minMaxLoc(scores)
    if quality >= .76:
        box[[0,2]] += left + dx - x
        box[[1,3]] += top + dy - y
        return True
    return False


class CountingOverlay(demo.PPEOverlay):
    # Allow verified detections to reconnect across a slow inference. Display an
    # unobserved position for at most two updates, with a separate wall-clock cap.
    MATCH_SECONDS = 1.25
    HOLD_SECONDS = 0.65

    def __init__(self, live):
        super().__init__(demo.HELMET_CONF, demo.VEST_CONF)
        self.live = live
        self.previous_gray = None
        self.visual_matches = set()
        self.verified_helmets = set()
        self.paired_gear = set()
        self.last_helmet_seen = -float('inf')
        self.edge_confirmed = set()
        self.last_edge_check = -float('inf')
        self.frame_bounds = None
        self.model_helmets = []

    def at_edge(self, box):
        left, top, right, bottom = self.frame_bounds
        return min(box[0]-left, box[1]-top, right-box[2], bottom-box[3]) < 12

    def follow_helmets(self, image, now):
        cv = demo.cv2
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        previous, self.previous_gray = self.previous_gray, gray
        self.visual_matches.clear()
        if previous is None:
            return
        for track in self.tracks:
            if track.box[5] != 0 or now - track.last_seen > self.MATCH_SECONDS:
                continue
            if shift_helmet(track.box, previous, gray):
                self.visual_matches.add(id(track))

    def live_boxes(self, boxes, now):
        people = [b for b in boxes if b[5] == 2]
        gear = [b for b in boxes if b[5] in (0, 1)]
        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.MATCH_SECONDS]
        pairs = []
        for i, track in enumerate(self.tracks):
            kind = int(track.box[5])
            floor = self.thresholds[kind] - (.05 if track.confirmed else 0)
            for j, box in enumerate(gear):
                if box[5] == kind and (box[4] >= floor or id(box) in self.verified_helmets):
                    overlap = demo.overlap(track.box, box)
                    if overlap >= .30:
                        pairs.append((overlap, i, j))
        used_tracks, used_boxes = set(), set()
        for _, i, j in sorted(pairs, reverse=True):
            if i in used_tracks or j in used_boxes:
                continue
            track = self.tracks[i]
            track.box = gear[j].copy()
            track.last_seen = now
            track.misses = 0
            track.hits.append(True)
            hits = list(track.hits)
            track.confirmed |= sum(hits[-5:]) >= 3 or (
                track.box[5] == 0 and (track.box[4] >= .70 or id(gear[j]) in self.verified_helmets)
                and hits[-2:] == [True, True])
            track.confirmed |= id(gear[j]) in self.paired_gear
            track.confirmed |= id(gear[j]) in self.edge_confirmed
            track.paired = id(gear[j]) in self.paired_gear
            used_tracks.add(i)
            used_boxes.add(j)
        for i, track in enumerate(self.tracks):
            if i not in used_tracks:
                track.misses += 1
                track.hits.append(False)
        self.tracks = [t for t in self.tracks if t.misses <= 2]
        for j, box in enumerate(gear):
            if j not in used_boxes and (box[4] >= self.thresholds[int(box[5])] or id(box) in self.verified_helmets):
                track = demo.PPETrack(box.copy(), last_seen=now)
                track.paired = id(box) in self.paired_gear
                track.confirmed = track.paired or id(box) in self.edge_confirmed
                track.hits.append(True)
                self.tracks.append(track)
        return people + [t.box for t in self.tracks if t.confirmed
                         and (not t.misses or t.box[5] != 0 or self.frame_bounds is None or not self.at_edge(t.box))
                         and (not t.paired or not t.misses or id(t) in self.visual_matches) and (
            now - t.last_seen <= self.HOLD_SECONDS or id(t) in self.visual_matches)]

    def update(self, boxes, now):
        if self.live:
            visible = self.live_boxes(boxes, now)
            if any(t.confirmed and not t.misses and t.box[5] == 0 for t in self.tracks):
                self.last_helmet_seen = now
        else:
            visible = [b for b in boxes if b[5] == 2 or b[4] >= self.thresholds[int(b[5])]
                       or id(b) in self.verified_helmets]
        self.verified_helmets.clear()
        self.paired_gear.clear()
        self.edge_confirmed.clear()
        self.counts = [sum(int(b[5]) == k for b in visible) for k in range(3)]
        self.visible = [b.copy() for b in visible]
        return visible


class WebcamEngine:
    def __init__(self):
        demo.benchmark.configure()
        self.forward = demo.benchmark.backend("OpenVINO INT8")
        self.pose = demo.YOLO(demo.WORK / "yolo11n-pose.pt")
        self.verifier = demo.VestVerifier()
        self.sessions = {}
        self.external = None
        self.helmet_models = {}
        self.body_forward = demo.benchmark.backend("OpenVINO INT8")
        self.body_detector = GearEnsemble(demo)

    @staticmethod
    def body_boxes(raw,external,detector):
        people = demo.person_boxes([b for b in raw if b[5] == 2 and b[4] >= .50])
        vests = []
        for vest in (b for b in raw if b[5] == 1):
            agreed = any(b[5] == 1 and b[4] >= .35 and demo.overlap(b,vest) >= .40 for b in external)
            cx,cy = (vest[:2]+vest[2:4])*.5
            on_person = any(p[0]<=cx<=p[2] and p[1]<=cy<=p[3] for p in people)
            if (vest[4] >= .30 and agreed) or (vest[4] >= .78 and on_person):
                vests.append(vest)
        body = detector.combine(people, sorted(vests,key=lambda b:-b[4]))
        for vest in (b for b in external if b[5] == 1 and b[4] >= .65):
            if any(b[5]==1 and demo.overlap(vest,b)>=.40 for b in raw):
                body = detector.combine(body,[vest])
        return body

    def annotate(self, frame, overlay, combined):
        if not combined:
            demo.annotate(frame, self.forward, overlay, self.pose, self.verifier)
            return
        if self.external is None:
            self.external = GearEnsemble(demo)
        image, width, height, left, top = demo.letterbox(frame)
        raw = demo.benchmark.detect(self.forward, image, .25).numpy()
        original = demo.verify_candidates(image, raw, self.forward, self.pose, demo.HELMET_CONF, demo.VEST_CONF,
                                          vest_verifier=self.verifier)
        original = [b for b in original if b[5] == 2 or b[4] >= overlay.thresholds[int(b[5])]]
        cuts = (.55, .75)
        external = self.external.detect(image)
        extra = [b for b in external if b[4] >= cuts[int(b[5])]]
        if combined in ('helmet-trial', 'helmet-26', 'loose-helmet'):
            directory = Path(__file__).resolve().parent / 'models'
            if 'h' not in self.helmet_models:
                self.helmet_models['h'] = GearEnsemble(demo, directory / 'best_helmet_100epoch_26s.ts', helmet_only=True)
            predictions = {'h': self.helmet_models['h'].detect(image)}
            rule, minimum = '26s', .75
            if combined == 'helmet-trial':
                if 's' not in self.helmet_models:
                    self.helmet_models['s'] = GearEnsemble(demo, directory / 'best_ppe_yolo11s.ts')
                predictions['s'] = self.helmet_models['s'].detect(image)
                rule, minimum = 'agreement', .45
            extra = [b for b in extra if b[5] == 1]
            extra.extend(self.external.helmet_candidates(predictions, rule, minimum))
            if combined == 'loose-helmet':
                if 'loose' not in self.helmet_models:
                    self.helmet_models['loose'] = GearEnsemble(demo, directory / 'loose-helmet.ts', helmet_only=True)
                if overlay.live:
                    overlay.follow_helmets(image, time.monotonic())
                loose = self.helmet_models['loose'].detect(image)
                strong_helmets = [b for b in original + extra if b[5] == 0] + [b for b in loose if b[4] >= .70]
                def intersects_gear(a, b):
                    size = demo.np.minimum(a[2:4], b[2:4]) - demo.np.maximum(a[:2], b[:2])
                    area = min((a[2:4]-a[:2]).prod(), (b[2:4]-b[:2]).prod())
                    return demo.np.maximum(size, 0).prod() >= .10 * max(area, 1)
                extra.extend(b for b in external if b[5] == 1 and .55 <= b[4] < .75
                             and any(intersects_gear(b,h) for h in strong_helmets))
                weak_vests = [b for b in external if b[5] == 1 and .40 <= b[4] < .55
                              and any(intersects_gear(b,h) for h in strong_helmets)]
                if weak_vests:
                    flipped = self.external.detect(demo.np.ascontiguousarray(image[:, ::-1]))
                    flipped[:, [0,2]] = image.shape[1] - flipped[:, [2,0]]
                    extra.extend(b for b in flipped if b[5] == 1 and b[4] >= .55
                                 and any(demo.overlap(b,v) >= .50 for v in weak_vests))
                vests = [b for b in original + extra if b[5] == 1]
                for box in loose:
                    supported = (overlay.live and box[4] >= .45 and any(
                        t.confirmed and t.box[5] == 0 and time.monotonic() - t.last_seen <= overlay.MATCH_SECONDS
                        and demo.overlap(t.box, box) >= .45 for t in overlay.tracks))
                    if box[4] >= .70 or supported or (box[4] >= .40 and any(intersects_gear(box,v) for v in vests)):
                        extra.append(box)
                unmatched = [v for v in vests if not any(
                    b[5] == 0 and intersects_gear(b,v) for b in original + extra)]
                if unmatched:
                    model = self.helmet_models['loose']
                    mirror = model.detect(demo.np.ascontiguousarray(image[:, ::-1]))
                    mirror[:, [0,2]] = image.shape[1] - mirror[:, [2,0]]
                    candidates = [b for b in mirror if b[4] >= .25 and
                                  any(intersects_gear(b,v) for v in unmatched)]
                    rotated = None
                    for candidate in candidates:
                        evidence = list(loose)
                        if not any(demo.overlap(candidate,b) >= .45 for b in evidence):
                            if rotated is None:
                                rotated = model.detect(demo.np.ascontiguousarray(image[::-1, ::-1]))
                                rotated[:, :4] = 640 - rotated[:, [2,3,0,1]]
                            evidence.extend(rotated)
                        matches = [b for b in evidence if demo.overlap(candidate,b) >= .45]
                        if matches:
                            box = max([candidate, *matches], key=lambda b: b[4])
                            if box[4] >= .30:
                                extra.append(box)
                                overlay.verified_helmets.add(id(box))
                if overlay.live:
                    for helmet in original + extra:
                        if helmet[5] != 0 or (helmet[4] < .70 and id(helmet) not in overlay.verified_helmets):
                            continue
                        for vest in vests:
                            if vest[4] >= .55 and intersects_gear(helmet, vest):
                                overlay.paired_gear.update((id(helmet), id(vest)))
        merged = self.external.combine(original, extra)
        if combined == 'loose-helmet' and overlay.live:
            overlay.frame_bounds = (left, top, left+width, top+height)
            now = time.monotonic()
            recent = now - overlay.last_helmet_seen <= 3
            helmets = [b for b in merged if b[5] == 0]
            proposals = [b for b in list(loose) + list(predictions['h']) if b[4] >= .30 and
                         (overlay.at_edge(b) or recent)]
            # Recheck the current pixels on a shifted, slightly smaller input grid.
            # Padding introduces no mirrored helmet outside the real camera image.
            weak_edge = any(overlay.at_edge(b) and not any(
                h[4] >= .75 and demo.overlap(h,b) >= .45 for h in helmets) for b in proposals)
            if (not helmets and (recent or proposals or now-overlay.last_edge_check >= .8)) or weak_edge:
                overlay.last_edge_check = now
                side, pad = 576, 32
                inset = demo.np.full_like(image, 114)
                inset[pad:pad+side,pad:pad+side] = demo.cv2.resize(image,(side,side))
                checked = self.helmet_models['loose'].detect(inset)
                checked[:, :4] = (checked[:, :4]-pad)*(640/side)
                for b in checked:
                    b[:4] = demo.np.clip(b[:4], [left,top,left,top], [left+width,top+height]*2)
                    if min(b[2]-b[0], b[3]-b[1]) < 6 or not (recent or overlay.at_edge(b)):
                        continue
                    agrees = any(demo.overlap(b,p) >= .45 for p in proposals)
                    if b[4] >= .75 or (agrees and b[4] >= .40):
                        match = next((h for h in helmets if demo.overlap(h,b) >= .40), None)
                        if match is None:
                            merged.append(b)
                            helmets.append(b)
                            match = b
                        overlay.edge_confirmed.add(id(match))
            for h in helmets:
                strong_specialist = any(b[4] >= .82 and demo.overlap(b,h) >= .65 for b in predictions['h'])
                if strong_specialist or (h[4] >= .75 and (recent or overlay.at_edge(h))):
                    overlay.edge_confirmed.add(id(h))
            overlay.model_helmets = [h.copy() for h in helmets if h[4] >= .65]
        shown = overlay.update(merged, time.monotonic())
        demo.draw_yolo_boxes(frame, shown, width, height, left, top)

    def desktop_helmets(self, frame):
        image,w,h,x,y = demo.letterbox(frame)
        directory = Path(__file__).resolve().parent / 'models'
        for key,name in [('h','best_helmet_100epoch_26s.ts'),('loose','loose-helmet.ts')]:
            if key not in self.helmet_models:
                self.helmet_models[key] = GearEnsemble(demo,directory/name,helmet_only=True)
        dedicated = self.helmet_models['h'].detect(image)
        loose = self.helmet_models['loose'].detect(image)
        found = []
        for group,other in ((dedicated,loose),(loose,dedicated)):
            for box in group:
                corroborated = any(b[4]>=.30 and demo.overlap(box,b)>=.45 for b in other)
                clipped = min(box[0]-x,box[1]-y,x+w-box[2],y+h-box[3]) < 6
                small = max(box[2]-box[0],box[3]-box[1]) < .16*max(w,h)
                suspect = small and (clipped or box[1] > y+.80*h)
                if (box[4]>=.75 and not suspect) or (box[4]>=.47 and corroborated):
                    found = self.body_detector.combine(found,[box])
        if not found and any(b[4]>=.35 for b in loose):
            reverse = self.helmet_models['loose'].detect(demo.np.ascontiguousarray(image[:,::-1]))
            reverse[:,[0,2]]=640-reverse[:,[2,0]]
            for b in loose:
                if b[4]<.40 or min(b[2]-b[0],b[3]-b[1])<.07*max(w,h):
                    continue
                if b[1]>y+.80*h or (max(b[2]-b[0],b[3]-b[1])<.16*max(w,h) and
                        min(b[0]-x,b[1]-y,x+w-b[2],y+h-b[3])<6):
                    continue
                if any(r[4]>=.45 and demo.overlap(b,r)>=.50 for r in reverse):
                    found=self.body_detector.combine(found,[b])
        return found,[len(found),0,0],found

    def desktop_frames(self, inference_lock, combined=False):
        """Apply the website's live display filter to original webcam frames."""
        overlay = CountingOverlay(True)
        camera, _ = demo.open_camera(0)
        def infer(frame):
            with inference_lock:
                if combined == 'loose-helmet':
                    return self.desktop_helmets(frame)
                self.annotate(frame, overlay, combined)
            return overlay.visible, overlay.counts, overlay.model_helmets

        def infer_body(image):
            raw = demo.benchmark.detect(self.body_forward,image,.25).numpy()
            # A strong on-person vest already qualifies. Spend the second pass on
            # weaker candidates, including a partially visible torso at the edge.
            external = self.body_detector.detect(image) if any(
                b[5]==1 and .25<=b[4]<.78 for b in raw) else []
            body = self.body_boxes(raw,external,self.body_detector)
            people = [b for b in body if b[5]==2]
            if len(people)>1:
                flipped = demo.np.ascontiguousarray(image[:,::-1])
                reverse = demo.benchmark.detect(self.body_forward,flipped,.35).numpy().copy()
                reverse[:,[0,2]] = image.shape[1]-reverse[:,[2,0]]
                body = [b for b in body if b[5]!=2 or b[4]>=.82 or any(
                    r[5]==2 and demo.overlap(b,r)>=.45 for r in reverse)]
            return body

        pool = ThreadPoolExecutor(max_workers=2 if combined == 'loose-helmet' else 1)
        body_job = None
        body_stamp = -float('inf')
        body_history = deque(maxlen=45)
        pending = None
        boxes, counts = [], [None]*3
        acquired = 0
        history = deque(maxlen=96)
        following = []
        motion = HelmetAppearance()
        body_tracks = []
        body_time = -float('inf')
        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("PC 웹캠에서 프레임을 읽지 못했습니다.")
                now = time.monotonic()
                image, width, height, left, top = demo.letterbox(frame)
                gray = demo.cv2.cvtColor(image, demo.cv2.COLOR_BGR2GRAY)
                small = demo.cv2.resize(gray,(320,320))
                bounds = (left,top,left+width,top+height)
                tracked = motion.follow(small,None,bounds,now) if combined == "loose-helmet" else None
                history.append((now, gray))
                fresh_body = None
                if combined == 'loose-helmet':
                    body_history.append((now,small))
                    if body_job is not None and body_job.done():
                        body_time, fresh_body = body_stamp, body_job.result()
                        body_job = None
                    if body_job is None and now-body_stamp >= .12:
                        body_stamp = now
                        body_job = pool.submit(infer_body,image)
                if fresh_body is not None:
                    body_tracks = []
                    for b in fresh_body:
                        track = HelmetAppearance()
                        aligned = b
                        for stamp,half in body_history:
                            if stamp < body_time:
                                continue
                            if stamp == body_time:
                                track.follow(half,b,bounds,stamp)
                            else:
                                aligned = track.follow(half,None,bounds,stamp)
                                if aligned is None:
                                    break
                        if aligned is not None or now-body_time <= .35:
                            body_tracks.append((track,b if aligned is None else aligned))
                elif now-body_time <= 1.5:
                    updated = []
                    for track,b in body_tracks:
                        aligned = track.follow(small,None,bounds,now)
                        if aligned is not None or now-body_time <= .35:
                            updated.append((track,b if aligned is None else aligned))
                    body_tracks = updated
                else:
                    body_tracks = []
                if pending is not None and pending.done():
                    boxes, counts, observed = pending.result()
                    anchor = max((b for b in boxes if b[5] == 0 and any(
                        demo.overlap(b,h) >= .60 for h in observed)),key=lambda b:b[4],default=None)
                    if anchor is not None and history[0][0] == submitted and now-submitted <= 3:
                        trial = HelmetAppearance()
                        trial.follow(demo.cv2.resize(history[0][1],(320,320)),anchor,bounds,submitted)
                        aligned = anchor
                        last_step = submitted
                        for stamp,past in list(history)[1:]:
                            if stamp != now and stamp-last_step < .06:
                                continue
                            last_step = stamp
                            aligned = trial.follow(demo.cv2.resize(past,(320,320)),None,bounds,stamp)
                            if aligned is None:
                                break
                        if aligned is not None:
                            motion,tracked = trial,aligned
                    following = [b for b in boxes if b[5] == 0]
                    # Catch up from the detector input, including frames shown while it ran.
                    if history[0][0] == submitted and now - submitted <= 1.25:
                        for (_, previous), (_, current) in zip(history, list(history)[1:]):
                            following = [b for b in following if shift_helmet(b, previous, current)]
                    acquired = submitted
                    pending = None
                elif following and len(history) >= 2 and now - acquired <= 1.25:
                    following = [b for b in following if shift_helmet(b, history[-2][1], gray)]
                if pending is None:
                    history.clear()
                    history.append((now, gray))
                    submitted = now
                    pending = pool.submit(infer, frame.copy())
                visible = boxes if now-acquired <= 1.25 else []
                display_counts = list(counts) if now-acquired <= 1.25 else [None]*3
                if combined == 'loose-helmet' and body_time > -float('inf'):
                    visible = [b for b in visible if b[5]==0] + [b for _,b in body_tracks]
                    display_counts[1:] = [sum(int(b[5])==kind for _,b in body_tracks) for kind in (1,2)]
                if tracked is not None:
                    # A helmet that has moved away from its last detection can otherwise
                    # inherit motion from a textured wall or chair. Allow longer recovery
                    # only while the helmet is partially outside the camera frame.
                    at_edge = min(tracked[0]-left, tracked[1]-top, left+width-tracked[2], top+height-tracked[3]) < 8
                    if not at_edge and now-motion.confirmed_at > 1.3:
                        tracked = None
                if tracked is not None:
                    same = next((i for i,b in enumerate(visible) if b[5]==0 and demo.overlap(b,tracked)>=.25),None)
                    if same is not None:
                        visible = list(visible)
                        visible[same] = tracked
                    elif not any(b[5]==0 for b in visible):
                        visible = [*visible,tracked]
                        display_counts[0] = 1
                demo.draw_yolo_boxes(frame, visible, width, height, left, top)
                ok, encoded = demo.cv2.imencode(".jpg", frame, [demo.cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    raise RuntimeError("웹캠 화면 변환에 실패했습니다.")
                yield encoded.tobytes(), display_counts
        finally:
            camera.release()
            pool.shutdown(wait=True, cancel_futures=True)

    def render(self, frame, session, combined=False, boxes_only=False):
        now = time.monotonic()
        self.sessions = {key: value for key, value in self.sessions.items() if now - value[0] < 15}
        if session and session in self.sessions:
            overlay = self.sessions[session][1]
        else:
            overlay = CountingOverlay(bool(session))
        if session:
            if len(self.sessions) >= 32 and session not in self.sessions:
                del self.sessions[min(self.sessions, key=lambda key: self.sessions[key][0])]
            self.sessions[session] = (now, overlay)
        self.annotate(frame, overlay, combined)
        if boxes_only:
            h,w = frame.shape[:2]
            scale = min(640/w,640/h)
            width,height = round(w*scale),round(h*scale)
            offset = demo.np.array([(640-width)//2,(640-height)//2]*2)
            return [{'xy': ((b[:4]-offset)/[width,height,width,height]).tolist(),
                     'kind': int(b[5]), 'score': float(b[4])} for b in overlay.visible], overlay.counts
        ok, encoded = demo.cv2.imencode(".jpg", frame, [int(demo.cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return encoded.tobytes(), overlay.counts
