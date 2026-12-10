from pathlib import Path


class GearEnsemble:
    def __init__(self, demo, model_path=None, helmet_only=False):
        self.demo = demo
        self.helmet_only = helmet_only
        path = model_path or Path(__file__).resolve().parent / 'models/external-ppe11n.ts'
        with path.open('rb') as stream:
            self.model = demo.benchmark.torch.jit.load(stream,map_location='cpu').eval()

    def detect(self, image, include_people=False):
        b = self.demo.benchmark
        with b.torch.inference_mode():
            raw = self.model(b.preprocess(image))
            boxes = b.non_max_suppression(raw,conf_thres=.20,iou_thres=.50,nc=1 if self.helmet_only else 11,
                                          classes=[0] if self.helmet_only else ([0,2,6] if include_people else [0,2]))[0].numpy()
        boxes = boxes.copy()
        boxes[boxes[:,5]==2,5] = 1
        boxes[boxes[:,5]==6,5] = 2
        return boxes

    def combine(self, existing, extra):
        merged = list(existing)
        for box in extra:
            if not any(row[5]==box[5] and self.demo.overlap(row,box)>=.40 for row in merged):
                merged.append(box)
        return merged

    def helmet_candidates(self, predictions, rule, threshold):
        sources = {'11s': ('s',), '26s': ('h',), 'union': ('s','h'), 'agreement': ('s','h')}
        helmets = {name: [b for b in predictions[name] if b[5] == 0 and b[4] >= threshold]
                   for name in sources[rule]}
        if rule == 'agreement':
            return [b for b in helmets['h'] if any(self.demo.overlap(b,other)>=.40 for other in helmets['s'])]
        return sorted((b for group in helmets.values() for b in group),key=lambda b:-b[4])
