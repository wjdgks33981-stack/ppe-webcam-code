from pathlib import Path
import sys,csv,json,collections
import numpy as np
root=Path('work')
app=Path('outputs/PPE-iPad')
sys.path.insert(0,str(app.resolve()))
from webcam_engine import WebcamEngine,demo,GearEnsemble
from ppe import read_image
data=root/'data/model_b_v4'
truth=collections.defaultdict(list)
for r in csv.DictReader((data/'objects.csv').open(encoding='utf-8-sig')):
    truth[r['image_id']].append((r['class_name'],r['ppe_context'],[int(r[k]) for k in ('xmin','ymin','xmax','ymax')]))
def overlap(h,v):
    a=np.maximum(np.minimum(h[2:],v[2:])-np.maximum(h[:2],v[:2]),0).prod()
    return a/max(1,min(np.prod(np.subtract(h[2:],h[:2])),np.prod(np.subtract(v[2:],v[:2]))))
def collect():
    demo.benchmark.configure()
    base=demo.benchmark.backend('OpenVINO INT8')
    external=GearEnsemble(demo)
    rows=[]
    for p in sorted((data/'images').glob('*/*.jpg')):
        refs=truth[p.stem]
        group=p.stem[:3]
        cross=any(overlap(h,v)>=.1 for k,_,h in refs if k=='helmet' for c,_,v in refs if c=='vest')
        if not cross and group not in ('B02','B03','B04','B05','B10','B13','B15','B19','B20'):continue
        f=read_image(p)
        im,w,h,x,y=demo.letterbox(f)
        ref=[(k,t,(np.array(b)*([w/f.shape[1],h/f.shape[0]]*2)+[x,y,x,y]).tolist()) for k,t,b in refs]
        raw=demo.benchmark.detect(base,im,.25).numpy()
        ext=external.detect(im,include_people=True)
        weak=any(b[5]==1 and .25<=b[4]<.78 for b in raw)
        old=WebcamEngine.body_boxes(raw,ext if weak else [],external)
        if sum(b[5]==2 for b in old)>1:
            rev=demo.benchmark.detect(base,np.ascontiguousarray(im[:,::-1]),.35).numpy().copy()
            rev[:,[0,2]]=640-rev[:,[2,0]]
            old=[b for b in old if b[5]!=2 or b[4]>=.82 or any(r[5]==2 and demo.overlap(b,r)>=.45 for r in rev)]
        rows.append(dict(name=p.stem,path=str(p),ref=ref,overlap=cross,raw=raw.tolist(),ext=ext.tolist(),old=[b.tolist() for b in old]))
    (root/'vest-base.json').write_text(json.dumps(rows))
if __name__=='__main__':collect()
