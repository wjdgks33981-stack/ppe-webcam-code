import csv,os,sys,random
from pathlib import Path
root=Path(__file__).resolve().parent
os.environ.update(YOLO_OFFLINE='true',YOLO_CONFIG_DIR=str(root/'yolo-settings'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
import cv2,numpy as np,torch
from ultralytics import YOLO
from collections import defaultdict
from ultralytics.utils import torch_utils

def main():
    torch.set_num_threads(4)
    torch_utils.NUM_THREADS=4
    rng=random.Random(23)
    data=root/'data/model_b_v4'
    dst=root/'vest-training'
    labels=defaultdict(list)
    with (data/'objects.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['class_name']=='vest':
                labels[r['image_id']].append(([int(r[k]) for k in ('xmin','ymin','xmax','ymax')],r['ppe_context']))
    def save(image,boxes,split,stem):
        h,w=image.shape[:2]
        b=640/max(h,w)
        image=cv2.resize(image,(round(w*b),round(h*b)),interpolation=cv2.INTER_AREA)
        cv2.imencode('.jpg',image)[1].tofile(dst/'images'/split/(stem+'.jpg'))
        lines=[]
        for x,y,X,Y in boxes:
            lines.append(f'0 {(x+X)/2/w:.6f} {(y+Y)/2/h:.6f} {(X-x)/w:.6f} {(Y-y)/h:.6f}')
        (dst/'labels'/split/(stem+'.txt')).write_text('\n'.join(lines))
    for s in ('train','val'):
        for kind in ('images','labels'): (dst/kind/s).mkdir(exist_ok=True,parents=True)
    pictures={p.stem:p for p in (data/'images').glob('*/*.jpg')}
    helmets=[]
    with (data/'objects.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['image_id'][:3] not in ('B01','B06','B08','B09') or row['class_name']!='helmet':continue
            a,b,c,d=[int(row[k]) for k in ('xmin','ymin','xmax','ymax')]
            helmets.append(cv2.imdecode(np.fromfile(pictures[row['image_id']],np.uint8),1)[b:d,a:c].copy())
    for p in sorted(pictures.values()):
        gid=p.stem[:3]
        if gid in ('B02','B03','B04','B05','B10','B11','B15','B18','B19','B20'): continue
        s='val' if gid=='B13' else 'train'
        image=cv2.imdecode(np.fromfile(p,np.uint8),1)
        h,w=image.shape[:2]
        targets=labels[p.stem]
        save(image,[b for b,_ in targets],s,p.stem)
        if s=='train':
            for j,(box,status) in enumerate(targets):
                if status=='worn' and rng.random()<.6:
                    a,b,c,d=box
                    patch=rng.choice(helmets)
                    width=max(2,round((c-a)*rng.uniform(.45,.8)))
                    height=min(d-b,max(2,round(width*patch.shape[0]/patch.shape[1])))
                    left=rng.randint(a,c-width)
                    top=rng.randint(b,d-height)
                    aug=image.copy()
                    aug[top:top+height,left:left+width]=cv2.resize(patch,(width,height))
                    save(aug,[r for r,_ in targets],s,f'{p.stem}_occ{j}')
                if status not in ('held','handling'): continue
                x,y,X,Y=box
                for n in range(4):
                    side=min(h,round(rng.uniform(4.5,8)*max(X-x,Y-y)))
                    left=max(0,min(w-side,round((x+X)/2-rng.uniform(.3,.7)*side)))
                    top=max(0,min(h-side,round((y+Y)/2-rng.uniform(.3,.7)*side)))
                    boxes=[[a-left,b-top,c-left,d-top] for (a,b,c,d),_ in targets if left<=a<c<=left+side and top<=b<d<=top+side]
                    save(image[top:top+side,left:left+side],boxes,s,f'{p.stem}_{j}_{n}')
    config=dst/'dataset.yaml'
    config.write_text(f'path: "{dst.as_posix()}"\ntrain: images/train\nval: images/val\nnames: [vest]\n',encoding='utf-8')
    # Locally trusted team checkpoint from the user's desktop package.
    start=root.parent/'PPE_team/work/restored/CPU_재측정/models/capped.pt'
    model=YOLO(str(start))
    model.train(data=str(config),epochs=12,imgsz=416,batch=6,workers=0,device='cpu',freeze=10,amp=False,
                project=str(dst),name='run',exist_ok=True,plots=False,save=True,optimizer='AdamW',
                lr0=.0015,cos_lr=True,warmup_epochs=1,mosaic=.55,close_mosaic=3,fliplr=.5,flipud=.12,
                degrees=20,translate=.12,scale=.4,seed=23,verbose=False)
if __name__=='__main__':main()
