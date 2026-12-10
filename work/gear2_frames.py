from pathlib import Path
import cv2,sys,numpy as np
sys.path.insert(0,str(Path('outputs/PPE-iPad').resolve()))
from webcam_engine import WebcamEngine,demo,GearEnsemble
cap=cv2.VideoCapture(str(next((Path(__file__).resolve().parents[1]/'recordings').glob('20261210-0446-24.3455316.mp4'))))
def clean(im):
    im=im[129:574,150:747].copy()
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    # Mask thin saturated annotation lines, retaining the fluorescent vest.
    for lo,hi in [((18,100,140),(33,255,255)),((45,110,125),(86,255,255)),((92,100,135),(112,255,255))]:
        m=cv2.inRange(hsv,lo,hi)
        lines=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((1,24),np.uint8))|cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((24,1),np.uint8))
        im=cv2.inpaint(im,cv2.dilate(lines,np.ones((3,3),np.uint8)),2,cv2.INPAINT_TELEA)
    return im
if __name__=='__main__':
    e=WebcamEngine()
    ext=GearEnsemble(demo)
    for sec in (0,1.2,2.4,4.8,6,7.2,9.6,12,16.8,18,21.6,24,26.4,27.6):
        cap.set(1,round(sec*30));ok,f=cap.read()
        im,*_=demo.letterbox(clean(f))
        raw=demo.benchmark.detect(e.forward,im,.25).numpy()
        print(sec,[(int(b[5]),round(float(b[4]),2),b[:2].astype(int).tolist()) for b in raw if b[5] in (1,2)],'ext',[(round(float(b[4]),2),b[:2].astype(int).tolist()) for b in ext.detect(im) if b[5]==1],flush=True)
