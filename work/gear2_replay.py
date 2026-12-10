from pathlib import Path
import sys,time,cv2,numpy as np
from threading import Lock
sys.path.insert(0,str(Path('outputs/PPE-iPad').resolve()))
from webcam_engine import WebcamEngine,demo
path=next((Path(__file__).resolve().parents[1]/'recordings').glob('20261210-0446-24.3455316.mp4'))
cap=cv2.VideoCapture(str(path))
frames=[]
while True:
    ok,img=cap.read()
    if not ok:break
    from gear2_frames import clean
    frames.append(clean(img) if len(frames)%3==0 else frames[-1])
engine=WebcamEngine()
from webcam_engine import CountingOverlay
engine.annotate(frames[0].copy(),CountingOverlay(True),'loose-helmet')
class Camera:
    idx=0
    def read(self):
        self.idx=min(len(frames)-1,int((time.monotonic()-self.start)*30))
        time.sleep(.015)
        return True,frames[self.idx].copy()
    def release(self):pass
camera=Camera()
demo.open_camera=lambda _: (camera,None)
orig=demo.draw_yolo_boxes
from threading import current_thread,main_thread
positions={}
from collections import Counter
summary=Counter()
def draw(frame,boxes,*args):
    if current_thread()==main_thread():
        positions[camera.idx]=[(int(b[5]),b[:4].round().astype(int).tolist()) for b in boxes]
    orig(frame,boxes,*args)
demo.draw_yolo_boxes=draw
camera.start=time.monotonic()
stream=engine.desktop_frames(Lock(),'loose-helmet')
for _,_ in stream:
    if camera.idx>=len(frames)-1: break
stream.close()
for sec in np.arange(0,28.8,1.2):
    idx=min(positions,key=lambda i:abs(i-sec*30))
    print(round(idx/30,2),positions[idx],flush=True)
    for k in range(3):
        n=sum(kind==k for kind,box in positions[idx])
        summary[(k,'one')]+=n==1
        summary[(k,'multiple')]+=n>1
print(summary,flush=True)
