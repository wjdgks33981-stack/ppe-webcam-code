from pathlib import Path
import sys,time,cv2,numpy as np
from threading import Lock
sys.path.insert(0,str(Path('outputs/PPE-iPad').resolve()))
from webcam_engine import WebcamEngine,demo
path=next((Path(__file__).resolve().parents[1]/'recordings').glob('20261210-0347-06.9574875.mp4'))
cap=cv2.VideoCapture(str(path))
frames=[]
while True:
    ok,img=cap.read()
    if not ok:break
    img=img[40:484,83:682].copy()
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(16,120,145),(35,255,255))|cv2.inRange(hsv,(92,110,135),(112,255,255))
    frames.append(cv2.inpaint(img,cv2.dilate(mask,np.ones((3,3),np.uint8)),2,cv2.INPAINT_TELEA))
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
def draw(frame,boxes,*args):
    if current_thread()==main_thread():
        positions[camera.idx]=[b[:4].round().astype(int).tolist() for b in boxes if b[5]==0]
    orig(frame,boxes,*args)
demo.draw_yolo_boxes=draw
camera.start=time.monotonic()
stream=engine.desktop_frames(Lock(),'loose-helmet')
for _,_ in stream:
    if camera.idx>=len(frames)-1: break
stream.close()
for sec in np.arange(0,16,.5):
    idx=min(positions,key=lambda i:abs(i-sec*30))
    print(round(idx/30,2),positions[idx])
