"""Short-lived appearance matching for a previously detected helmet."""
import cv2
import numpy as np


class HelmetAppearance:
    def __init__(self):
        self.previous = None
        self.position = None
        self.confirmed_at = -float('inf')

    def follow(self, image, detected, bounds, now):
        gray = image if image.ndim == 2 else cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        previous,self.previous = self.previous,gray
        if detected is not None:
            self.position = detected.copy()
            self.confirmed_at = now
            return None
        box,self.position = self.position,None
        if box is None or previous is None or now-self.confirmed_at > 7:
            return None
        x,y,r,b = box[:4]*.5
        w,h = r-x,b-y
        if min(w,h)<16:
            return None
        left,top,right,bottom = np.rint(np.array(bounds)*.5).astype(int)
        mask = np.zeros_like(gray)
        x1,y1 = max(left,round(x+.12*w)),max(top,round(y+.12*h))
        x2,y2 = min(right,round(r-.12*w)),min(bottom,round(b-.12*h))
        if min(x2-x1,y2-y1)<7:
            return None
        mask[y1:y2,x1:x2] = 255
        points = cv2.goodFeaturesToTrack(previous,60,.007,3,mask=mask)
        if points is None or len(points)<6:
            return None
        target,status,_ = cv2.calcOpticalFlowPyrLK(previous,gray,points,None)
        reverse,back,_ = cv2.calcOpticalFlowPyrLK(gray,previous,target,None)
        valid = (status.ravel()!=0) & (back.ravel()!=0) & (np.linalg.norm(reverse-points,axis=2).ravel()<1.5)
        if valid.sum()<6:
            return None
        src,dst = points[valid,0],target[valid,0]
        transform,inliers = cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2)
        if transform is None or inliers.sum()<6 or inliers.mean()<.60:
            return None
        if np.any(np.ptp(src[inliers.ravel()!=0],axis=0)<[.18*w,.18*h]):
            return None
        scale = np.linalg.norm(transform[:,0])
        if not .78 <= scale <= 1.25:
            return None
        cx,cy = transform @ [(x+r)/2,(y+b)/2,1.]
        box[:4] = np.array([cx-w*scale/2,cy-h*scale/2,cx+w*scale/2,cy+h*scale/2])*2
        visible = box.copy()
        visible[:4] = np.clip(box[:4], [bounds[0],bounds[1]]*2,[bounds[2],bounds[3]]*2)
        if visible[2]-visible[0]<.5*w or visible[3]-visible[1]<.5*h:
            return None
        self.position = box
        return visible
