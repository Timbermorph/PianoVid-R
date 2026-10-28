"""Extract matching rectified frames for the measured-key method graphic."""
from pathlib import Path
import cv2

PAGE=Path(__file__).resolve().parents[1]
cap=cv2.VideoCapture(str(PAGE/'assets/hero-pred.mp4'))
try:
    for i in range(5):
        cap.set(cv2.CAP_PROP_POS_FRAMES,30+i)
        ok,image=cap.read()
        assert ok and image.shape[:2]==(126,800)
        cv2.imwrite(str(PAGE/f'assets/method/frame-{i+1}.png'),image)
finally:cap.release()
print('Extracted five 800x126 demo frames for measured-key alignment')
