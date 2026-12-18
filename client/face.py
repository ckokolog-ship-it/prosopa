"""What the camera sees: the faces (YuNet), their 128 numbers (SFace), and the labels on the picture.

No Oracle here (prosopa.py does that), so it is tested without a database and without a camera.
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

GREEN = (40, 180, 60)      # known (RGB)
RED = (220, 50, 50)        # unknown
GREY = (150, 150, 150)     # not asked yet


class Engine:
    def __init__(self, detector_path, recognizer_path, score=0.8):
        self.detector = cv2.FaceDetectorYN.create(detector_path, '', (320, 320), score, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(recognizer_path, '')
        self.size = None

    def faces(self, frame):
        """The faces in the frame (BGR): rows of 15 numbers (x, y, w, h, 5 points, score); maybe none."""
        h, w = frame.shape[:2]
        if self.size != (w, h):
            self.detector.setInputSize((w, h))
            self.size = (w, h)
        _, found = self.detector.detect(frame)
        return [] if found is None else list(found)

    def embedding(self, frame, face):
        """The 128 numbers of a face, of length 1 (so cosine is all that counts)."""
        crop = self.recognizer.alignCrop(frame, face)
        v = self.recognizer.feature(crop).flatten().astype(np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n else v


def box(face):
    x, y, w, h = (int(round(float(t))) for t in face[:4])
    return x, y, w, h


def font(size=20):
    """A font with Greek letters (cv2.putText has none)."""
    tries = []
    if sys.platform == 'win32':
        windir = os.environ.get('WINDIR', r'C:\Windows')
        tries += [os.path.join(windir, 'Fonts', f) for f in ('segoeui.ttf', 'arial.ttf')]
    tries += ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 'DejaVuSans.ttf', 'arial.ttf']
    for t in tries:
        try:
            return ImageFont.truetype(t, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw(frame, labels, fnt=None):
    """labels: [(face, text, colour)]. A new frame (BGR), with a box and the text above each face."""
    fnt = fnt or font()
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    for face, text, colour in labels:
        x, y, w, h = box(face)
        d.rectangle([x, y, x + w, y + h], outline=colour, width=3)
        if text:
            l, t, r, b = d.textbbox((0, 0), text, font=fnt)
            ty = y - (b - t) - 10 if y - (b - t) - 10 >= 0 else y + h + 2
            d.rectangle([x, ty, x + (r - l) + 10, ty + (b - t) + 8], fill=colour)
            d.text((x + 5, ty + 4 - t), text, font=fnt, fill=(255, 255, 255))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def banner(frame, text, fnt=None):
    """A new frame (BGR) with the text on a black strip, top left."""
    fnt = fnt or font()
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    l, t, r, b = d.textbbox((0, 0), text, font=fnt)
    d.rectangle([0, 0, r - l + 16, b - t + 12], fill=(0, 0, 0))
    d.text((8, 6 - t), text, font=fnt, fill=(255, 255, 255))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def same_face(a, b):
    """Is the box b the face a moved a little? (so we do not ask Oracle again for every frame)"""
    ax, ay, aw, ah = box(a)
    bx, by, bw, bh = box(b)
    cx, cy = ax + aw / 2, ay + ah / 2
    return abs(cx - (bx + bw / 2)) < aw / 2 and abs(cy - (by + bh / 2)) < ah / 2
