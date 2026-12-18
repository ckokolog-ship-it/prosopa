"""The 2 models of OpenCV (from its page in HuggingFace), in client/models/ (not in git).

  YuNet  finds the faces in a picture       (MIT)
  SFace  makes of a face 128 numbers        (Apache 2.0)

Run alone (python models.py) it downloads them; prosopa.py does the same the first time.
"""
import hashlib
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.environ.get('FR_MODELS') or os.path.join(HERE, 'models')

MODELS = {
    'face_detection_yunet_2023mar.onnx': (
        'https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx',
        '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'),
    'face_recognition_sface_2021dec.onnx': (
        'https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx',
        '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79'),
}
DETECTOR = 'face_detection_yunet_2023mar.onnx'
RECOGNIZER = 'face_recognition_sface_2021dec.onnx'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def path(name):
    return os.path.join(FOLDER, name)


def ensure(say=print):
    """Both models in FOLDER, checked (SHA256). The paths: (detector, recognizer)."""
    os.makedirs(FOLDER, exist_ok=True)
    for name, (url, digest) in MODELS.items():
        p = path(name)
        if os.path.exists(p) and sha256(p) == digest:
            continue
        say(f'Κατεβάζω το {name} ...')
        for attempt in range(4):
            try:
                tmp = p + '.part'
                urllib.request.urlretrieve(url, tmp)
                break
            except OSError as e:          # (HuggingFace may say 429: a little later again)
                if attempt == 3:
                    raise
                say(f'  ({e}: ξανά σε 20")')
                time.sleep(20)
        if sha256(tmp) != digest:
            os.remove(tmp)
            raise RuntimeError(f'Το {name} δεν είναι αυτό που περιμέναμε (SHA256): δεν το κρατάω')
        os.replace(tmp, p)
    return path(DETECTOR), path(RECOGNIZER)


if __name__ == '__main__':
    d, r = ensure()
    print('OK:', d, r, sep='\n  ')
    sys.exit(0)
