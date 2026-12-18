"""camtest: which way opens this camera with a picture. No Oracle, no models, nothing kept.

  python camtest.py          (the camera 0)
  python camtest.py 1        (the camera 1)

For each way, ~3": does it open, how many frames came, how many not black, how bright, what size.
At the end: which --way to give prosopa.bat (it also tries them in this order by itself).
"""
import sys
import time

import cv2

import prosopa


def test(n, name, api, fourcc, seconds=3.0):
    t0 = time.monotonic()
    cap = prosopa.start(n, api, fourcc)
    if not cap.isOpened():
        return dict(name=name, opened=False)
    got = lit = 0
    first = size = None
    bright = 0.0
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        ok, frame = cap.read()
        if not ok or frame is None:
            break          # (a frame that does not come can take 10": one is enough to know)
        got += 1
        if first is None:
            first = time.monotonic() - t0
        if prosopa.lit(frame):
            lit += 1
            bright = float(frame.mean())
            size = f'{frame.shape[1]}x{frame.shape[0]}'
    cap.release()
    return dict(name=name, opened=True, got=got, lit=lit, first=first, bright=bright, size=size,
                took=time.monotonic() - t0)


def main(argv):
    n = int(argv[0]) if argv else 0
    print(f'OpenCV {cv2.__version__} · κάμερα {n}\n')
    good = []
    for name, api, fourcc in prosopa.backends():
        print(f'{name:<11} ...', end=' ', flush=True)
        r = test(n, name, api, fourcc)
        if not r['opened']:
            print('δεν ανοίγει')
            continue
        line = f"καρέ {r['got']}, με εικόνα {r['lit']}"
        if r['first'] is not None:
            line += f", το πρώτο σε {r['first']:.1f}\""
        if r['lit']:
            line += f", φωτεινότητα {r['bright']:.0f}/255, {r['size']}"
            good.append(name)
        print(line + f"  ({r['took']:.1f}\")")
    print()
    if good:
        print(f'Δουλεύει: {", ".join(good)}.  Π.χ.: prosopa.bat --way {good[0]} enroll ...')
    else:
        print('Κανένας τρόπος δεν δίνει εικόνα: κάλυμμα / πλήκτρο κάμερας, άλλο πρόγραμμα (OBS, Teams, Zoom, '
              'Κάμερα), Ρυθμίσεις > Απόρρητο > Κάμερα, ή άλλη κάμερα (python camtest.py 1).')


if __name__ == '__main__':
    main(sys.argv[1:])
