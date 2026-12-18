"""prosopa: the webcam finds a face, Oracle (AI Vector Search) says who it is.

  python prosopa.py                          watch: the camera, with a name above each face (q / Esc: out)
  python prosopa.py enroll "Όνομα" --details "..." --consent-by "..."
                                             5 shots of the person (SPACE), then into Oracle
  python prosopa.py list                     the people in Oracle
  python prosopa.py forget ID                the person, its faces and when it was seen: deleted

To Oracle as FR_CAM (it may only call FR.FR_API); the password: FR_PASSWORD or asked (not shown).
Photos are never kept: only the 128 numbers of each face (see README: GDPR).
"""
import argparse
import array
import getpass
import os
import sys
import time

# (Windows, Media Foundation: without its "hardware transforms" a camera opens faster, and does not
#  stop after some seconds with "can't grab frame. Error: -2147483638")
os.environ.setdefault('OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS', '0')

import cv2        # noqa: E402
import oracledb   # noqa: E402

import face       # noqa: E402
import models     # noqa: E402

DSN = ('(DESCRIPTION=(FAILOVER=on)(LOAD_BALANCE=off)(CONNECT_TIMEOUT=5)(RETRY_COUNT=2)'
       '(ADDRESS_LIST='
       '(ADDRESS=(PROTOCOL=TCP)(HOST=192.168.178.221)(PORT=1521))'
       '(ADDRESS=(PROTOCOL=TCP)(HOST=192.168.178.222)(PORT=1521))'
       '(ADDRESS=(PROTOCOL=TCP)(HOST=192.168.178.223)(PORT=1521))'
       '(ADDRESS=(PROTOCOL=TCP)(HOST=192.168.182.221)(PORT=1521)))'
       '(CONNECT_DATA=(SERVICE_NAME=fr_rw)))')
SHOTS = 5
ASK_EVERY = 0.5          # seconds: how often Oracle is asked about the faces in the picture


# --- Oracle -------------------------------------------------------------------------------------

def connect(args):
    pw = os.environ.get('FR_PASSWORD') or getpass.getpass(f'Κωδικός του {args.user} (δεν φαίνεται): ')
    return oracledb.connect(user=args.user, password=pw, dsn=args.dsn)


def vec(v):
    return array.array('f', (float(x) for x in v))


def identify(conn, emb, camera):
    """(person_id, name, details, distance); person_id None: unknown (distance: to the nearest, or None)."""
    with conn.cursor() as c:
        pid, name, det, dist = c.var(int), c.var(str), c.var(str), c.var(float)
        c.callproc('fr.fr_api.identify', [vec(emb), camera, pid, name, det, dist])
        return pid.getvalue(), name.getvalue(), det.getvalue(), dist.getvalue()


def new_person(conn, name, details, consent_by, embeddings, camera):
    with conn.cursor() as c:
        pid = c.callfunc('fr.fr_api.new_person', int, [name, details, consent_by])
        for e in embeddings:
            c.callproc('fr.fr_api.add_face', [pid, vec(e), camera])
    return pid


def people(conn):
    with conn.cursor() as c:
        rows = c.callfunc('fr.fr_api.people', oracledb.DB_TYPE_CURSOR, [])
        return rows.fetchall()


def forget(conn, pid):
    with conn.cursor() as c:
        c.callproc('fr.fr_api.forget', [pid])


# --- the camera ---------------------------------------------------------------------------------

def backends():
    """The ways to open a camera, best first. Windows: Media Foundation, then DirectShow (with some
    cameras one of the two opens but gives only black frames)."""
    if sys.platform == 'win32':
        return [('MSMF', cv2.CAP_MSMF), ('DSHOW', cv2.CAP_DSHOW)]
    return [('V4L2', cv2.CAP_V4L2), ('ANY', cv2.CAP_ANY)]


def lit(frame):
    """Not a black frame (a dark room still has something above 16)."""
    return frame is not None and frame.size > 0 and int(frame.max()) > 16


class Camera:
    """The camera n, opened the first way that gives a picture (not black). If it stops giving frames
    (Media Foundation does, at times), it is opened again: the same way, then the next ones."""

    def __init__(self, n, tries=40):
        self.n, self.tries, self.cap, self.way = n, tries, None, 0
        if not self.open(0):
            sys.exit(f'Η κάμερα {n} δεν δίνει εικόνα. Μήπως: έχει κλειστό κάλυμμα (ή πλήκτρο κάμερας στο laptop); '
                     'την κρατά άλλο πρόγραμμα (OBS, Teams, Zoom, Κάμερα); είναι κλειστή στις Ρυθμίσεις > '
                     'Απόρρητο > Κάμερα; ή είναι άλλη κάμερα (--camera 1);')

    def open(self, first):
        ways = backends()
        for i in list(range(first, len(ways))) + list(range(0, first)):
            name, api = ways[i]
            print(f'Ανοίγω την κάμερα {self.n} ({name}) ...', flush=True)
            cap = cv2.VideoCapture(self.n, api)
            if not cap.isOpened():
                continue
            for _ in range(self.tries):     # (the first frames of a camera are often black: ~2")
                ok, frame = cap.read()
                if ok and lit(frame):
                    print(f'OK: κάμερα {self.n} με {name}.', flush=True)
                    self.cap, self.way = cap, i
                    return True
                time.sleep(0.05)
            cap.release()
            print(f'  ({name}: μόνο μαύρη εικόνα)', flush=True)
        return False

    def read(self):
        """The next frame. A few misses are waited for (~2"); then the camera is opened again (twice at most:
        the same way, then the next one)."""
        for again in range(3):
            for _ in range(self.tries):
                ok, frame = self.cap.read()
                if ok and frame is not None:
                    return frame
                time.sleep(0.05)
            if again == 2:
                break
            print('Η κάμερα σταμάτησε να δίνει εικόνα: την ανοίγω ξανά ...', flush=True)
            self.cap.release()
            # (the first time the same way; then the next one: DirectShow after Media Foundation)
            if not self.open(self.way if again == 0 else (self.way + 1) % len(backends())):
                break
        sys.exit('Η κάμερα σταμάτησε να δίνει εικόνα (την κρατά μήπως άλλο πρόγραμμα;)')

    def release(self):
        if self.cap is not None:
            self.cap.release()


def open_camera(n, tries=40):
    return Camera(n, tries)


SHOWN = set()


def show(window, frame):
    """cv2.imshow, and the first time the window in front of the others (not behind the cmd)."""
    cv2.imshow(window, frame)
    if window not in SHOWN:
        SHOWN.add(window)
        try:
            cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
        except (cv2.error, AttributeError):
            pass


def engine():
    d, r = models.ensure()
    return face.Engine(d, r)


def label(pid, name, details, dist):
    if pid is None:
        return ('Άγνωστος' + (f' ({dist:.2f})' if dist is not None else ''), face.RED)
    text = name + (f' · {details}' if details else '')
    return (text if len(text) <= 60 else text[:59] + '…', face.GREEN)


def watch(args):
    eng, conn, cap, fnt = engine(), connect(args), open_camera(args.camera), face.font()
    known = []           # [(face, text, colour)] of the last time Oracle was asked
    asked = 0.0
    print('Η κάμερα τρέχει: q ή Esc για έξοδο.')
    try:
        while True:
            frame = cap.read()
            found = eng.faces(frame)
            if time.monotonic() - asked >= ASK_EVERY:
                asked = time.monotonic()
                known = []
                for f in found:
                    text, colour = label(*identify(conn, eng.embedding(frame, f), args.cam_name))
                    known.append((f, text, colour))
            else:        # (between: each face keeps the name of the box it was near)
                known = [next(((f, t, c) for k, t, c in known if face.same_face(k, f)), (f, '', face.GREY))
                         for f in found]
            show('prosopa', face.draw(frame, known, fnt))
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        conn.close()


def enroll(args):
    print(f'Εγγραφή: {args.name}')
    print('Το πρόσωπο είναι βιομετρικό δεδομένο (GDPR άρθρο 9): χρειάζεται ρητή συγκατάθεση του ατόμου.')
    if input(f'Συμφώνησε ο/η "{args.name}" (δήλωση προς: {args.consent_by}); [ν/ο] ').strip().lower() not in ('ν', 'n', 'y', 'ναι', 'nai', 'yes'):
        sys.exit('Χωρίς συγκατάθεση: τίποτα δεν γράφτηκε.')
    eng, cap, fnt = engine(), open_camera(args.camera), face.font()
    shots, note = [], ''
    try:
        while len(shots) < SHOTS:
            frame = cap.read()
            found = eng.faces(frame)
            hint = f'SPACE: λήψη {len(shots) + 1}/{SHOTS} · Esc: άκυρο' + (f' · {note}' if note else '')
            colour = face.GREEN if len(found) == 1 else face.RED
            shown = face.draw(frame, [(f, '', colour) for f in found], fnt)
            show('prosopa', face.banner(shown, hint, fnt))
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                sys.exit('Άκυρο: τίποτα δεν γράφτηκε.')
            if key == 32:
                if len(found) != 1:
                    note = 'θέλω ακριβώς ένα πρόσωπο'
                    continue
                shots.append(eng.embedding(frame, found[0]))   # (only the numbers; the frame is dropped)
                note = 'λίγο άλλη γωνία' if len(shots) < SHOTS else ''
    finally:
        cap.release()
        cv2.destroyAllWindows()
    conn = connect(args)
    try:
        pid = new_person(conn, args.name, args.details, args.consent_by, shots, args.cam_name)
    finally:
        conn.close()
    print(f'OK: {args.name} = άτομο {pid}, με {len(shots)} αποτυπώματα.')


def list_people(args):
    conn = connect(args)
    try:
        rows = people(conn)
    finally:
        conn.close()
    if not rows:
        print('Κανένα άτομο ακόμη (python prosopa.py enroll ...).')
    for pid, name, details, consent_at, consent_by, faces, last_seen in rows:
        seen = last_seen.strftime('%d/%m %H:%M') if last_seen else '-'
        print(f'{pid:>5}  {name:<30} {faces} πρόσωπα · τελευταία: {seen} · συγκατάθεση '
              f'{consent_at:%d/%m/%Y} προς {consent_by}' + (f'\n       {details}' if details else ''))


def forget_person(args):
    if not args.yes and input(f'Να σβηστεί το άτομο {args.id} με ό,τι έχει; [ν/ο] ').strip().lower() not in ('ν', 'n', 'y', 'ναι', 'nai', 'yes'):
        sys.exit('Τίποτα δεν σβήστηκε.')
    conn = connect(args)
    try:
        forget(conn, args.id)
    finally:
        conn.close()
    print(f'OK: το άτομο {args.id} σβήστηκε (πρόσωπα και εμφανίσεις μαζί).')


def main(argv=None):
    p = argparse.ArgumentParser(prog='prosopa', description='Αναγνώριση προσώπων με webcam και Oracle 26ai')
    p.add_argument('--dsn', default=os.environ.get('FR_DSN', DSN))
    p.add_argument('--user', default=os.environ.get('FR_USER', 'fr_cam'))
    p.add_argument('--camera', type=int, default=0, help='ποια κάμερα (0: η πρώτη)')
    p.add_argument('--cam-name', default=os.environ.get('COMPUTERNAME') or 'webcam',
                   help='το όνομά της στο fr_seen')
    sub = p.add_subparsers(dest='cmd')
    sub.add_parser('watch')
    e = sub.add_parser('enroll')
    e.add_argument('name')
    e.add_argument('--details', default=None)
    e.add_argument('--consent-by', required=True, help='σε ποιον δηλώθηκε η συγκατάθεση')
    sub.add_parser('list')
    f = sub.add_parser('forget')
    f.add_argument('id', type=int)
    f.add_argument('--yes', action='store_true')
    args = p.parse_args(argv)
    {None: watch, 'watch': watch, 'enroll': enroll, 'list': list_people, 'forget': forget_person}[args.cmd](args)


if __name__ == '__main__':
    main()
