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

import cv2
import oracledb

import face
import models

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

def open_camera(n):
    cap = cv2.VideoCapture(n, cv2.CAP_DSHOW) if sys.platform == 'win32' else cv2.VideoCapture(n)
    if not cap.isOpened():
        sys.exit(f'Δεν ανοίγει η κάμερα {n} (άλλη; --camera 1)')
    return cap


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
            ok, frame = cap.read()
            if not ok:
                sys.exit('Η κάμερα σταμάτησε να δίνει εικόνα')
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
            cv2.imshow('prosopa', face.draw(frame, known, fnt))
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
            ok, frame = cap.read()
            if not ok:
                sys.exit('Η κάμερα σταμάτησε να δίνει εικόνα')
            found = eng.faces(frame)
            hint = f'SPACE: λήψη {len(shots) + 1}/{SHOTS} · Esc: άκυρο' + (f' · {note}' if note else '')
            colour = face.GREEN if len(found) == 1 else face.RED
            shown = face.draw(frame, [(f, '', colour) for f in found], fnt)
            cv2.imshow('prosopa', face.banner(shown, hint, fnt))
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
