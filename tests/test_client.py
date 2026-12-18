"""The client without a camera and without Oracle: the models, the numbers of a face, the labels."""
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'client'))
import face      # noqa: E402
import models    # noqa: E402
import prosopa   # noqa: E402

HAVE_MODELS = all(os.path.exists(models.path(n)) for n in models.MODELS)
need_models = pytest.mark.skipif(not HAVE_MODELS, reason='no models (python client/models.py, or FR_MODELS)')


@pytest.fixture(scope='module')
def eng():
    return face.Engine(models.path(models.DETECTOR), models.path(models.RECOGNIZER))


def noise(seed, w=640, h=480):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def fake_face(x=200, y=120, w=160, h=200):
    """A row as YuNet gives it: box, eyes, nose, mouth corners, score."""
    return np.array([x, y, w, h,
                     x + .3 * w, y + .4 * h, x + .7 * w, y + .4 * h,
                     x + .5 * w, y + .6 * h,
                     x + .35 * w, y + .8 * h, x + .65 * w, y + .8 * h, .99], dtype=np.float32)


@need_models
def test_models_are_the_right_ones():
    for name, (_, digest) in models.MODELS.items():
        assert models.sha256(models.path(name)) == digest


@need_models
def test_no_faces_in_a_blank_or_noisy_picture(eng):
    assert eng.faces(np.zeros((480, 640, 3), np.uint8)) == []
    assert eng.faces(np.full((720, 1280, 3), 200, np.uint8)) == []   # (another size: setInputSize again)
    assert eng.faces(noise(1)) == []


@need_models
def test_embedding_is_128_numbers_of_length_1(eng):
    v = eng.embedding(noise(2), fake_face())
    assert v.shape == (128,) and v.dtype == np.float32
    assert abs(float(np.linalg.norm(v)) - 1) < 1e-4


@need_models
def test_same_picture_same_numbers_other_picture_far(eng):
    a = eng.embedding(noise(3), fake_face())
    b = eng.embedding(noise(3), fake_face())
    c = eng.embedding(noise(4), fake_face())
    assert 1 - float(a @ b) < 1e-4            # (cosine distance, as Oracle counts it)
    assert 1 - float(a @ c) > 0.0001


def test_draw_greek_label_changes_only_around_the_face():
    frame = np.zeros((480, 640, 3), np.uint8)
    out = face.draw(frame, [(fake_face(), 'Μαρία · λογιστήριο (lab)', face.GREEN)])
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert out[:, :150].max() == 0            # (left of the face: untouched)
    assert out[120:320, 200:360].max() > 0    # (the box)
    assert frame.max() == 0                   # (a new frame: the old one as it was)


def test_label_text_above_or_below_when_no_room():
    frame = np.zeros((300, 300, 3), np.uint8)
    out = face.draw(frame, [(fake_face(50, 0, 100, 100), 'Άγνωστος (0.81)', face.RED)])
    assert out[100:140, 50:150].max() > 0     # (no room above: the text under the box)


def test_banner():
    out = face.banner(np.zeros((200, 400, 3), np.uint8), 'SPACE: λήψη 1/5')
    assert out[:, 300:].max() == 0 and out[:40, :300].max() > 0     # (text on the left strip only)


def test_same_face():
    assert face.same_face(fake_face(200, 120), fake_face(230, 140))
    assert not face.same_face(fake_face(200, 120), fake_face(400, 120))


def test_label():
    assert prosopa.label(None, None, None, 0.812) == ('Άγνωστος (0.81)', face.RED)
    assert prosopa.label(None, None, None, None) == ('Άγνωστος', face.RED)
    assert prosopa.label(7, 'Νίκος', None, 0.2) == ('Νίκος', face.GREEN)
    text, _ = prosopa.label(7, 'Νίκος', 'x' * 100, 0.2)
    assert text.startswith('Νίκος · x') and len(text) == 60


def test_enroll_wants_consent_by():
    with pytest.raises(SystemExit):
        prosopa.main(['enroll', 'Νίκος'])     # (--consent-by missing: argparse says no)


def test_enroll_without_consent_writes_nothing(monkeypatch):
    monkeypatch.setattr('builtins.input', lambda _: 'ο')
    monkeypatch.setattr(prosopa, 'connect', lambda a: pytest.fail('no Oracle without consent'))
    monkeypatch.setattr(prosopa, 'open_camera', lambda n: pytest.fail('no camera without consent'))
    with pytest.raises(SystemExit, match='συγκατάθεση'):
        prosopa.main(['enroll', 'Νίκος', '--consent-by', 'γραμματεία (lab)'])


class FakeCapture:
    """A camera that opens, and gives black frames or a picture (by the way it was opened);
    stalls: how many reads fail, after the first picture, for each way (as MSMF does at times)."""
    pictures, stalls, opened = {}, {}, []

    def __init__(self, n, api):
        self.api, self.released, self.reads, self.props = api, False, 0, {}
        self.opened.append(api)

    def isOpened(self):
        return self.api in self.pictures

    def set(self, prop, value):
        self.props[prop] = value

    def read(self):
        self.reads += 1
        if self.reads > 1 and self.stalls.get(self.api, 0) > 0:
            self.stalls[self.api] -= 1
            return False, None
        return True, self.pictures[self.api]

    def release(self):
        self.released = True


@pytest.fixture
def fake_camera(monkeypatch):
    monkeypatch.setattr(prosopa.cv2, 'VideoCapture', FakeCapture)
    monkeypatch.setattr(prosopa, 'backends', lambda only=None: [('A', 1, None), ('B', 2, 'MJPG'), ('C', 3, None)])
    monkeypatch.setattr(prosopa.Camera, 'WAIT', 0.3)
    monkeypatch.setattr(prosopa.time, 'sleep', lambda s: None)
    FakeCapture.pictures.clear()
    FakeCapture.stalls.clear()
    FakeCapture.opened.clear()
    return FakeCapture.pictures


def test_camera_black_one_way_picture_the_other(fake_camera):
    fake_camera.clear()
    fake_camera.update({1: np.zeros((480, 640, 3), np.uint8), 2: noise(5)})
    cam = prosopa.open_camera(0)
    assert cam.cap.api == 2 and not cam.cap.released
    assert cam.cap.props[prosopa.cv2.CAP_PROP_FRAME_WIDTH] == 640     # (MJPG 640x480 asked for)


def test_camera_only_black_says_why(fake_camera):
    fake_camera.clear()
    fake_camera.update({1: np.zeros((480, 640, 3), np.uint8), 2: np.full((480, 640, 3), 10, np.uint8)})
    with pytest.raises(SystemExit, match='δεν δίνει εικόνα'):
        prosopa.open_camera(0)


def test_dark_room_is_not_black():
    dark = np.full((480, 640, 3), 5, np.uint8)
    dark[200:260, 300:340] = 40
    assert prosopa.lit(dark) and not prosopa.lit(np.zeros((4, 4, 3), np.uint8)) and not prosopa.lit(None)


def test_camera_a_few_misses_are_waited_for(fake_camera):
    fake_camera.update({1: noise(6)})
    FakeCapture.stalls[1] = 3               # (3 misses: less than the WAIT)
    cam = prosopa.open_camera(0)
    assert cam.read() is not None and FakeCapture.opened == [1]


def test_camera_that_stops_is_opened_again(fake_camera):
    fake_camera.update({1: noise(7), 2: noise(8)})
    FakeCapture.stalls[1] = 10 ** 12         # (the first way stops for good after its first frame)
    cam = prosopa.open_camera(0)
    assert cam.read() is not None
    assert FakeCapture.opened == [1, 1, 2] and cam.cap.api == 2


def test_camera_that_stops_for_good_says_so(fake_camera):
    fake_camera.update({1: noise(9)})
    FakeCapture.stalls[1] = 10 ** 12
    cam = prosopa.open_camera(0)
    FakeCapture.stalls[1] = 10 ** 12
    with pytest.raises(SystemExit, match='σταμάτησε'):
        cam.read()


def test_a_way_that_gives_no_frame_is_left_at_once(fake_camera):
    fake_camera.update({1: noise(10), 2: noise(11)})
    FakeCapture.stalls[1] = 10 ** 12
    real = FakeCapture.read

    def first_read_fails(self):            # (the first way: no frame at all, as MSMF did)
        if self.api == 1:
            return False, None
        return real(self)
    FakeCapture.read = first_read_fails
    try:
        t = time.monotonic()
        cam = prosopa.open_camera(0)
        assert cam.cap.api == 2 and time.monotonic() - t < 0.2
    finally:
        FakeCapture.read = real


def test_windows_ways_start_with_dshow_mjpg(monkeypatch):
    monkeypatch.setattr(prosopa.sys, 'platform', 'win32')
    assert [w[0] for w in prosopa.backends()] == ['DSHOW-MJPG', 'DSHOW', 'MSMF']
    assert prosopa.backends('msmf') == [('MSMF', prosopa.cv2.CAP_MSMF, None)]


def test_camtest_says_which_way_works(fake_camera, monkeypatch, capsys):
    import camtest
    fake_camera.update({1: np.zeros((480, 640, 3), np.uint8), 2: noise(12)})
    monkeypatch.setattr(camtest.time, 'monotonic', iter(range(0, 10 ** 6)).__next__)
    camtest.main([])
    out = capsys.readouterr().out
    assert 'C           ... δεν ανοίγει' in out and 'Δουλεύει: B.' in out and '--way B' in out
