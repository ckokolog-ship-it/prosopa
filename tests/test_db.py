"""FR_API in a real Oracle (CI: gvenzl/oracle-free 23ai), with vectors made up (no faces here).

  FR_DSN       e.g. localhost:1521/FREEPDB1
  FR_PW        the owner FR (only to look at the tables and set the settings)
  FR_CAM_PW    FR_CAM: what the camera PC is, only FR_API
"""
import array
import os
import uuid

import numpy as np
import oracledb
import pytest

DSN = os.environ.get('FR_DSN')
pytestmark = pytest.mark.skipif(not DSN, reason='no FR_DSN (an Oracle with db/INSTALL.sql)')

rng = np.random.default_rng(26)


def unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


def rand():
    return unit(rng.standard_normal(128))


def near(v, how=0.05):
    return unit(v + how * rand())


def at_distance(v, d):
    """A vector exactly d away from v (cosine distance = 1 - cos)."""
    o = rand()
    o = unit(o - float(o @ v) * v)
    return unit((1 - d) * v + np.sqrt(1 - (1 - d) ** 2) * o)


def vec(v):
    return array.array('f', v.tolist())


@pytest.fixture(scope='module')
def owner():
    c = oracledb.connect(user='fr', password=os.environ['FR_PW'], dsn=DSN)
    yield c
    c.close()


@pytest.fixture(scope='module')
def cam():
    c = oracledb.connect(user='fr_cam', password=os.environ['FR_CAM_PW'], dsn=DSN)
    yield c
    c.close()


def new_person(cam, name, faces, consent_by='γραμματεία (lab)', details=None):
    with cam.cursor() as c:
        pid = c.callfunc('fr.fr_api.new_person', int, [name, details, consent_by])
        for f in faces:
            c.callproc('fr.fr_api.add_face', [pid, vec(f), 'test'])
    return pid


def identify(cam, v, camera='test'):
    with cam.cursor() as c:
        out = [c.var(int), c.var(str), c.var(str), c.var(float)]
        c.callproc('fr.fr_api.identify', [vec(v), camera] + out)
        return tuple(o.getvalue() for o in out)


def seen(owner, camera):
    with owner.cursor() as c:
        c.execute('select person_id, distance from fr_seen where camera = :1 order by id', [camera])
        return c.fetchall()


def fr_error(e):
    return e.value.args[0].full_code


def test_known_face_is_found_with_its_details(cam):
    me = rand()
    pid = new_person(cam, 'Ελένη Δοκιμή (lab)', [near(me) for _ in range(5)], details='Λογιστήριο · εσωτ. 214')
    got_pid, name, details, dist = identify(cam, near(me))
    assert (got_pid, name, details) == (pid, 'Ελένη Δοκιμή (lab)', 'Λογιστήριο · εσωτ. 214')
    assert 0 <= dist < 0.1


def test_stranger_is_unknown_but_the_distance_is_told(cam):
    new_person(cam, 'Κάποιος (lab)', [rand()])
    pid, name, details, dist = identify(cam, rand())
    assert (pid, name, details) == (None, None, None)
    assert dist > 0.6                         # (random in 128 dimensions: ~1)


def test_the_nearest_of_two_wins(cam):
    a, b = rand(), rand()
    pa = new_person(cam, 'Α (lab)', [a])
    pb = new_person(cam, 'Β (lab)', [b])
    assert identify(cam, near(a))[0] == pa
    assert identify(cam, near(b))[0] == pb


def test_threshold_from_fr_setting(owner, cam):
    me = rand()
    pid = new_person(cam, 'Όριο (lab)', [me])
    probe = at_distance(me, 0.45)
    dist = identify(cam, probe)[3]
    assert abs(dist - 0.45) < 1e-3
    with owner.cursor() as c:
        try:
            c.execute("update fr_setting set value = :1 where name = 'THRESHOLD'", [f'{dist - 0.01:.4f}'])
            owner.commit()
            assert identify(cam, probe)[0] is None
            c.execute("update fr_setting set value = :1 where name = 'THRESHOLD'", [f'{dist + 0.01:.4f}'])
            owner.commit()
            assert identify(cam, probe)[0] == pid
        finally:
            c.execute("update fr_setting set value = '0.60' where name = 'THRESHOLD'")
            owner.commit()


def test_seen_once_a_minute_per_person_and_camera(owner, cam):
    me = rand()
    pid = new_person(cam, 'Περαστικός (lab)', [me])
    door = 'door-' + uuid.uuid4().hex[:8]
    for _ in range(4):
        identify(cam, near(me), door)
        identify(cam, rand(), door)           # (a stranger: its own row, person_id null)
    rows = seen(owner, door)
    assert sorted(r[0] is None for r in rows) == [False, True]
    assert [r[0] for r in rows if r[0] is not None] == [pid]
    identify(cam, near(me), door + 'b')       # (another camera: noted again)
    assert len(seen(owner, door + 'b')) == 1


def test_forget_takes_faces_and_seen_with_it(owner, cam):
    me = rand()
    pid = new_person(cam, 'Ξεχάστε με (lab)', [me, near(me)])
    door = 'door-' + uuid.uuid4().hex[:8]
    identify(cam, me, door)
    with cam.cursor() as c:
        c.callproc('fr.fr_api.forget', [pid])
    assert identify(cam, me)[0] != pid
    with owner.cursor() as c:
        c.execute('select (select count(*) from fr_person where id = :1), (select count(*) from fr_face '
                  'where person_id = :1), (select count(*) from fr_seen where person_id = :1) from dual', [pid])
        assert c.fetchone() == (0, 0, 0)
    with pytest.raises(oracledb.DatabaseError) as e, cam.cursor() as c:
        c.callproc('fr.fr_api.forget', [pid])
    assert fr_error(e) == 'ORA-20703'


def test_inactive_person_is_not_recognised(owner, cam):
    me = rand()
    pid = new_person(cam, 'Έφυγε (lab)', [me])
    with owner.cursor() as c:
        c.execute("update fr_person set active = 'N' where id = :1", [pid])
    owner.commit()
    assert identify(cam, me)[0] != pid
    with pytest.raises(oracledb.DatabaseError) as e, cam.cursor() as c:
        c.callproc('fr.fr_api.add_face', [pid, vec(me), 'test'])
    assert fr_error(e) == 'ORA-20703'


def test_purge_keeps_only_the_last_days(owner, cam):
    door = 'door-' + uuid.uuid4().hex[:8]
    identify(cam, rand(), door)
    with owner.cursor() as c:
        c.execute('insert into fr_seen (at, camera) values (systimestamp - interval \'31\' day, :1)', [door])
        owner.commit()
        assert len(seen(owner, door)) == 2
        c.callproc('fr_api.purge')
    assert len(seen(owner, door)) == 1


@pytest.mark.parametrize('name, consent_by, code', [
    ('', 'γραμματεία', 'ORA-20701'),
    ('   ', 'γραμματεία', 'ORA-20701'),
    ('Νίκος', None, 'ORA-20702'),
    ('Νίκος', '  ', 'ORA-20702'),
])
def test_no_name_or_no_consent_no_person(cam, name, consent_by, code):
    with pytest.raises(oracledb.DatabaseError) as e, cam.cursor() as c:
        c.callfunc('fr.fr_api.new_person', int, [name, None, consent_by])
    assert fr_error(e) == code
    assert 'FR-70' in str(e.value)


def test_wrong_size_vector_is_refused(cam):
    pid = new_person(cam, 'Μέγεθος (lab)', [rand()])
    with pytest.raises(oracledb.DatabaseError) as e, cam.cursor() as c:
        c.callproc('fr.fr_api.add_face', [pid, array.array('f', [0.1] * 64), 'test'])
    assert fr_error(e) in ('ORA-20704', 'ORA-51803')   # (ours, or Oracle's own: the dimensions do not match)
    with pytest.raises(oracledb.DatabaseError), cam.cursor() as c:
        c.callproc('fr.fr_api.add_face', [10 ** 9, vec(rand()), 'test'])


def test_people_lists_faces_and_last_seen(cam):
    me = rand()
    pid = new_person(cam, 'Λίστα (lab)', [me, near(me), near(me)], details='για τη λίστα')
    identify(cam, me, 'list-' + uuid.uuid4().hex[:8])
    with cam.cursor() as c:
        rows = c.callfunc('fr.fr_api.people', oracledb.DB_TYPE_CURSOR, []).fetchall()
    row = next(r for r in rows if r[0] == pid)
    assert row[1:3] == ('Λίστα (lab)', 'για τη λίστα')
    assert row[4] == 'γραμματεία (lab)' and row[5] == 3 and row[6] is not None


def test_the_camera_user_sees_no_tables(cam):
    for table in ('fr_person', 'fr_face', 'fr_seen', 'fr_setting'):
        with pytest.raises(oracledb.DatabaseError) as e, cam.cursor() as c:
            c.execute(f'select count(*) from fr.{table}')
        assert fr_error(e) == 'ORA-00942'
    with pytest.raises(oracledb.DatabaseError) as e, cam.cursor() as c:
        c.execute("update fr.fr_setting set value = '0.99' where name = 'THRESHOLD'")
    assert fr_error(e) == 'ORA-00942'
