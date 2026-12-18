-- FR_TABLES.sql -- the tables of prosopa (INSTALL.sql). No picture of a face is kept: only its print, the 128
-- numbers of the model SFace (VECTOR), from which the face cannot be drawn back.

-- the people: each one only with the consent given (biometric data: GDPR article 9), when and to whom
create table if not exists fr_person (
  id          number generated always as identity primary key,
  name        nvarchar2(100) not null,
  details     nvarchar2(1000),
  consent_at  date not null,
  consent_by  nvarchar2(100) not null,
  active      char(1) default 'Y' not null constraint fr_person_active check (active in ('Y', 'N')),
  created_at  date default sysdate not null
);

-- the prints of a face: several of each person (angles, light); gone with the person
create table if not exists fr_face (
  id          number generated always as identity primary key,
  person_id   number not null constraint fr_face_person references fr_person on delete cascade,
  embedding   vector(128, float32) not null,
  camera      varchar2(50),
  created_at  date default sysdate not null
);
create index if not exists fr_face_person_ix on fr_face (person_id);

-- who was seen, when, by which camera (person_id empty: someone not known); kept SEEN_DAYS, then deleted
create table if not exists fr_seen (
  id          number generated always as identity primary key,
  at          timestamp default systimestamp not null,
  person_id   number constraint fr_seen_person references fr_person on delete cascade,
  distance    number(6, 4),
  camera      varchar2(50)
);
create index if not exists fr_seen_at_ix on fr_seen (at);
create index if not exists fr_seen_person_ix on fr_seen (person_id, camera, at);

create table if not exists fr_setting (
  name   varchar2(30) primary key,
  value  varchar2(200)
);
-- THRESHOLD: the largest cosine distance still the same person (SFace: OpenCV says a cosine similarity of 0.363
-- and above, a distance of 0.637; here a little stricter). SEEN_EVERY: seconds between two rows of fr_seen of one
-- person at one camera. SEEN_DAYS: how long fr_seen is kept.
merge into fr_setting s using (
  select 'THRESHOLD' name, '0.60' value from dual union all
  select 'SEEN_EVERY', '60' from dual union all
  select 'SEEN_DAYS', '30' from dual) v on (s.name = v.name)
when not matched then insert (name, value) values (v.name, v.value);
commit;
