-- FR_API.sql -- what the camera PC may do (FR_CAM: only this package; INSTALL.sql). The errors: FR-7xx.
--
--   new_person   a person, with the consent given (to whom): its id
--   add_face     a print of its face (VECTOR(128): the model SFace of the client)
--   identify     the nearest print of a person still active: who, if near enough (THRESHOLD); what was seen noted
--   forget       the person, its prints and all it was seen: gone (the right to be forgotten)
--   purge        fr_seen older than SEEN_DAYS (the job FR_PURGE, every night)
create or replace package fr_api as
  function new_person(p_name nvarchar2, p_details nvarchar2, p_consent_by nvarchar2) return number;
  procedure add_face(p_person_id number, p_embedding vector, p_camera varchar2 default null);
  procedure identify(p_embedding vector, p_camera varchar2,
                     o_person_id out number, o_name out nvarchar2, o_details out nvarchar2, o_distance out number);
  procedure forget(p_person_id number);
  procedure purge;
  -- the people: id, name, details, consent_at, consent_by, faces (how many prints), last_seen
  function people return sys_refcursor;
end fr_api;
/

create or replace package body fr_api as
  procedure fail(n number, text varchar2) is
  begin
    raise_application_error(-20700 - n, 'FR-' || (700 + n) || ': ' || text);
  end;

  function setting(p_name varchar2, p_default number) return number is
    v varchar2(200);
  begin
    select max(value) into v from fr_setting where name = p_name;
    return nvl(to_number(v default null on conversion error, '9999999990D9999', 'NLS_NUMERIC_CHARACTERS=''.,'''),
               p_default);
  end;

  function new_person(p_name nvarchar2, p_details nvarchar2, p_consent_by nvarchar2) return number is
    v_id number;
  begin
    if trim(p_name) is null then
      fail(1, 'Το άτομο θέλει όνομα');
    end if;
    if trim(p_consent_by) is null then
      fail(2, 'Χωρίς συγκατάθεση δεν γίνεται εγγραφή: σε ποιον τη δήλωσε;');
    end if;
    insert into fr_person (name, details, consent_at, consent_by)
    values (trim(p_name), trim(p_details), sysdate, trim(p_consent_by))
    returning id into v_id;
    commit;
    return v_id;
  end;

  procedure add_face(p_person_id number, p_embedding vector, p_camera varchar2 default null) is
    n number;
  begin
    select count(*) into n from fr_person where id = p_person_id and active = 'Y';
    if n = 0 then
      fail(3, 'Δεν υπάρχει ενεργό άτομο ' || p_person_id);
    end if;
    if p_embedding is null or vector_dimension_count(p_embedding) <> 128 then
      fail(4, 'Το αποτύπωμα θέλει 128 αριθμούς (SFace)');
    end if;
    insert into fr_face (person_id, embedding, camera) values (p_person_id, p_embedding, substr(p_camera, 1, 50));
    commit;
  end;

  procedure identify(p_embedding vector, p_camera varchar2,
                     o_person_id out number, o_name out nvarchar2, o_details out nvarchar2, o_distance out number) is
    best_person number;
    cam varchar2(50) := nvl(substr(p_camera, 1, 50), '-');
    every number := setting('SEEN_EVERY', 60);
    n number;
  begin
    if p_embedding is null or vector_dimension_count(p_embedding) <> 128 then
      fail(4, 'Το αποτύπωμα θέλει 128 αριθμούς (SFace)');
    end if;
    -- the nearest print of a person still active (exact: a few hundred prints need no index)
    begin
      select f.person_id, vector_distance(f.embedding, p_embedding, cosine)
        into best_person, o_distance
        from fr_face f join fr_person p on p.id = f.person_id
       where p.active = 'Y'
       order by vector_distance(f.embedding, p_embedding, cosine)
       fetch first 1 rows only;
    exception
      when no_data_found then null;                     -- (nobody yet)
    end;
    if best_person is not null and o_distance <= setting('THRESHOLD', 0.60) then
      o_person_id := best_person;
      select name, details into o_name, o_details from fr_person where id = best_person;
    end if;
    -- noted: once per SEEN_EVERY seconds for the same person (or the unknown) at the same camera
    select count(*) into n from fr_seen
     where decode(person_id, o_person_id, 1, 0) = 1 and camera = cam
       and at > systimestamp - numtodsinterval(every, 'SECOND');
    if n = 0 then
      insert into fr_seen (person_id, distance, camera) values (o_person_id, round(o_distance, 4), cam);
    end if;
    commit;
  end;

  procedure forget(p_person_id number) is
  begin
    delete from fr_person where id = p_person_id;       -- (its prints and its fr_seen: on delete cascade)
    if sql%rowcount = 0 then
      fail(3, 'Δεν υπάρχει άτομο ' || p_person_id);
    end if;
    commit;
  end;

  procedure purge is
    days number := setting('SEEN_DAYS', 30);
  begin
    delete from fr_seen where at < systimestamp - numtodsinterval(days, 'DAY');
    commit;
  end;

  function people return sys_refcursor is
    c sys_refcursor;
  begin
    open c for
      select p.id, p.name, p.details, p.consent_at, p.consent_by,
             (select count(*) from fr_face f where f.person_id = p.id) faces,
             (select max(s.at) from fr_seen s where s.person_id = p.id) last_seen
        from fr_person p
       where p.active = 'Y'
       order by p.name;
    return c;
  end;
end fr_api;
/
show errors package body fr_api
