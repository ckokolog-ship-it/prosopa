-- INSTALL.sql -- the database of prosopa, as its owner FR, from this folder:
--
--   sqlplus fr@//localhost/fr_rw @INSTALL.sql
--
-- A second run is safe: the tables stay, the package is replaced. Its files are UTF-8: before sqlplus
-- NLS_LANG=GREEK_GREECE.AL32UTF8 (Windows: set, Linux: export).
set define off
set feedback off
whenever sqlerror exit failure rollback
alter session set ddl_lock_timeout = 60;

prompt == the tables
@@FR_TABLES.sql
prompt == the package FR_API
@@FR_API.sql
declare
  n number;
begin
  select count(*) into n from user_errors where name = 'FR_API';
  if n > 0 then
    raise_application_error(-20799, 'FR-799: the package FR_API has errors (see above)');
  end if;
end;
/
prompt == FR_CAM: only the package
grant execute on fr_api to fr_cam;
prompt == the job of every night: what was seen, older than SEEN_DAYS, deleted
begin
  dbms_scheduler.create_job(job_name => 'FR_PURGE', job_type => 'PLSQL_BLOCK',
    job_action => 'begin fr_api.purge; end;', repeat_interval => 'FREQ=DAILY;BYHOUR=3;BYMINUTE=17',
    enabled => true, comments => 'prosopa: fr_seen older than SEEN_DAYS');
exception
  when others then
    if sqlcode <> -27477 then raise; end if;          -- (there already)
end;
/
prompt == FR INSTALL OK
exit
