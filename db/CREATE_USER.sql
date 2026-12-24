-- CREATE_USER.sql -- the two users of prosopa, once, as SYSTEM (or SYS) in the PDB (FRPDB: bank dg/pdb.sh).
-- (Not as its admin fradmin: it has only PDB_DBA, which sees no DBA_ views and creates no users.)
--
--   sqlplus system@//localhost/fr_rw @CREATE_USER.sql
--   or, on db1:  sqlplus / as sysdba   then   alter session set container = FRPDB;   @CREATE_USER.sql
--
--   FR       the owner: the tables and the package FR_API
--   FR_CAM   the camera PC: only CREATE SESSION and EXECUTE on FR.FR_API (never a table)
--
-- It asks the two passwords, hidden; they are written in no file. Then: sqlplus fr@//localhost/fr_rw @INSTALL.sql
set verify off
accept fr_pw char prompt 'Password of the user FR: ' hide
accept cam_pw char prompt 'Password of the user FR_CAM: ' hide
whenever sqlerror exit failure
declare
  n number;
begin
  select count(*) into n from dba_tablespaces where tablespace_name = 'USERS';
  if n = 0 then
    execute immediate 'create tablespace users datafile size 100m autoextend on next 100m maxsize 10g';
  end if;
end;
/
create user if not exists fr identified by "&fr_pw" default tablespace users quota unlimited on users;
alter user fr identified by "&fr_pw";
grant create session, create table, create view, create sequence, create procedure, create job to fr;
create user if not exists fr_cam identified by "&cam_pw";
alter user fr_cam identified by "&cam_pw";
grant create session to fr_cam;
undefine fr_pw
undefine cam_pw
prompt == the users FR and FR_CAM: OK
exit
