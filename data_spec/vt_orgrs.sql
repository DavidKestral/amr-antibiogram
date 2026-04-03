
create table "admin"."vt_orgrs" (
	"status" integer not null default '0',
	"key" integer not null default '0',
	"patientkey" integer not null default '0',
	"resultkey" integer not null default '0',
	"whocreated" integer not null default '0',
	"datecreated" timestamp)
;
set schema user;
