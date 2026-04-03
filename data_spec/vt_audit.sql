
create table "admin"."vt_audit" (
	"status" integer not null default '0',
	"key" integer not null default '0',
	"episodekey" integer not null default '0',
	"resultkey" integer not null default '0',
	"isolate" smallint not null default '0',
	"description" character (30) not null default '',
	"name" character (15) not null default '',
	"oldvalue" character (10) not null default '',
	"newvalue" character (10) not null default '',
	"auditfile" tinyint not null default '0',
	"auditaction" tinyint not null default '0',
	"whocreated" integer not null default '0',
	"datecreated" timestamp)
;
set schema user;
