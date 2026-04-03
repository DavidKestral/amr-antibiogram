
create table "admin"."vt_orgat" (
	"status" integer not null default '0',
	"key" integer not null default '0',
	"antibiotickey" integer not null default '0',
	"organismrequestkey" integer not null default '0',
	"deviceid" tinyint not null default '0',
	"manualid" tinyint not null default '0',
	"sensitivity" tinyint not null default '0',
	"mic" character (10) not null default '',
	"cutoff" character (10) not null default '',
	"whocreated" integer not null default '0',
	"datecreated" timestamp,
	"whomodified" integer not null default '0',
	"datemodified" timestamp)
;
set schema user;
