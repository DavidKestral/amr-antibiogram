
create table "admin"."vt_orgrq" (
	"status" integer not null default '0',
	"key" integer not null default '0',
	"organismkey" integer not null default '0',
	"organismresultkey" integer not null default '0',
	"deviceid" tinyint not null default '0',
	"manualid" tinyint not null default '0',
	"isolatenumber" smallint not null default '0',
	"outstanding" bit not null default '0',
	"released" bit not null default '0',
	"notify" bit not null default '0',
	"edited" bit not null default '0',
	"isfinal" bit not null default '0',
	"ispreliminary" bit not null default '0',
	"organismcount" character (20) not null default '',
	"vitekbionumber" character (20) not null default '',
	"organismprobability" character (8) not null default '',
	"whocreated" integer not null default '0',
	"datecreated" timestamp,
	"whomodified" integer not null default '0',
	"datemodified" timestamp)
;
set schema user;
