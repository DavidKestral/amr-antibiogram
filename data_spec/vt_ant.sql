
create table "admin"."vt_ant" (
	"status" integer not null default '0',
	"key" integer not null default '0',
	"code" character (10) not null default '',
	"description" character (50) not null default '',
	"shortname" character (15) not null default '',
	"order" integer not null default '0',
	"reportname" character (15) not null default '',
	"isstandard" bit not null default '0',
	"externalcode" character (16) not null default '',
	"loinccode" character (20) not null default '',
	"snomedcodekey" integer not null default '0',
	"snomeddescriptionkey" integer not null default '0',
	"whocreated" integer not null default '0',
	"whomodified" integer not null default '0',
	"datecreated" timestamp,
	"datemodified" timestamp)
;
set schema user;
