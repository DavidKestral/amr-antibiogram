
create table "admin"."vt_org" (
	"status" integer not null default '0',
	"key" integer not null default '0',
	"code" character (10) not null default '',
	"description" character (50) not null default '',
	"shortname" character (15) not null default '',
	"notify" bit not null default '0',
	"primarycategorykey" integer not null default '0',
	"secondarycategorykey" integer not null default '0',
	"preliminary" tinyint not null default '0',
	"organismtype" tinyint not null default '0',
	"externalcode" character (16) not null default '',
	"loinccode" character (20) not null default '',
	"snomedcodekey" integer not null default '0',
	"snomeddescriptionkey" integer not null default '0',
	"isreleasable" bit not null default '0',
	"whocreated" integer not null default '0',
	"whomodified" integer not null default '0',
	"datecreated" timestamp,
	"datemodified" timestamp)
;
set schema user;
