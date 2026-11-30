-- Run only in the dedicated assessment project, in Supabase SQL Editor.
begin;
create table public.tt_cat_players (
  id uuid primary key, token_hash text unique not null, alias text unique not null,
  created_at timestamptz not null default now()
);
create table public.tt_cat_calibrations (
  version text primary key, bank_hash text not null, parameters jsonb not null,
  diagnostics jsonb not null default '{}', created_at timestamptz not null default now()
);
create table public.tt_cat_attempts (
  id uuid primary key, player_id uuid not null references public.tt_cat_players(id),
  version text not null, bank_hash text not null, round_id text not null,
  mode text not null check(mode in ('practice','ranked')),
  started_at timestamptz not null default now(), finished_at timestamptz, pending jsonb,
  theta double precision, se double precision, score integer,
  check(score is null or (finished_at is not null and mode='ranked'))
);
create unique index tt_cat_one_ranked_per_round on public.tt_cat_attempts(player_id,round_id) where mode='ranked';
create table public.tt_cat_responses (
  attempt_id uuid not null references public.tt_cat_attempts(id), item_id text not null,
  position int not null check(position between 1 and 20),
  lecture int not null check(lecture between 1 and 10),
  selected_key text not null check(selected_key in ('A','B','C','D')),
  displayed_order jsonb not null, correct int not null check(correct in (0,1)),
  beta double precision not null, theta_before double precision not null,
  theta_after double precision not null, se_after double precision not null,
  elapsed_seconds double precision not null check(elapsed_seconds >= 0),
  selection_rule text not null, answered_at timestamptz not null default now(),
  primary key(attempt_id,item_id), unique(attempt_id,position)
);
create index tt_cat_responses_item on public.tt_cat_responses(item_id);
alter table public.tt_cat_players enable row level security;
alter table public.tt_cat_calibrations enable row level security;
alter table public.tt_cat_attempts enable row level security;
alter table public.tt_cat_responses enable row level security;
revoke all on public.tt_cat_players,public.tt_cat_calibrations,public.tt_cat_attempts,public.tt_cat_responses from public,anon,authenticated;
grant select,insert on public.tt_cat_players,public.tt_cat_calibrations,public.tt_cat_responses to service_role;
grant select,insert,update on public.tt_cat_attempts to service_role;
commit;
