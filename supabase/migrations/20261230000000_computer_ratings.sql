-- Ratings and records of games against the computer, and column permissions on profiles.
-- The server works without this, but then shows no ratings against the computer.

begin;

-- Players may choose their name. Ratings are written by the server alone, with the service key.
revoke insert, update, delete on public.profiles from anon, authenticated;
grant insert (id, display_name, username_customized) on public.profiles to authenticated;
grant update (display_name, username_customized) on public.profiles to authenticated;

create table public.computer_ratings (
    player_id text primary key, -- a profile id, or "guest-" and a hash of the guest's secret
    name text not null,
    rating double precision not null,
    rd double precision not null,
    volatility double precision not null,
    games integer not null
);

create table public.computer_games (
    id text primary key,
    played_at timestamptz not null,
    player_id text not null,
    level text not null,
    bot text not null,
    seat smallint not null,
    score real not null check (score in (0, 0.5, 1)), -- what the player scored
    ending text not null,
    rating_before double precision not null,
    rating_after double precision not null,
    record jsonb not null
);
create index computer_games_played_at on public.computer_games (played_at desc, id);
create index computer_games_player_bot on public.computer_games (player_id, bot);

-- No policies: with row-level security on, only the service key gets through.
alter table public.computer_ratings enable row level security;
alter table public.computer_games enable row level security;
revoke all on public.computer_ratings, public.computer_games from public, anon, authenticated;
grant select, insert, update on public.computer_ratings, public.computer_games to service_role;

-- Keeps a game and the player's new rating together. Returns false if another game of the same
-- player got in first ("seen" is out of date). Saving the same game twice changes nothing.
create function public.save_computer_game(game jsonb, player jsonb, seen integer)
returns boolean
language plpgsql
security invoker
set search_path = ''
as $$
declare
    played integer;
begin
    perform pg_advisory_xact_lock(hashtextextended(player ->> 'player_id', 0));
    if exists (select 1 from public.computer_games g where g.id = game ->> 'id') then
        return true;
    end if;
    select r.games into played
    from public.computer_ratings r
    where r.player_id = player ->> 'player_id';
    if coalesce(played, 0) <> seen then
        return false;
    end if;
    insert into public.computer_games
    select * from jsonb_populate_record(null::public.computer_games, game);
    insert into public.computer_ratings
    select * from jsonb_populate_record(null::public.computer_ratings, player)
    on conflict (player_id) do update set
        name = excluded.name,
        rating = excluded.rating,
        rd = excluded.rd,
        volatility = excluded.volatility,
        games = excluded.games;
    return true;
end;
$$;

-- [player, bot, points the player scored, games] for every pair that has met.
create function public.computer_results()
returns jsonb
language sql
stable
security invoker
set search_path = ''
as $$
    select coalesce(jsonb_agg(jsonb_build_array(t.player_id, t.bot, t.points, t.n)), '[]'::jsonb)
    from (
        select g.player_id, g.bot, sum(g.score) as points, count(*) as n
        from public.computer_games g
        group by g.player_id, g.bot
    ) t;
$$;

revoke execute on function public.save_computer_game(jsonb, jsonb, integer)
    from public, anon, authenticated;
revoke execute on function public.computer_results() from public, anon, authenticated;
grant execute on function public.save_computer_game(jsonb, jsonb, integer) to service_role;
grant execute on function public.computer_results() to service_role;

commit;
