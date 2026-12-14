-- Lock down public.check_rate_limit.
--
-- It is SECURITY DEFINER in the exposed `public` schema and kept the default
-- EXECUTE grant, so anyone holding the public anon key could call it through
-- /rest/v1/rpc: bump a shared bucket (e.g. `fanout:global`) to lock real users
-- out, or pass a tiny window to make the cleanup wipe every bucket.
--
-- 1. Validate the arguments, and make cleanup independent of the caller's window
--    (rows older than 3 hours go; windows are capped at 1 hour).
-- 2. Only the service role (used by the server) may execute it.
-- Backward-compatible: same signature and return value for existing callers.

create index if not exists rate_limits_window_start_idx
  on public.rate_limits (window_start);

create or replace function public.check_rate_limit(
  p_key text,
  p_max integer,
  p_window_seconds integer
) returns boolean
language plpgsql
security definer
set search_path = public
as $$
declare
  v_window timestamptz;
  v_count integer;
begin
  if p_key is null or length(p_key) = 0 or length(p_key) > 200 then
    raise exception 'check_rate_limit: invalid key' using errcode = '22023';
  end if;
  if p_max is null or p_max < 0 then
    raise exception 'check_rate_limit: invalid max' using errcode = '22023';
  end if;
  if p_window_seconds is null or p_window_seconds < 1 or p_window_seconds > 3600 then
    raise exception 'check_rate_limit: window must be 1..3600 seconds' using errcode = '22023';
  end if;

  v_window := to_timestamp(
    floor(extract(epoch from now()) / p_window_seconds) * p_window_seconds
  );

  insert into public.rate_limits (bucket_key, window_start, count)
  values (p_key, v_window, 1)
  on conflict (bucket_key, window_start)
  do update set count = rate_limits.count + 1
  returning count into v_count;

  -- Opportunistic cleanup so the table can't grow without bound. The cutoff is
  -- fixed (3x the longest allowed window) so a short-window caller can't delete
  -- buckets that longer windows still need.
  delete from public.rate_limits
  where window_start < now() - interval '3 hours';

  return v_count <= p_max;
end;
$$;

revoke all on function public.check_rate_limit(text, integer, integer)
  from public, anon, authenticated;
grant execute on function public.check_rate_limit(text, integer, integer)
  to service_role;
