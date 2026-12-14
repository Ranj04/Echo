-- Owner-scoped policies for the private echo-runs bucket, written against
-- Supabase's storage.objects columns (`bucket_id`, `owner_id`). The server uploads
-- and signs URLs with the service role (which bypasses RLS), so these only matter
-- if a signed-in user ever talks to Storage directly: they can then reach only
-- objects they own in this bucket. RLS on storage.objects is already enabled by
-- Supabase. Idempotent.

drop policy if exists echo_runs_owner_select on storage.objects;
create policy echo_runs_owner_select
  on storage.objects
  for select
  to authenticated
  using (
    bucket_id = 'echo-runs'
    and owner_id = (select auth.uid())::text
  );

drop policy if exists echo_runs_owner_insert on storage.objects;
create policy echo_runs_owner_insert
  on storage.objects
  for insert
  to authenticated
  with check (
    bucket_id = 'echo-runs'
    and owner_id = (select auth.uid())::text
  );

drop policy if exists echo_runs_owner_update on storage.objects;
create policy echo_runs_owner_update
  on storage.objects
  for update
  to authenticated
  using (
    bucket_id = 'echo-runs'
    and owner_id = (select auth.uid())::text
  )
  with check (
    bucket_id = 'echo-runs'
    and owner_id = (select auth.uid())::text
  );

drop policy if exists echo_runs_owner_delete on storage.objects;
create policy echo_runs_owner_delete
  on storage.objects
  for delete
  to authenticated
  using (
    bucket_id = 'echo-runs'
    and owner_id = (select auth.uid())::text
  );
