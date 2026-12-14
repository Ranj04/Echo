alter table public.echo_sessions
  add column if not exists report jsonb,
  add column if not exists clip_url text,
  add column if not exists clip_key text,
  add column if not exists keypoints_url text,
  add column if not exists keypoints_key text,
  add column if not exists report_url text,
  add column if not exists report_key text;

create index if not exists echo_sessions_report_gin_idx
  on public.echo_sessions using gin (report);

-- Storage policies for the echo-runs bucket live in
-- 20261214000000_fix-echo-runs-storage-policies.sql. The versions that used to be
-- here referenced `bucket` / `uploaded_by`, which don't exist on Supabase's
-- storage.objects (it has `bucket_id` / `owner_id`), so they failed to apply.
