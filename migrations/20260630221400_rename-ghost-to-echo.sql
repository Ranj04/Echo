alter table public.ghost_sessions rename to echo_sessions;

alter index if exists ghost_sessions_user_created_idx rename to echo_sessions_user_created_idx;
alter index if exists ghost_sessions_report_gin_idx rename to echo_sessions_report_gin_idx;

-- Storage policies for the echo-runs bucket live in
-- 20261214000000_fix-echo-runs-storage-policies.sql (the versions that used to be
-- here referenced `bucket` / `uploaded_by`, which Supabase's storage.objects
-- doesn't have).
