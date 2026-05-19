-- Enable RLS + owner-scoped policies on public.payment_requests
--
-- Backfills a fix that was applied to the production DB on 2026-05-19 via the
-- Supabase SQL Editor (Security Advisor flagged "RLS Disabled in Public").
--
-- Access pattern (see src/app/api/payment/*):
--   * create/verify routes  -> SSR client, authenticated user, own row only
--   * webhook route          -> service-role key, BYPASSES RLS (unaffected)
--
-- Idempotent and re-runnable. user_id is compared as text so this works
-- whether the column is uuid or text.

alter table public.payment_requests enable row level security;

-- Make the end state deterministic regardless of any pre-existing policies.
do $$
declare p record;
begin
  for p in select policyname from pg_policies
           where schemaname = 'public' and tablename = 'payment_requests'
  loop execute format('drop policy %I on public.payment_requests', p.policyname);
  end loop;
end $$;

create policy "owner read own payment_requests"
  on public.payment_requests for select
  using ((select auth.uid())::text = user_id::text);

create policy "owner insert own payment_requests"
  on public.payment_requests for insert
  with check ((select auth.uid())::text = user_id::text);

create policy "owner update own payment_requests"
  on public.payment_requests for update
  using ((select auth.uid())::text = user_id::text)
  with check ((select auth.uid())::text = user_id::text);

-- Defense-in-depth: payment_requests is server-only. All writes go through the
-- service-role client (create/verify/webhook routes). Remove it from the client
-- API surface entirely so anon/authenticated can't even see it via PostgREST or
-- GraphQL. service_role keeps access (separate grants, bypasses RLS). The RLS
-- policies above are intentionally retained as a fallback if grants are ever
-- re-added. NOTE: app code must be deployed before this runs in an existing DB.
revoke all on table public.payment_requests from anon, authenticated;
