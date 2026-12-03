-- 2027 readiness (decision 29): take back the scraper-table access migration 002 gave api_reader.
--
-- Apply only AFTER the code that reads tracker_v2 is deployed on Render and /teams works (004 must already be
-- applied). Until then the running service still reads these tables. Safe to run again.

DO $$
DECLARE t text;
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'api_reader') THEN
        RAISE NOTICE 'api_reader does not exist; nothing to do';
        RETURN;
    END IF;
    FOREACH t IN ARRAY ARRAY['schools', 'school_seasons', 'team_seasons', 'team_season_stats', 'game_teams', 'games'] LOOP
        EXECUTE format('REVOKE SELECT ON public.%I FROM api_reader', t);
        IF EXISTS (SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = t AND policyname = 'api_reader_select') THEN
            EXECUTE format('DROP POLICY api_reader_select ON public.%I', t);
        END IF;
    END LOOP;
    REVOKE USAGE ON SCHEMA public FROM api_reader;
END $$;
