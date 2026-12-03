-- 2027 readiness (decision 29): the API reads the scraper's versioned tracker_v2 views instead of its tables.
--
-- Apply BEFORE deploying the code that reads tracker_v2, so the web service can read the views. Safe to run again.
-- It does nothing if api_reader does not exist. The views run with their owner's privileges, so api_reader needs
-- USAGE on the schema and SELECT on the views, and no access to the scraper's tables (web-scraper TRACKER_INTERFACE.md).
-- Remove the old table grants with 005_api_reader_revoke_public.sql once the new code is live.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'api_reader') THEN
        RAISE NOTICE 'api_reader does not exist; nothing to do';
        RETURN;
    END IF;
    GRANT USAGE ON SCHEMA tracker_v2 TO api_reader;
    GRANT SELECT ON ALL TABLES IN SCHEMA tracker_v2 TO api_reader;
END $$;
