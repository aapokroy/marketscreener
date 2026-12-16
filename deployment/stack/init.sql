\getenv app_password MS_POSTGRES_PASSWORD
\getenv reader_password MS_DASHBOARD_PASSWORD
CREATE ROLE market LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'app_password';
CREATE ROLE ms_dashboard LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'reader_password';
ALTER ROLE ms_dashboard SET default_transaction_read_only = on;
ALTER ROLE ms_dashboard SET statement_timeout = '5s';
GRANT CONNECT ON DATABASE market TO market, ms_dashboard;
GRANT USAGE, CREATE ON SCHEMA public TO market;
GRANT USAGE ON SCHEMA public TO ms_dashboard;
