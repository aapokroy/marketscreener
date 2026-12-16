#!/bin/sh
set -eu
case ${1:-} in
  minimal|demo|full|testing) mode=$1; shift ;;
  *) echo 'Usage: deployment/stack/run.sh minimal|demo|full|testing <compose arguments>' >&2; exit 2 ;;
esac
cd "$(dirname "$0")/../.."
# Keep each profile on its own local database even in a development shell with a DSN set.
unset MS_MODE MS_DATABASE_URL COMPOSE_PROFILES COMPOSE_PROJECT_NAME COMPOSE_FILE
unset MS_ADMIN_PASSWORD MS_POSTGRES_PASSWORD MS_DASHBOARD_PASSWORD
set -- --env-file "deployment/stack/$mode.env" "$@"
if [ "$mode" != minimal ]; then
  case ${3:-} in
    config|build)
      # Validation and builds never need to display or generate the actual passwords.
      export MS_ADMIN_PASSWORD=redacted MS_POSTGRES_PASSWORD=redacted MS_DASHBOARD_PASSWORD=redacted ;;
    *)
      umask 077
      location=${MS_STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/marketscreener}
      credentials="$location/$mode.env"
      if [ ! -f "$credentials" ]; then
        mkdir -p "$location"
        first=$(openssl rand -hex 24)
        second=$(openssl rand -hex 24)
        admin=$(openssl rand -hex 24)
        (set -C; printf 'MS_ADMIN_PASSWORD=%s\nMS_POSTGRES_PASSWORD=%s\nMS_DASHBOARD_PASSWORD=%s\n' "$admin" "$first" "$second" >"$credentials")
      fi
      set -- --env-file "$credentials" "$@" ;;
  esac
fi
if [ -n "${MS_TAPE_FILE:-}" ]; then
  case $mode in
    demo|full) export COMPOSE_FILE=docker-compose.yml:deployment/stack/tape.yml ;;
    *) echo "Recorded data are restricted to demo or full" >&2; exit 2 ;;
  esac
fi
exec docker compose "$@"
