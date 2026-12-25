#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source /etc/profile.d/openlet.sh
cd "${APP_DIR}"
exec "$@"
