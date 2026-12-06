#!/bin/bash
# Compatibility launcher.
exec bash "$(cd "$(dirname "$0")/../.." && pwd)/scripts/idm/run_idm_tonight.sh" "$@"
