#!/bin/sh
# Launch MRT3 Live Console with embedded bridge on 127.0.0.1:62422.
# Open "MRT3 - Hello A2A.app" AFTER launching this console (quit it first if open).
set -e
cd "$(dirname "$0")"
mvn -q -DskipTests install
exec mvn -q -pl mrt-ui exec:exec -Dmrt.args="$*"
