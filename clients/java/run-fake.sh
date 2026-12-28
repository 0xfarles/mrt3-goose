#!/bin/sh
# Launch MRT3 Live Console in offline simulator mode (no Hello A2A needed).
set -e
cd "$(dirname "$0")"
mvn -q -DskipTests install
exec mvn -q -pl mrt-ui exec:exec -Dmrt.args="--fake $*"
