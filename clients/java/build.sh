#!/bin/sh
# Build, test, and install com.mrt3:mrt-core and mrt-ui into ~/.m2 (mavenLocal).
set -e
cd "$(dirname "$0")"
exec mvn clean install
