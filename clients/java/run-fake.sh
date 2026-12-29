#!/bin/sh
# Launch MRT3 Live Console in offline simulator mode (no Hello A2A needed).
set -e
cd "$(dirname "$0")"
mvn -q -DskipTests install
mvn -q -pl mrt-ui dependency:build-classpath -Dmdep.outputFile=target/runtime.cp
exec java --enable-native-access=ALL-UNNAMED \
    -cp "mrt-ui/target/classes:mrt-core/target/classes:$(cat mrt-ui/target/runtime.cp)" \
    com.mrt3.control.ui.MrtStandaloneApp --fake "$@"
