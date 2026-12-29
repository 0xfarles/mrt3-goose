#!/bin/sh
# Launch MRT3 Live Console with embedded bridge on 127.0.0.1:62422.
# Open "MRT3 - Hello A2A.app" AFTER launching this console (quit it first if open).
set -e
cd "$(dirname "$0")"
mvn -q -DskipTests install
mvn -q -pl mrt-ui dependency:build-classpath -Dmdep.outputFile=target/runtime.cp
exec java --enable-native-access=ALL-UNNAMED \
    -cp "mrt-ui/target/classes:mrt-core/target/classes:$(cat mrt-ui/target/runtime.cp)" \
    com.mrt3.control.ui.MrtStandaloneApp "$@"
