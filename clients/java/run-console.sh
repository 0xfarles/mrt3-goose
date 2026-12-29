#!/bin/sh
# Launch MRT3 Live Console with embedded bridge on 127.0.0.1:62422.
# Open "MRT3 - Hello A2A.app" AFTER launching this console (quit it first if open).
set -e
cd "$(dirname "$0")"

if [ -n "${JAVA_HOME:-}" ] && [ -x "$JAVA_HOME/bin/java" ]; then
    JAVA_BIN="$JAVA_HOME/bin/java"
elif [ -x /usr/libexec/java_home ] && JH="$(/usr/libexec/java_home -v 21+ 2>/dev/null)" && [ -x "$JH/bin/java" ]; then
    JAVA_BIN="$JH/bin/java"
elif [ -x "/opt/homebrew/opt/openjdk/bin/java" ]; then
    JAVA_BIN="/opt/homebrew/opt/openjdk/bin/java"
elif [ -x "/usr/local/opt/openjdk/bin/java" ]; then
    JAVA_BIN="/usr/local/opt/openjdk/bin/java"
elif command -v java >/dev/null 2>&1; then
    JAVA_BIN="$(command -v java)"
else
    echo "ERROR: Could not locate a Java 21+ runtime (set JAVA_HOME or install openjdk)." >&2
    exit 1
fi

mvn -q -DskipTests install
mvn -q -pl mrt-ui dependency:build-classpath -Dmdep.outputFile=target/runtime.cp
exec "$JAVA_BIN" --enable-native-access=ALL-UNNAMED \
    -cp "mrt-ui/target/classes:mrt-core/target/classes:$(cat mrt-ui/target/runtime.cp)" \
    com.mrt3.control.ui.MrtStandaloneApp "$@"
