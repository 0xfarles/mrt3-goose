package com.mrt3.control;

import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;

/**
 * Architectural guardrail: {@code mrt-core} must stay 100% headless with zero
 * Swing, AWT, or FlatLaf imports so CLI tools, servers, and any Java UI
 * toolkit can consume it cleanly.
 */
class MrtCoreHasNoSwingTest {

    @Test
    void noUiImportsInMrtCoreSources() throws IOException {
        Path srcRoot = Path.of("src/main/java");
        List<String> violations = new ArrayList<>();
        try (Stream<Path> files = Files.walk(srcRoot)) {
            for (Path file : files.filter(p -> p.toString().endsWith(".java")).toList()) {
                for (String line : Files.readAllLines(file)) {
                    String trimmed = line.trim();
                    if (trimmed.startsWith("import javax.swing.")
                            || trimmed.startsWith("import java.awt.")
                            || trimmed.startsWith("import com.formdev.flatlaf.")) {
                        violations.add(srcRoot.relativize(file) + ": " + trimmed);
                    }
                }
            }
        }
        assertTrue(violations.isEmpty(), "mrt-core must remain headless; found UI imports: " + violations);
    }
}
