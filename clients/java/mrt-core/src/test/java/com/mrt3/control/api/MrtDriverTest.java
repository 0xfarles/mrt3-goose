package com.mrt3.control.api;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;

class MrtDriverTest {

    @Test
    void throwingListenerDoesNotBlockSubsequentListenersOrOnDone() {
        FakeMrtApi api = new FakeMrtApi();
        AtomicInteger goodListenerCalls = new AtomicInteger();
        AtomicBoolean onDoneCalled = new AtomicBoolean();

        try (MrtDriver driver = new MrtDriver(api, Runnable::run)) {
            driver.addStateListener(reply -> {
                throw new RuntimeException("boom in listener");
            });
            driver.addStateListener(reply -> goodListenerCalls.incrementAndGet());

            driver.submit(MrtApi::status, reply -> {
                assertTrue(reply.ok());
                onDoneCalled.set(true);
            });
            driver.awaitIdle();
        }

        assertEquals(1, goodListenerCalls.get());
        assertTrue(onDoneCalled.get(), "onDone must still run even if an earlier listener threw");
    }
}
