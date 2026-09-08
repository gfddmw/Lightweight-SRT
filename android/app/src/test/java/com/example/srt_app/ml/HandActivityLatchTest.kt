package com.example.srt_app.ml

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class HandActivityLatchTest {
    @Test
    fun `short hand dropout keeps active cadence`() {
        val latch = HandActivityLatch(activeHoldMs = 800L)

        latch.observe(timestampMs = 1_000L, handsObserved = true)
        latch.observe(timestampMs = 1_200L, handsObserved = false)

        assertTrue(latch.isActive(timestampMs = 1_799L))
        assertFalse(latch.isActive(timestampMs = 1_801L))
    }

    @Test
    fun `latch starts inactive and reset clears activity`() {
        val latch = HandActivityLatch(activeHoldMs = 800L)

        assertFalse(latch.isActive(timestampMs = 500L))
        latch.observe(timestampMs = 500L, handsObserved = true)
        assertTrue(latch.isActive(timestampMs = 500L))
        latch.reset()
        assertFalse(latch.isActive(timestampMs = 500L))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `active hold must not be negative`() {
        HandActivityLatch(activeHoldMs = -1L)
    }
}
