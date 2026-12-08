package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class GestureEndpointDetectorTest {
    private val detector = GestureEndpointDetector(
        motionThreshold = 0.02f,
        stableDurationMs = 700L,
        minimumBufferedFrames = 32,
    )

    @Test
    fun `stable gesture ends only after duration and minimum frames`() {
        assertFalse(detector.update(timestampMs = 1_000L, motion = 0.01f, bufferedFrames = 20))
        assertFalse(detector.update(timestampMs = 1_699L, motion = 0.01f, bufferedFrames = 32))
        assertTrue(detector.update(timestampMs = 1_700L, motion = 0.01f, bufferedFrames = 32))
        assertFalse(detector.update(timestampMs = 1_900L, motion = 0.01f, bufferedFrames = 40))
    }

    @Test
    fun `movement cancels the pending endpoint and starts a new stable segment`() {
        assertFalse(detector.update(timestampMs = 1_000L, motion = 0.01f, bufferedFrames = 32))
        assertFalse(detector.update(timestampMs = 1_500L, motion = 0.03f, bufferedFrames = 40))
        assertFalse(detector.update(timestampMs = 1_800L, motion = 0.01f, bufferedFrames = 45))
        assertTrue(detector.update(timestampMs = 2_500L, motion = 0.01f, bufferedFrames = 60))
    }

    @Test
    fun `reset clears endpoint history`() {
        detector.update(timestampMs = 1_000L, motion = 0.01f, bufferedFrames = 32)
        assertTrue(detector.update(timestampMs = 1_700L, motion = 0.01f, bufferedFrames = 32))

        detector.reset()

        assertFalse(detector.update(timestampMs = 2_000L, motion = 0.01f, bufferedFrames = 32))
    }

    @Test
    fun `unified evaluator emits speculate then finalize across stillness to hand drop`() {
        val unified = GestureEndpointDetector(
            motionThreshold = 0.28f,
            stableDurationMs = 400L,
            minimumBufferedFrames = 32,
            speculativeDurationMs = 150L,
        )
        // Hands slow down in frame
        assertEquals(EndpointSignal.NONE, unified.evaluate(1_000L, motion = 0.10f, bufferedFrames = 40, handsPresent = true))
        // 150ms later -> speculate fires once
        assertEquals(EndpointSignal.SPECULATE, unified.evaluate(1_150L, motion = 0.08f, bufferedFrames = 42, handsPresent = true))
        assertEquals(EndpointSignal.NONE, unified.evaluate(1_250L, motion = 0.05f, bufferedFrames = 44, handsPresent = true))
        // Hands drop out of frame -> continues on the SAME clock (no 800ms reset!)
        assertEquals(EndpointSignal.FINALIZE, unified.evaluate(1_400L, motion = 0.0f, bufferedFrames = 44, handsPresent = false))
        assertEquals(EndpointSignal.NONE, unified.evaluate(1_600L, motion = 0.0f, bufferedFrames = 44, handsPresent = false))
    }

    @Test
    fun `resumed motion resets speculation so a second pause can speculate again`() {
        val unified = GestureEndpointDetector(
            motionThreshold = 0.28f,
            stableDurationMs = 400L,
            minimumBufferedFrames = 32,
            speculativeDurationMs = 150L,
        )
        assertEquals(EndpointSignal.NONE, unified.evaluate(1_000L, motion = 0.10f, bufferedFrames = 40, handsPresent = true))
        assertEquals(EndpointSignal.SPECULATE, unified.evaluate(1_160L, motion = 0.10f, bufferedFrames = 42, handsPresent = true))
        // User keeps signing -> timer resets
        assertEquals(EndpointSignal.NONE, unified.evaluate(1_250L, motion = 0.90f, bufferedFrames = 45, handsPresent = true))
        assertEquals(EndpointSignal.NONE, unified.evaluate(1_400L, motion = 0.10f, bufferedFrames = 50, handsPresent = true))
        assertEquals(EndpointSignal.SPECULATE, unified.evaluate(1_550L, motion = 0.05f, bufferedFrames = 52, handsPresent = true))
        assertEquals(EndpointSignal.FINALIZE, unified.evaluate(1_800L, motion = 0.05f, bufferedFrames = 56, handsPresent = true))
    }

    @Test
    fun `hands dropped finalizes faster than in-frame stillness while preserving speculate`() {
        val balanced = GestureEndpointDetector(
            motionThreshold = 0.28f,
            stableDurationMs = 280L,
            minimumBufferedFrames = 32,
            speculativeDurationMs = 80L,
            handsDroppedDurationMs = 180L,
        )
        assertEquals(EndpointSignal.NONE, balanced.evaluate(1_000L, motion = 0.05f, bufferedFrames = 40, handsPresent = true))
        assertEquals(EndpointSignal.SPECULATE, balanced.evaluate(1_080L, motion = 0.05f, bufferedFrames = 40, handsPresent = true))
        // Still in frame at +180ms -> does not finalize early
        assertEquals(EndpointSignal.NONE, balanced.evaluate(1_180L, motion = 0.05f, bufferedFrames = 40, handsPresent = true))
        // Hands exit frame at +185ms -> finalizes immediately using handsDroppedDurationMs
        assertEquals(EndpointSignal.FINALIZE, balanced.evaluate(1_185L, motion = 0.0f, bufferedFrames = 40, handsPresent = false))
    }
}
