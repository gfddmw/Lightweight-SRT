package com.example.srt_app.ml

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
}
