package com.example.srt_app.ml.evaluation

import com.example.srt_app.ml.CSL_DAILY_POINT_COUNT
import com.example.srt_app.ml.HolisticFrame
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RealtimeReplayEvaluationSessionTest {
    private fun frameWith(
        hasHands: Boolean,
        handX: Float = 0.52f,
        handY: Float = 0.62f,
        leftShoulderX: Float = 0.65f,
        rightShoulderX: Float = 0.35f,
    ): HolisticFrame {
        val joints = FloatArray(CSL_DAILY_POINT_COUNT * 3)
        // Shoulders (nodes 1 & 2)
        joints[1 * 3] = leftShoulderX
        joints[1 * 3 + 1] = 0.55f
        joints[2 * 3] = rightShoulderX
        joints[2 * 3 + 1] = 0.55f
        if (hasHands) {
            for (node in 9..29) {
                joints[node * 3] = handX
                joints[node * 3 + 1] = handY
            }
            for (node in 30..50) {
                joints[node * 3] = 1.0f - handX
                joints[node * 3 + 1] = handY
            }
        }
        return HolisticFrame(joints = joints, hasHands = hasHands)
    }

    @Test
    fun `emits speculative then hold-still endpoint and accounts depth-one replacements`() {
        val session = RealtimeReplayEvaluationSession(minFrameIntervalMs = 60L)
        var t = 0L

        // Active signing for ~1.4s (>32 resampled 30fps frames), simulating occasional slow frames
        // that trigger depth-1 queue replacement.
        for (i in 0 until 24) {
            val oscillatingX = if (i % 2 == 0) 0.45f else 0.58f
            val slowMs = if (i == 5) 150L else 25L
            session.offerFrame(
                timestampMs = t,
                frame = frameWith(hasHands = true, handX = oscillatingX),
                simulatedLandmarkerMs = slowMs,
            )
            t += 66L
        }

        // Hold still for 350ms -> should cross 80ms speculative and 280ms hold-still finalize
        var finalizedCount = 0
        for (i in 0 until 7) {
            val emitted = session.offerFrame(
                timestampMs = t,
                frame = frameWith(hasHands = true, handX = 0.50f),
                simulatedLandmarkerMs = 20L,
            )
            finalizedCount += emitted.size
            t += 66L
        }

        val metrics = session.lifecycleMetrics()
        assertEquals(1, finalizedCount)
        assertEquals("hold_still", session.allSegments().single().trigger)
        assertTrue(session.allSegments().single().speculativeMatched)
        assertTrue(metrics.speculativeTriggers >= 1)
        assertTrue(metrics.maxQueueDepth <= 1)
        assertTrue("Slow frame should trigger depth-1 replacement", metrics.queueReplacements >= 1)
        assertEquals(metrics.taskSubmitted, metrics.taskCallbacks + metrics.taskBusyDrops)
    }

    @Test
    fun `valley-aware soft cap splits long continuous signing with tail overlap`() {
        val session = RealtimeReplayEvaluationSession(
            minFrameIntervalMs = 30L,
            softCapWindowStartFrames = 40,
            softCapHardFrames = 48,
            softCapOverlapFrames = 6,
            softCapValleySpeed = 0.45f,
        )
        var t = 0L
        var splits = 0

        // Fast signing for 42 resampled frames
        for (i in 0 until 42) {
            val x = if (i % 2 == 0) 0.40f else 0.60f
            splits += session.offerFrame(
                timestampMs = t,
                frame = frameWith(hasHands = true, handX = x),
                simulatedLandmarkerMs = 10L,
            ).size
            t += 33L
        }
        // Brief low-velocity valley triggers soft_cap_valley before hard cap
        splits += session.offerFrame(
            timestampMs = t,
            frame = frameWith(hasHands = true, handX = 0.602f),
            simulatedLandmarkerMs = 10L,
        ).size

        assertEquals(1, splits)
        assertEquals("soft_cap_valley", session.allSegments().single().trigger)
        assertEquals(1, session.lifecycleMetrics().softCapSplits)
    }

    @Test
    fun `hands dropped after short burst drops segment and stays within lifecycle invariants`() {
        val session = RealtimeReplayEvaluationSession(minFrameIntervalMs = 60L)
        var t = 0L
        // Only ~10 resampled frames (<32 minimum)
        for (i in 0 until 5) {
            session.offerFrame(t, frameWith(hasHands = true, handX = 0.45f + i * 0.03f), simulatedLandmarkerMs = 15L)
            t += 66L
        }
        // Hands dropped for 300ms
        for (i in 0 until 5) {
            session.offerFrame(t, frameWith(hasHands = false), simulatedLandmarkerMs = 15L)
            t += 66L
        }
        val tail = session.finish(endTimestampMs = t)
        val metrics = session.lifecycleMetrics()

        assertTrue(tail.isEmpty())
        assertTrue(session.allSegments().isEmpty())
        assertEquals(1, metrics.droppedShortSegments)
        assertTrue(metrics.finalizationCompletedAtMs >= metrics.finalizationStartedAtMs)
        assertEquals(metrics.taskSubmitted, metrics.taskCallbacks + metrics.taskBusyDrops)
    }
}
