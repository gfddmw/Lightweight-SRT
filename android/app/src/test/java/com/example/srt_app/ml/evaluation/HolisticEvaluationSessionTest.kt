package com.example.srt_app.ml.evaluation

import com.example.srt_app.ml.HolisticFrame
import com.example.srt_app.ml.NormalizedPoint
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class HolisticEvaluationSessionTest {
    @Test
    fun `records resampling and endpoint detection time separately`() {
        val clockValues = ArrayDeque(listOf(100L, 130L, 200L, 250L))
        val session = HolisticEvaluationSession(nanoTime = { clockValues.removeFirst() })

        session.observe(
            timestampMs = 0L,
            frame = frame(value = 1.0f, hasHands = true),
            wrist = NormalizedPoint(0.5f, 0.5f, 0.0f),
        )

        assertEquals(30L, session.resamplingElapsedNs)
        assertEquals(50L, session.endpointDetectionElapsedNs)
    }

    @Test
    fun `stable endpoint emits a complete channel first tensor`() {
        val session = HolisticEvaluationSession()
        val emitted = mutableListOf<FloatArray>()

        repeat(40) { index ->
            emitted += session.observe(
                timestampMs = index * 34L,
                frame = frame(value = index.toFloat(), hasHands = true),
                wrist = NormalizedPoint(0.5f, 0.5f, 0.0f),
            )
        }

        assertEquals(1, emitted.size)
        assertTrue(emitted.single().size >= 3 * 32 * 77)
        assertEquals(0, session.bufferedFrames)
    }

    @Test
    fun `hand disappearance flushes a moving sequence`() {
        val session = HolisticEvaluationSession()
        repeat(32) { index ->
            session.observe(
                timestampMs = index * 34L,
                frame = frame(value = index.toFloat(), hasHands = true),
                wrist = NormalizedPoint(index * 0.03f, 0.0f, 0.0f),
            )
        }

        val emitted = session.observe(
            timestampMs = 32 * 34L,
            frame = frame(value = 0.0f, hasHands = false),
            wrist = null,
        )

        assertEquals(1, emitted.size)
        assertEquals(0, session.bufferedFrames)
    }

    @Test
    fun `end of file forces a final flush`() {
        val session = HolisticEvaluationSession()
        repeat(32) { index ->
            session.observe(
                timestampMs = index * 34L,
                frame = frame(value = index.toFloat(), hasHands = true),
                wrist = NormalizedPoint(index * 0.03f, 0.0f, 0.0f),
            )
        }

        assertEquals(1, session.finish().size)
        assertTrue(session.finish().isEmpty())
    }

    @Test
    fun `short clips are reported but not sent to the model`() {
        val session = HolisticEvaluationSession()
        repeat(10) { index ->
            session.observe(
                timestampMs = index * 34L,
                frame = frame(value = 1.0f, hasHands = true),
                wrist = NormalizedPoint(0.5f, 0.5f, 0.0f),
            )
        }

        assertTrue(session.finish().isEmpty())
        assertEquals(1, session.droppedShortSegments)
    }

    private fun frame(value: Float, hasHands: Boolean): HolisticFrame {
        return HolisticFrame(FloatArray(77 * 3) { value }, hasHands)
    }
}
