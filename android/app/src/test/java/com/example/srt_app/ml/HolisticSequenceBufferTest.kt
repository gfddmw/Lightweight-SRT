package com.example.srt_app.ml

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class HolisticSequenceBufferTest {
    @Test
    fun `final-only recognition retains a sequence ending exactly at a decode milestone`() {
        val buffer = HolisticSequenceBuffer(smoothingFactor = 1.0f)
        repeat(32) { buffer.add(FloatArray(77 * 3) { 1f }) }
        assertEquals(32 * 77 * 3, buffer.finish(includeScheduledSnapshot = true)!!.size)
        assertEquals(0, buffer.size)
        assertNull(buffer.finish(includeScheduledSnapshot = true))
    }

    @Test
    fun `snapshot is flattened as batch channel time node person`() {
        val buffer = HolisticSequenceBuffer(
            pointCount = 2,
            minimumFrames = 2,
            targetFrames = 3,
            maximumFrames = 4,
            inferenceStride = 2,
            smoothingFactor = 1.0f,
        )
        buffer.add(floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f))
        buffer.add(floatArrayOf(7f, 8f, 9f, 10f, 11f, 12f))

        assertArrayEquals(
            floatArrayOf(1f, 4f, 7f, 10f, 2f, 5f, 8f, 11f, 3f, 6f, 9f, 12f),
            buffer.snapshotChannelFirst(),
            0.0001f,
        )
    }

    @Test
    fun `decode schedule emits configured milestones only`() {
        val buffer = testBuffer()

        assertEquals(false, buffer.add(frame(1f)))
        assertEquals(false, buffer.add(frame(2f)))
        assertEquals(true, buffer.add(frame(3f)))
        assertEquals(false, buffer.add(frame(4f)))
        assertEquals(false, buffer.add(frame(5f)))
        assertEquals(true, buffer.add(frame(6f)))
        assertEquals(false, buffer.add(frame(7f)))
        assertEquals(7, buffer.size)
        assertTrue(buffer.snapshotChannelFirst().any { it == 1f })
        assertTrue(buffer.snapshotChannelFirst().any { it == 7f })
    }

    @Test
    fun `final snapshot retains the beginning and end beyond the last milestone`() {
        val buffer = HolisticSequenceBuffer(
            pointCount = 1,
            minimumFrames = 1,
            targetFrames = 2,
            maximumFrames = 3,
            inferenceStride = 1,
            smoothingFactor = 1.0f,
        )
        repeat(5) { index ->
            val value = (index + 1).toFloat()
            buffer.add(floatArrayOf(value, value + 10f, value + 20f))
        }

        val completed = buffer.finish()!!

        assertEquals(3 * 5, completed.size)
        assertEquals(1f, completed[0], 0.0001f)
        assertEquals(5f, completed[4], 0.0001f)
    }

    @Test
    fun `finish skips duplicate inference when sequence did not change`() {
        val buffer = testBuffer()
        buffer.add(frame(1f))
        buffer.add(frame(2f))
        assertEquals(true, buffer.add(frame(3f)))

        assertNull(buffer.finish())
        assertEquals(0, buffer.size)
    }

    @Test
    fun `default mobile schedule emits early incremental prefixes through 160 frames`() {
        val buffer = HolisticSequenceBuffer(smoothingFactor = 1.0f)
        val scheduled = mutableListOf<Int>()

        for (frameIndex in 1..220) {
            if (buffer.add(FloatArray(77 * 3))) scheduled += frameIndex
        }

        assertEquals(
            listOf(32, 48, 64, 80, 96, 112, 128, 144, 160),
            scheduled,
        )
    }

    @Test
    fun `maximum frame milestone is emitted when stride does not land on it`() {
        val buffer = HolisticSequenceBuffer(
            pointCount = 1,
            minimumFrames = 2,
            targetFrames = 3,
            maximumFrames = 8,
            inferenceStride = 2,
            smoothingFactor = 1.0f,
        )
        val scheduled = mutableListOf<Int>()

        for (frameIndex in 1..10) {
            if (buffer.add(FloatArray(3))) scheduled += frameIndex
        }

        assertEquals(listOf(3, 5, 7, 8), scheduled)
    }

    @Test
    fun `finish never returns a sequence below the 32 frame minimum`() {
        val buffer = HolisticSequenceBuffer(smoothingFactor = 1.0f)

        repeat(31) { buffer.add(FloatArray(77 * 3)) }

        assertNull(buffer.finish())
    }

    @Test
    fun `finish returns complete sequence only after minimum frames and clears state`() {
        val buffer = testBuffer()
        buffer.add(frame(1f))
        assertNull(buffer.finish())
        buffer.add(frame(2f))
        buffer.add(frame(3f))

        assertEquals(2 * 3 * 2, buffer.finish()!!.size)
        assertEquals(0, buffer.size)
    }

    @Test
    fun `tail snapshot returns only the most recent bounded window`() {
        val buffer = HolisticSequenceBuffer(
            pointCount = 1,
            minimumFrames = 2,
            targetFrames = 2,
            maximumFrames = 6,
            inferenceStride = 2,
            smoothingFactor = 1.0f,
        )
        for (i in 1..5) {
            buffer.add(floatArrayOf(i.toFloat(), i + 10f, i + 20f))
        }

        val tail = buffer.snapshotTailChannelFirst(maxFrames = 3)
        assertArrayEquals(
            floatArrayOf(3f, 4f, 5f, 13f, 14f, 15f, 23f, 24f, 25f),
            tail,
            0.0001f,
        )
        assertEquals(false, buffer.hasReachedCap(6))
        buffer.add(floatArrayOf(6f, 16f, 26f))
        assertEquals(true, buffer.hasReachedCap(6))
    }

    @Test
    fun `finishWithOverlap retains trailing frames for seamless soft-cap continuation`() {
        val buffer = HolisticSequenceBuffer(
            pointCount = 1,
            minimumFrames = 2,
            targetFrames = 3,
            maximumFrames = 6,
            inferenceStride = 2,
            smoothingFactor = 1.0f,
        )
        for (i in 1..6) {
            buffer.add(floatArrayOf(i.toFloat(), i + 10f, i + 20f))
        }

        val completed = buffer.finishWithOverlap(overlapFrames = 2, includeScheduledSnapshot = true)!!
        assertEquals(3 * 6, completed.size)
        assertEquals(1f, completed[0], 0.0001f)
        assertEquals(6f, completed[5], 0.0001f)

        // Tail frames [5, 6] are preserved as the head of the next utterance
        assertEquals(2, buffer.size)
        assertArrayEquals(
            floatArrayOf(5f, 6f, 15f, 16f, 25f, 26f),
            buffer.snapshotChannelFirst(),
            0.0001f,
        )

        // Adding one more frame hits targetFrames=3 milestone on the continued utterance
        assertEquals(true, buffer.add(floatArrayOf(7f, 17f, 27f)))
        assertEquals(3, buffer.size)
    }

    @Test
    fun `finishWithOverlap with zero overlap behaves identically to finish`() {
        val buffer = testBuffer()
        buffer.add(frame(1f))
        buffer.add(frame(2f))
        val completed = buffer.finishWithOverlap(overlapFrames = 0, includeScheduledSnapshot = true)
        assertEquals(2 * 3 * 2, completed!!.size)
        assertEquals(0, buffer.size)
    }

    private fun testBuffer() = HolisticSequenceBuffer(
        pointCount = 2,
        minimumFrames = 2,
        targetFrames = 3,
        maximumFrames = 6,
        inferenceStride = 4,
        smoothingFactor = 1.0f,
    )

    private fun frame(value: Float) = FloatArray(6) { value }
}
