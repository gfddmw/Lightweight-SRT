package com.example.srt_app.ml.evaluation

import com.example.srt_app.ml.HolisticFrame
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class OfflineAlignedSequenceSessionTest {
    @Test
    fun `fills each holistic part independently like computer extraction`() {
        val session = OfflineAlignedSequenceSession(targetFramesPerSecond = 10.0)
        val first = emptyFrame().apply {
            setPoint(node = 0, x = 1.0f)
            setPoint(node = 51, x = 7.0f)
        }
        val middle = emptyFrame().apply {
            setPoint(node = 9, x = 5.0f)
        }
        val last = emptyFrame().apply {
            setPoint(node = 0, x = 3.0f)
        }

        session.observe(0L, HolisticFrame(first, hasHands = false))
        session.observe(100L, HolisticFrame(middle, hasHands = true))
        session.observe(200L, HolisticFrame(last, hasHands = false))

        val output = session.finish().single()
        assertEquals(3 * 3 * 77, output.size)
        assertEquals(1.0f, output.at(channel = 0, time = 0, node = 0, frames = 3), 0.0001f)
        assertEquals(2.0f, output.at(channel = 0, time = 1, node = 0, frames = 3), 0.0001f)
        assertEquals(3.0f, output.at(channel = 0, time = 2, node = 0, frames = 3), 0.0001f)
        assertEquals(5.0f, output.at(channel = 0, time = 0, node = 9, frames = 3), 0.0001f)
        assertEquals(5.0f, output.at(channel = 0, time = 2, node = 9, frames = 3), 0.0001f)
        assertEquals(7.0f, output.at(channel = 0, time = 2, node = 51, frames = 3), 0.0001f)
        assertEquals(0.0f, output.at(channel = 0, time = 1, node = 30, frames = 3), 0.0001f)
    }

    @Test
    fun `fifteen fps observations are resampled to thirty fps after gap filling`() {
        val session = OfflineAlignedSequenceSession(targetFramesPerSecond = 30.0)
        val first = emptyFrame().apply { setPoint(node = 9, x = 1.0f) }
        val last = emptyFrame().apply { setPoint(node = 9, x = 3.0f) }

        session.observe(0L, HolisticFrame(first, hasHands = true))
        session.observe(67L, HolisticFrame(last, hasHands = true))

        val output = session.finish().single()
        val frames = output.size / (3 * 77)
        assertEquals(3, frames)
        assertEquals(1.0f, output.at(0, 0, 9, frames), 0.0001f)
        assertTrue(output.at(0, 1, 9, frames) in 1.9f..2.1f)
        assertTrue(output.at(0, 2, 9, frames) in 2.9f..3.0f)
    }

    @Test
    fun `finish emits once and empty session emits nothing`() {
        val session = OfflineAlignedSequenceSession(targetFramesPerSecond = 30.0)

        assertTrue(session.finish().isEmpty())
        session.observe(0L, HolisticFrame(emptyFrame(), hasHands = false))
        assertEquals(1, session.finish().size)
        assertTrue(session.finish().isEmpty())
    }

    private fun emptyFrame() = FloatArray(77 * 3)

    private fun FloatArray.setPoint(node: Int, x: Float, y: Float = 0.0f, z: Float = 0.0f) {
        this[node * 3] = x
        this[node * 3 + 1] = y
        this[node * 3 + 2] = z
    }

    private fun FloatArray.at(channel: Int, time: Int, node: Int, frames: Int): Float {
        return this[channel * frames * 77 + time * 77 + node]
    }
}
