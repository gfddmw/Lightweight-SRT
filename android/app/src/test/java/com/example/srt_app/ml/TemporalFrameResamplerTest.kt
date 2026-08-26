package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertTrue
import org.junit.Test

class TemporalFrameResamplerTest {
    @Test
    fun `fifteen fps input is interpolated onto a thirty fps timeline`() {
        val resampler = TemporalFrameResampler(targetFramesPerSecond = 30.0)

        val first = resampler.add(0L, floatArrayOf(0f))
        val second = resampler.add(67L, floatArrayOf(1f))

        assertEquals(1, first.size)
        assertEquals(2, second.size)
        assertEquals(0.0f, first.single()[0], 0.0001f)
        assertEquals(0.4975f, second[0][0], 0.002f)
        assertEquals(0.9950f, second[1][0], 0.002f)
    }

    @Test
    fun `out of order timestamps are ignored without changing state`() {
        val resampler = TemporalFrameResampler(targetFramesPerSecond = 30.0)
        resampler.add(100L, floatArrayOf(1f))

        assertTrue(resampler.add(99L, floatArrayOf(2f)).isEmpty())

        val resumed = resampler.add(134L, floatArrayOf(3f))
        assertEquals(1, resumed.size)
        assertTrue(resumed.single()[0] in 2.9f..3.0f)
    }

    @Test
    fun `large timestamp gap restarts instead of fabricating many frames`() {
        val resampler = TemporalFrameResampler(
            targetFramesPerSecond = 30.0,
            maxInterpolationGapMs = 250L,
        )
        resampler.add(0L, floatArrayOf(0f))

        val afterGap = resampler.add(300L, floatArrayOf(3f))

        assertEquals(1, afterGap.size)
        assertEquals(3f, afterGap.single()[0], 0.0001f)
    }

    @Test
    fun `default gap tolerance bridges one normal model inference pause`() {
        val resampler = TemporalFrameResampler(targetFramesPerSecond = 30.0)
        resampler.add(0L, floatArrayOf(0f))

        val afterInference = resampler.add(300L, floatArrayOf(3f))

        assertEquals(9, afterInference.size)
        assertEquals(3f, afterInference.last()[0], 0.0001f)
    }

    @Test
    fun `reset prevents interpolation across signing sessions`() {
        val resampler = TemporalFrameResampler(targetFramesPerSecond = 30.0)
        val frame = floatArrayOf(1f)
        val first = resampler.add(0L, frame)
        frame[0] = 9f

        resampler.reset()
        val nextSession = resampler.add(100L, floatArrayOf(2f))

        assertNotSame(frame, first.single())
        assertEquals(1f, first.single()[0], 0.0001f)
        assertEquals(1, nextSession.size)
        assertEquals(2f, nextSession.single()[0], 0.0001f)
    }
}
