package com.example.srt_app.evaluation

import org.junit.Assert.assertEquals
import org.junit.Test

class DecodeStageTimingAccumulatorTest {
    @Test
    fun `accumulates repeated measurements by decode substage`() {
        var now = 100L
        val timings = DecodeStageTimingAccumulator { now }

        timings.measure(DecodeStage.PLANE_COPY) { now += 7L }
        timings.measure(DecodeStage.PLANE_COPY) { now += 5L }
        timings.measure(DecodeStage.YUV_CONVERSION) { now += 11L }

        assertEquals(12L, timings.snapshot().planeCopyNs)
        assertEquals(11L, timings.snapshot().yuvConversionNs)
        assertEquals(0L, timings.snapshot().bitmapAllocationNs)
    }

    @Test
    fun `records elapsed time when measured work throws`() {
        var now = 20L
        val timings = DecodeStageTimingAccumulator { now }

        runCatching {
            timings.measure(DecodeStage.CODEC_WAIT) {
                now += 9L
                error("decoder failed")
            }
        }

        assertEquals(9L, timings.snapshot().codecWaitNs)
    }
}
