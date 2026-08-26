package com.example.srt_app.ml.evaluation

import org.junit.Assert.assertEquals
import org.junit.Test

class VideoFrameSamplingPolicyTest {
    @Test
    fun `samples a thirty fps stream at fifteen fps`() {
        val policy = VideoFrameSamplingPolicy(targetFps = 15.0)
        val timestampsUs = listOf(0L, 33_333L, 66_666L, 99_999L, 133_332L, 166_665L)

        val sampled = timestampsUs.filter(policy::shouldSample)

        assertEquals(listOf(0L, 66_666L, 133_332L), sampled)
    }

    @Test
    fun `sampling uses presentation timestamps instead of frame indexes`() {
        val policy = VideoFrameSamplingPolicy(targetFps = 10.0)
        val timestampsUs = listOf(5_000L, 20_000L, 104_000L, 106_000L, 205_000L)

        val sampled = timestampsUs.filter(policy::shouldSample)

        assertEquals(listOf(5_000L, 104_000L, 205_000L), sampled)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `rejects an invalid target frame rate`() {
        VideoFrameSamplingPolicy(targetFps = 0.0)
    }
}
