package com.example.srt_app.ml.evaluation

import kotlin.math.roundToLong

/** Selects decoded frames by presentation timestamp while enforcing a target maximum rate. */
internal class VideoFrameSamplingPolicy(targetFps: Double) {
    private val minimumIntervalUs: Long
    private var lastSampledTimestampUs: Long? = null

    init {
        require(targetFps.isFinite() && targetFps > 0.0) {
            "target FPS must be a positive finite value"
        }
        minimumIntervalUs = (MICROSECONDS_PER_SECOND / targetFps).roundToLong()
    }

    fun shouldSample(presentationTimeUs: Long): Boolean {
        require(presentationTimeUs >= 0L) { "presentation timestamp must be non-negative" }
        val previous = lastSampledTimestampUs
        if (previous == null || presentationTimeUs - previous >= minimumIntervalUs - PTS_TOLERANCE_US) {
            lastSampledTimestampUs = presentationTimeUs
            return true
        }
        return false
    }

    private companion object {
        const val MICROSECONDS_PER_SECOND = 1_000_000.0
        const val PTS_TOLERANCE_US = 1_000L
    }
}
