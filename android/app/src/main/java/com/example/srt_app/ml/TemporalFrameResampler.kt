package com.example.srt_app.ml

internal class TemporalFrameResampler(
    targetFramesPerSecond: Double = CSL_DAILY_TARGET_FPS,
    private val maxInterpolationGapMs: Long = 500L,
) {
    private val framePeriodMs = 1_000.0 / targetFramesPerSecond
    private var previousTimestampMs: Long? = null
    private var previousFrame: FloatArray? = null
    private var nextOutputTimestampMs = 0.0

    init {
        require(targetFramesPerSecond > 0.0)
        require(maxInterpolationGapMs > 0L)
    }

    @Synchronized
    fun add(timestampMs: Long, frame: FloatArray): List<FloatArray> {
        val previousTimestamp = previousTimestampMs
        val previousValues = previousFrame
        if (previousTimestamp == null || previousValues == null) {
            return restartAt(timestampMs, frame)
        }
        if (timestampMs <= previousTimestamp) return emptyList()
        require(frame.size == previousValues.size) {
            "Frame size changed from ${previousValues.size} to ${frame.size}"
        }

        val gapMs = timestampMs - previousTimestamp
        if (gapMs > maxInterpolationGapMs) {
            return restartAt(timestampMs, frame)
        }

        val currentValues = frame.copyOf()
        val output = mutableListOf<FloatArray>()
        while (nextOutputTimestampMs <= timestampMs + TIMESTAMP_EPSILON_MS) {
            val ratio = (
                (nextOutputTimestampMs - previousTimestamp) / gapMs.toDouble()
            ).coerceIn(0.0, 1.0).toFloat()
            output += FloatArray(currentValues.size) { index ->
                previousValues[index] +
                    (currentValues[index] - previousValues[index]) * ratio
            }
            nextOutputTimestampMs += framePeriodMs
        }
        previousTimestampMs = timestampMs
        previousFrame = currentValues
        return output
    }

    @Synchronized
    fun reset() {
        previousTimestampMs = null
        previousFrame = null
        nextOutputTimestampMs = 0.0
    }

    private fun restartAt(timestampMs: Long, frame: FloatArray): List<FloatArray> {
        val ownedFrame = frame.copyOf()
        previousTimestampMs = timestampMs
        previousFrame = ownedFrame
        nextOutputTimestampMs = timestampMs + framePeriodMs
        return listOf(ownedFrame.copyOf())
    }

    private companion object {
        const val CSL_DAILY_TARGET_FPS = 30.0
        const val TIMESTAMP_EPSILON_MS = 0.0001
    }
}
