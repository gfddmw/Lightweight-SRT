package com.example.srt_app.ml

internal enum class EndpointSignal {
    NONE,
    SPECULATE,
    FINALIZE,
}

/**
 * Detects speculative pre-endpoint and final endpoint events after a sufficiently sampled
 * stable or hands-dropped segment.
 */
internal class GestureEndpointDetector(
    private val motionThreshold: Float = 0.02f,
    private val stableDurationMs: Long = 700L,
    private val minimumBufferedFrames: Int = 32,
    private val speculativeDurationMs: Long = stableDurationMs,
    private val handsDroppedDurationMs: Long = stableDurationMs,
) {
    private var stableSinceMs: Long? = null
    private var speculatedEmitted = false
    private var endpointEmitted = false

    init {
        require(motionThreshold >= 0f)
        require(stableDurationMs >= 0L)
        require(handsDroppedDurationMs in 0L..stableDurationMs)
        require(minimumBufferedFrames > 0)
        require(speculativeDurationMs in 0L..minOf(stableDurationMs, handsDroppedDurationMs))
    }

    val stableStartMs: Long?
        get() = stableSinceMs

    fun update(timestampMs: Long, motion: Float, bufferedFrames: Int): Boolean {
        return evaluate(
            timestampMs = timestampMs,
            motion = motion,
            bufferedFrames = bufferedFrames,
            handsPresent = true,
        ) == EndpointSignal.FINALIZE
    }

    /**
     * Unified endpoint evaluation for both in-frame stillness and hands-dropped exit.
     *
     * When hands remain active (`handsPresent && motion >= motionThreshold`), the stable timer
     * resets immediately. Otherwise both stillness and hand exit accumulate on the same clock,
     * emitting [EndpointSignal.SPECULATE] once at [speculativeDurationMs] and
     * [EndpointSignal.FINALIZE] once at [stableDurationMs].
     */
    fun evaluate(
        timestampMs: Long,
        motion: Float,
        bufferedFrames: Int,
        handsPresent: Boolean,
    ): EndpointSignal {
        if (handsPresent && motion >= motionThreshold) {
            stableSinceMs = null
            speculatedEmitted = false
            endpointEmitted = false
            return EndpointSignal.NONE
        }
        val stableSince = stableSinceMs ?: timestampMs.also { stableSinceMs = it }
        if (endpointEmitted || bufferedFrames < minimumBufferedFrames) {
            return EndpointSignal.NONE
        }
        val elapsed = timestampMs - stableSince
        val finalizeThresholdMs = if (handsPresent) stableDurationMs else handsDroppedDurationMs
        if (elapsed >= finalizeThresholdMs) {
            endpointEmitted = true
            speculatedEmitted = true
            return EndpointSignal.FINALIZE
        }
        if (!speculatedEmitted && speculativeDurationMs < finalizeThresholdMs && elapsed >= speculativeDurationMs) {
            speculatedEmitted = true
            return EndpointSignal.SPECULATE
        }
        return EndpointSignal.NONE
    }

    fun reset() {
        stableSinceMs = null
        speculatedEmitted = false
        endpointEmitted = false
    }
}
