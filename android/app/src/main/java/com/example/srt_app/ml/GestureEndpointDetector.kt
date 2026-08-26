package com.example.srt_app.ml

/** Detects one end event after a sufficiently long, sufficiently sampled stable segment. */
internal class GestureEndpointDetector(
    private val motionThreshold: Float = 0.02f,
    private val stableDurationMs: Long = 700L,
    private val minimumBufferedFrames: Int = 32,
) {
    private var stableSinceMs: Long? = null
    private var endpointEmitted = false

    init {
        require(motionThreshold >= 0f)
        require(stableDurationMs >= 0L)
        require(minimumBufferedFrames > 0)
    }

    fun update(timestampMs: Long, motion: Float, bufferedFrames: Int): Boolean {
        if (motion >= motionThreshold) {
            stableSinceMs = null
            endpointEmitted = false
            return false
        }
        val stableSince = stableSinceMs ?: timestampMs.also { stableSinceMs = it }
        if (
            endpointEmitted ||
            bufferedFrames < minimumBufferedFrames ||
            timestampMs - stableSince < stableDurationMs
        ) {
            return false
        }
        endpointEmitted = true
        return true
    }

    fun reset() {
        stableSinceMs = null
        endpointEmitted = false
    }
}
