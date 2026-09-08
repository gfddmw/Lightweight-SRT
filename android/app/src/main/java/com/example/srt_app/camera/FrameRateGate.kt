package com.example.srt_app.camera

/** Selects a stable target cadence from monotonic CameraX nanosecond timestamps. */
internal class FrameRateGate private constructor(
    private val activeFramesPerSecond: Double,
    private val idleFramesPerSecond: Double,
    @Suppress("UNUSED_PARAMETER") constructorMarker: Unit,
) {
    private var lastTimestampNs: Long? = null
    private var nextAcceptedTimestampNs: Double? = null
    private var lastActive: Boolean? = null

    constructor(
        targetFramesPerSecond: Double = DEFAULT_ACTIVE_FRAMES_PER_SECOND,
    ) : this(
        activeFramesPerSecond = targetFramesPerSecond,
        idleFramesPerSecond = targetFramesPerSecond,
        constructorMarker = Unit,
    )

    constructor(
        activeFramesPerSecond: Double,
        idleFramesPerSecond: Double,
    ) : this(
        activeFramesPerSecond = activeFramesPerSecond,
        idleFramesPerSecond = idleFramesPerSecond,
        constructorMarker = Unit,
    )

    init {
        require(activeFramesPerSecond.isFinite() && activeFramesPerSecond > 0.0)
        require(idleFramesPerSecond.isFinite() && idleFramesPerSecond > 0.0)
    }

    @Synchronized
    fun shouldProcess(timestampNs: Long, active: Boolean = true): Boolean {
        val previousTimestamp = lastTimestampNs
        if (previousTimestamp != null && timestampNs < previousTimestamp) {
            reset()
        }
        lastTimestampNs = timestampNs

        if (lastActive != null && lastActive != active) {
            nextAcceptedTimestampNs = null
        }
        lastActive = active

        val deadline = nextAcceptedTimestampNs
        if (deadline != null && timestampNs + TIMESTAMP_EPSILON_NS < deadline) {
            return false
        }
        val framesPerSecond = if (active) {
            activeFramesPerSecond
        } else {
            idleFramesPerSecond
        }
        val periodNs = NANOS_PER_SECOND / framesPerSecond
        var next = deadline ?: timestampNs.toDouble()
        do {
            next += periodNs
        } while (next <= timestampNs + TIMESTAMP_EPSILON_NS)
        nextAcceptedTimestampNs = next
        return true
    }

    @Synchronized
    fun reset() {
        lastTimestampNs = null
        nextAcceptedTimestampNs = null
        lastActive = null
    }

    private companion object {
        const val DEFAULT_ACTIVE_FRAMES_PER_SECOND = 15.0
        const val NANOS_PER_SECOND = 1_000_000_000.0
        const val TIMESTAMP_EPSILON_NS = 1.0
    }
}
