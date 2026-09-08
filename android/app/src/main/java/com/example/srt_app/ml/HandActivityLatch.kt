package com.example.srt_app.ml

/** Keeps the high-rate camera path active through short hand-tracking dropouts. */
internal class HandActivityLatch(
    private val activeHoldMs: Long = DEFAULT_ACTIVE_HOLD_MS,
) {
    private var lastObservedAtMs: Long? = null

    init {
        require(activeHoldMs >= 0L)
    }

    @Synchronized
    fun observe(timestampMs: Long, handsObserved: Boolean) {
        if (handsObserved) lastObservedAtMs = timestampMs
    }

    @Synchronized
    fun isActive(timestampMs: Long): Boolean {
        val observedAt = lastObservedAtMs ?: return false
        return timestampMs >= observedAt && timestampMs - observedAt <= activeHoldMs
    }

    @Synchronized
    fun reset() {
        lastObservedAtMs = null
    }

    private companion object {
        const val DEFAULT_ACTIVE_HOLD_MS = 800L
    }
}
