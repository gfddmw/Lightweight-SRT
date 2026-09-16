package com.example.srt_app.camera

/** Capacity-one ownership handoff. Replaced values are returned to the caller for closing. */
internal class LatestFrameSlot<T> {
    private var pending: T? = null

    val depth: Int
        @Synchronized get() = if (pending == null) 0 else 1

    @Synchronized
    fun offer(value: T): T? {
        val replaced = pending
        pending = value
        return replaced
    }

    @Synchronized
    fun take(): T? {
        val value = pending
        pending = null
        return value
    }

    @Synchronized
    fun clear(): T? = take()
}
