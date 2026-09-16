package com.example.srt_app.evaluation

import java.io.Closeable

internal sealed interface LatestFrameEvent<out T> {
    data class Frame<T>(val value: T) : LatestFrameEvent<T>

    data object EndOfStream : LatestFrameEvent<Nothing>
}

/**
 * Thread-safe capacity-one handoff for real-time frames.
 *
 * A producer may replace the single pending frame. End-of-stream is stored separately so the
 * newest retained frame is always delivered before the terminal marker.
 */
internal class LatestFrameSlot<T : Any>(
    private val releaseFrame: (T) -> Unit,
) : Closeable {
    private val lock = Object()
    private var pendingFrame: T? = null
    private var endOfStreamPending = false
    private var endOfStreamDelivered = false
    private var closed = false
    private var replacementCount = 0L
    private var observedMaxDepth = 0

    val queueReplacements: Long
        get() = synchronized(lock) { replacementCount }

    val maxQueueDepth: Int
        get() = synchronized(lock) { observedMaxDepth }

    fun offerFrame(frame: T): Boolean {
        var discarded: T? = null
        val accepted = synchronized(lock) {
            if (closed || endOfStreamPending || endOfStreamDelivered) {
                discarded = frame
                false
            } else {
                discarded = pendingFrame
                if (discarded != null) replacementCount += 1
                pendingFrame = frame
                observedMaxDepth = 1
                lock.notifyAll()
                true
            }
        }
        discarded?.let(releaseFrame)
        return accepted
    }

    fun signalEndOfStream(): Boolean = synchronized(lock) {
        if (closed || endOfStreamPending || endOfStreamDelivered) {
            false
        } else {
            endOfStreamPending = true
            lock.notifyAll()
            true
        }
    }

    fun poll(): LatestFrameEvent<T>? = synchronized(lock) {
        nextEventLocked()
    }

    fun take(): LatestFrameEvent<T>? = synchronized(lock) {
        while (!closed && pendingFrame == null && !endOfStreamPending) {
            lock.wait()
        }
        nextEventLocked()
    }

    override fun close() {
        val discarded = synchronized(lock) {
            if (closed) return
            closed = true
            endOfStreamPending = false
            val frame = pendingFrame
            pendingFrame = null
            lock.notifyAll()
            frame
        }
        discarded?.let(releaseFrame)
    }

    private fun nextEventLocked(): LatestFrameEvent<T>? {
        pendingFrame?.let { frame ->
            pendingFrame = null
            return LatestFrameEvent.Frame(frame)
        }
        if (endOfStreamPending) {
            endOfStreamPending = false
            endOfStreamDelivered = true
            return LatestFrameEvent.EndOfStream
        }
        return null
    }
}
