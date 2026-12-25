package com.example.srt_app.ml

import java.util.ArrayDeque

internal class HolisticSequenceBuffer(
    private val pointCount: Int = CSL_DAILY_POINT_COUNT,
    private val minimumFrames: Int = 32,
    private val targetFrames: Int = 32,
    private val maximumFrames: Int = 160,
    private val inferenceStride: Int = 16,
    private val smoothingFactor: Float = 1.0f,
) {
    private val frames = ArrayDeque<FloatArray>()
    private var previousFrame: FloatArray? = null
    private var receivedFrames = 0
    private var lastScheduledFrame = -1

    init {
        require(pointCount > 0)
        require(minimumFrames > 0)
        require(targetFrames >= minimumFrames)
        require(maximumFrames >= targetFrames)
        require(inferenceStride > 0)
        require(smoothingFactor in 0.0f..1.0f)
    }

    val size: Int
        @Synchronized get() = frames.size

    @Synchronized
    fun add(frame: FloatArray): Boolean {
        require(frame.size == pointCount * 3) {
            "Expected ${pointCount * 3} holistic values, got ${frame.size}"
        }
        val previous = previousFrame
        val smoothed = if (previous == null || smoothingFactor == 1.0f) {
            frame.copyOf()
        } else {
            FloatArray(frame.size) { index ->
                frame[index] * smoothingFactor +
                    previous[index] * (1.0f - smoothingFactor)
            }
        }
        previousFrame = smoothed
        frames.addLast(smoothed)
        receivedFrames += 1
        val incrementalMilestone = receivedFrames in targetFrames..maximumFrames &&
            (receivedFrames - targetFrames) % inferenceStride == 0
        val shouldDecode = frames.size >= minimumFrames &&
            (incrementalMilestone || receivedFrames == maximumFrames)
        if (shouldDecode) lastScheduledFrame = receivedFrames
        return shouldDecode
    }

    @Synchronized
    fun snapshotChannelFirst(): FloatArray = snapshotTailChannelFirst(frames.size)

    /** Channel-first tensor of the most recent [maxFrames] frames for bounded-cost live preview. */
    @Synchronized
    fun snapshotTailChannelFirst(maxFrames: Int): FloatArray {
        require(maxFrames >= 0) { "maxFrames must be non-negative" }
        val all = frames.toList()
        val takeCount = minOf(all.size, maxFrames)
        val start = all.size - takeCount
        val output = FloatArray(3 * takeCount * pointCount)
        for (channel in 0 until 3) {
            for (time in 0 until takeCount) {
                val frame = all[start + time]
                val base = channel * takeCount * pointCount + time * pointCount
                for (node in 0 until pointCount) {
                    output[base + node] = frame[node * 3 + channel]
                }
            }
        }
        return output
    }

    @Synchronized
    fun hasReachedCap(capFrames: Int = maximumFrames): Boolean = frames.size >= capFrames

    @Synchronized
    fun finish(includeScheduledSnapshot: Boolean = false): FloatArray? {
        val output = if (
            frames.size >= minimumFrames && (includeScheduledSnapshot || receivedFrames != lastScheduledFrame)
        ) {
            snapshotChannelFirst()
        } else {
            null
        }
        clear()
        return output
    }

    /**
     * Finalizes the current utterance snapshot while keeping the trailing [overlapFrames]
     * as the head of the next utterance so soft-cap splits do not slice a sign mid-motion.
     */
    @Synchronized
    fun finishWithOverlap(
        overlapFrames: Int,
        includeScheduledSnapshot: Boolean = false,
    ): FloatArray? {
        require(overlapFrames >= 0) { "overlapFrames must be non-negative" }
        val output = if (
            frames.size >= minimumFrames && (includeScheduledSnapshot || receivedFrames != lastScheduledFrame)
        ) {
            snapshotChannelFirst()
        } else {
            null
        }
        val keepCount = minOf(overlapFrames, frames.size)
        if (keepCount == 0) {
            clear()
            return output
        }
        val retained = ArrayList<FloatArray>(keepCount)
        val skip = frames.size - keepCount
        var index = 0
        for (frame in frames) {
            if (index >= skip) {
                retained.add(frame.copyOf())
            }
            index += 1
        }
        frames.clear()
        for (frame in retained) {
            frames.addLast(frame)
        }
        previousFrame = retained.lastOrNull()
        receivedFrames = retained.size
        lastScheduledFrame = -1
        return output
    }

    @Synchronized
    fun clear() {
        frames.clear()
        previousFrame = null
        receivedFrames = 0
        lastScheduledFrame = -1
    }
}
