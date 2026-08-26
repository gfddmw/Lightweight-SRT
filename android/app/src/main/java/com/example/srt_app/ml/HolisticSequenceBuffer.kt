package com.example.srt_app.ml

import java.util.ArrayDeque

internal class HolisticSequenceBuffer(
    private val pointCount: Int = CSL_DAILY_POINT_COUNT,
    private val minimumFrames: Int = 32,
    private val targetFrames: Int = 64,
    private val maximumFrames: Int = 160,
    private val inferenceStride: Int = 64,
    private val smoothingFactor: Float = 0.4f,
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
        val secondMilestone = minOf(targetFrames + inferenceStride, maximumFrames)
        val shouldDecode = frames.size >= minimumFrames && (
            receivedFrames == targetFrames ||
                receivedFrames == secondMilestone ||
                receivedFrames == maximumFrames
            )
        if (shouldDecode) lastScheduledFrame = receivedFrames
        return shouldDecode
    }

    @Synchronized
    fun snapshotChannelFirst(): FloatArray {
        val snapshot = frames.toList()
        val output = FloatArray(3 * snapshot.size * pointCount)
        for (channel in 0 until 3) {
            for (time in snapshot.indices) {
                for (node in 0 until pointCount) {
                    output[
                        channel * snapshot.size * pointCount + time * pointCount + node
                    ] = snapshot[time][node * 3 + channel]
                }
            }
        }
        return output
    }

    @Synchronized
    fun finish(): FloatArray? {
        val output = if (
            frames.size >= minimumFrames && receivedFrames != lastScheduledFrame
        ) {
            snapshotChannelFirst()
        } else {
            null
        }
        clear()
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
