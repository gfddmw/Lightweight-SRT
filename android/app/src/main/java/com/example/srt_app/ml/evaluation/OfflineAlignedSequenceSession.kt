package com.example.srt_app.ml.evaluation

import com.example.srt_app.ml.CSL_DAILY_POINT_COUNT
import com.example.srt_app.ml.HolisticFrame
import com.example.srt_app.ml.TemporalFrameResampler

/** Builds one whole-clip tensor using the desktop extractor's missing-part policy. */
internal class OfflineAlignedSequenceSession(
    targetFramesPerSecond: Double = TARGET_FRAMES_PER_SECOND,
    private val nanoTime: () -> Long = System::nanoTime,
) {
    private data class TimedFrame(val timestampMs: Long, val values: FloatArray)

    private val frames = mutableListOf<TimedFrame>()
    private val resampler = TemporalFrameResampler(targetFramesPerSecond)

    var resamplingElapsedNs: Long = 0L
        private set

    fun observe(timestampMs: Long, frame: HolisticFrame) {
        require(frame.joints.size == CSL_DAILY_POINT_COUNT * CHANNEL_COUNT)
        require(frames.lastOrNull()?.timestampMs?.let { timestampMs > it } != false) {
            "whole-clip timestamps must be strictly increasing"
        }
        frames += TimedFrame(timestampMs, frame.joints.copyOf())
    }

    fun finish(): List<FloatArray> {
        if (frames.isEmpty()) return emptyList()
        val startedAt = nanoTime()
        return try {
            val repaired = repairMissingParts(frames.map { it.values })
            val resampled = mutableListOf<FloatArray>()
            resampler.reset()
            frames.forEachIndexed { index, timed ->
                resampled += resampler.add(timed.timestampMs, repaired[index])
            }
            listOf(channelFirst(resampled))
        } finally {
            resamplingElapsedNs += nanoTime() - startedAt
            frames.clear()
            resampler.reset()
        }
    }

    private fun repairMissingParts(source: List<FloatArray>): List<FloatArray> {
        val output = source.map { it.copyOf() }
        for (part in PART_RANGES) {
            val validFrames = output.indices.filter { frameIndex ->
                part.any { node ->
                    val offset = node * CHANNEL_COUNT
                    output[frameIndex][offset] != 0.0f ||
                        output[frameIndex][offset + 1] != 0.0f ||
                        output[frameIndex][offset + 2] != 0.0f
                }
            }
            if (validFrames.isEmpty()) continue

            val first = validFrames.first()
            for (frameIndex in 0 until first) {
                copyPart(output[first], output[frameIndex], part)
            }
            val last = validFrames.last()
            for (frameIndex in last + 1 until output.size) {
                copyPart(output[last], output[frameIndex], part)
            }
            for (validIndex in 0 until validFrames.lastIndex) {
                val start = validFrames[validIndex]
                val end = validFrames[validIndex + 1]
                if (end - start <= 1) continue
                for (frameIndex in start + 1 until end) {
                    val ratio = (frameIndex - start).toFloat() / (end - start).toFloat()
                    for (node in part) {
                        val offset = node * CHANNEL_COUNT
                        for (channel in 0 until CHANNEL_COUNT) {
                            val from = output[start][offset + channel]
                            val to = output[end][offset + channel]
                            output[frameIndex][offset + channel] = from + (to - from) * ratio
                        }
                    }
                }
            }
        }
        return output
    }

    private fun copyPart(source: FloatArray, destination: FloatArray, part: IntRange) {
        for (node in part) {
            val offset = node * CHANNEL_COUNT
            for (channel in 0 until CHANNEL_COUNT) {
                destination[offset + channel] = source[offset + channel]
            }
        }
    }

    private fun channelFirst(resampled: List<FloatArray>): FloatArray {
        val output = FloatArray(CHANNEL_COUNT * resampled.size * CSL_DAILY_POINT_COUNT)
        for (channel in 0 until CHANNEL_COUNT) {
            for (time in resampled.indices) {
                for (node in 0 until CSL_DAILY_POINT_COUNT) {
                    output[
                        channel * resampled.size * CSL_DAILY_POINT_COUNT +
                            time * CSL_DAILY_POINT_COUNT + node
                    ] = resampled[time][node * CHANNEL_COUNT + channel]
                }
            }
        }
        return output
    }

    private companion object {
        const val CHANNEL_COUNT = 3
        const val TARGET_FRAMES_PER_SECOND = 30.0
        val PART_RANGES = arrayOf(
            0 until 9,
            9 until 30,
            30 until 51,
            51 until 77,
        )
    }
}
