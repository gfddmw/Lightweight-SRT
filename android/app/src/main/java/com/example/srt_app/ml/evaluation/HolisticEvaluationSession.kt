package com.example.srt_app.ml.evaluation

import com.example.srt_app.ml.GestureEndpointDetector
import com.example.srt_app.ml.CausalHolisticFrameRepairer
import com.example.srt_app.ml.HolisticFrame
import com.example.srt_app.ml.HolisticSequenceBuffer
import com.example.srt_app.ml.NormalizedPoint
import com.example.srt_app.ml.TemporalFrameResampler
import kotlin.math.sqrt

/** Replays the production resampling and sequence-boundary policy for offline clips. */
internal class HolisticEvaluationSession(
    private val resampler: TemporalFrameResampler = TemporalFrameResampler(),
    private val sequenceBuffer: HolisticSequenceBuffer = HolisticSequenceBuffer(),
    private val endpointDetector: GestureEndpointDetector = GestureEndpointDetector(),
    private val frameRepairer: CausalHolisticFrameRepairer = CausalHolisticFrameRepairer(),
    private val nanoTime: () -> Long = System::nanoTime,
) {
    private enum class State { IDLE, ACTIVE, LOCKED }

    private var state = State.IDLE
    private var previousWrist: NormalizedPoint? = null
    var droppedShortSegments: Int = 0
        private set
    var resamplingElapsedNs: Long = 0L
        private set
    var endpointDetectionElapsedNs: Long = 0L
        private set

    val bufferedFrames: Int
        get() = sequenceBuffer.size

    fun observe(
        timestampMs: Long,
        frame: HolisticFrame,
        wrist: NormalizedPoint?,
    ): List<FloatArray> {
        val repaired = frameRepairer.repair(timestampMs, frame)
        val effectiveWrist = if (repaired.observedHands) {
            wrist ?: repaired.wrist
        } else {
            repaired.wrist
        }
        if (!repaired.frame.hasHands || effectiveWrist == null) {
            val completed = flushCurrentSegment()
            resetTracking()
            return completed
        }

        val motion = previousWrist?.let { previous ->
            val dx = effectiveWrist.x - previous.x
            val dy = effectiveWrist.y - previous.y
            sqrt(dx * dx + dy * dy)
        } ?: 0.0f
        previousWrist = effectiveWrist

        if (state == State.IDLE) startSegment()
        if (state == State.LOCKED) {
            if (motion < MOTION_THRESHOLD) return emptyList()
            startSegment()
        }

        val resampledFrames = timedResampling {
            resampler.add(timestampMs, repaired.frame.joints)
        }
        for (resampled in resampledFrames) {
            sequenceBuffer.add(resampled)
        }
        val endpointReached = timedEndpointDetection {
            endpointDetector.update(timestampMs, motion, sequenceBuffer.size)
        }
        if (!endpointReached) {
            return emptyList()
        }

        val completed = flushCurrentSegment()
        state = State.LOCKED
        resampler.reset()
        endpointDetector.reset()
        frameRepairer.reset()
        return completed
    }

    fun finish(): List<FloatArray> {
        val completed = flushCurrentSegment()
        resetTracking()
        return completed
    }

    private fun startSegment() {
        state = State.ACTIVE
        resampler.reset()
        sequenceBuffer.clear()
        endpointDetector.reset()
    }

    private fun flushCurrentSegment(): List<FloatArray> {
        val count = sequenceBuffer.size
        if (count == 0) return emptyList()
        if (count < MINIMUM_FRAMES) {
            droppedShortSegments += 1
            sequenceBuffer.clear()
            return emptyList()
        }
        val input = sequenceBuffer.snapshotChannelFirst()
        sequenceBuffer.clear()
        return listOf(input)
    }

    private fun resetTracking() {
        state = State.IDLE
        previousWrist = null
        resampler.reset()
        sequenceBuffer.clear()
        endpointDetector.reset()
        frameRepairer.reset()
    }

    private inline fun <T> timedResampling(block: () -> T): T {
        val startedAt = nanoTime()
        return try {
            block()
        } finally {
            resamplingElapsedNs += nanoTime() - startedAt
        }
    }

    private inline fun <T> timedEndpointDetection(block: () -> T): T {
        val startedAt = nanoTime()
        return try {
            block()
        } finally {
            endpointDetectionElapsedNs += nanoTime() - startedAt
        }
    }

    private companion object {
        const val MOTION_THRESHOLD = 0.02f
        const val MINIMUM_FRAMES = 32
    }
}
