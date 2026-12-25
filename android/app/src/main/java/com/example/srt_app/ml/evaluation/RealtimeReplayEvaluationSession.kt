package com.example.srt_app.ml.evaluation

import com.example.srt_app.ml.CSL_DAILY_POINT_COUNT
import com.example.srt_app.ml.CausalHolisticFrameRepairer
import com.example.srt_app.ml.EndpointSignal
import com.example.srt_app.ml.GestureEndpointDetector
import com.example.srt_app.ml.HolisticFrame
import com.example.srt_app.ml.HolisticSequenceBuffer
import com.example.srt_app.ml.LiveFramingAdvisor
import com.example.srt_app.ml.LiveFramingHint
import com.example.srt_app.ml.LiveSkeletonCanonicalizer
import com.example.srt_app.ml.TemporalFrameResampler
import kotlin.math.sqrt

/**
 * Depth-one replaceable frame queue & wall-clock pacing metrics matching
 * `scripts/evaluation/android_run_contract.py` (`realtime_replay` lifecycle schema).
 */
internal data class RealtimeReplayLifecycleMetrics(
    val cameraOrDecoderFrames: Int,
    val gateAccepted: Int,
    val taskSubmitted: Int,
    val taskCallbacks: Int,
    val taskBusyDrops: Int,
    val queueReplacements: Int,
    val maxQueueDepth: Int,
    val retainedFrameAgeMs: Double,
    val finalizationStartedAtMs: Long,
    val finalizationCompletedAtMs: Long,
    val speculativeTriggers: Int,
    val softCapSplits: Int,
    val droppedShortSegments: Int,
    val framingWarningFrames: Int,
)

internal data class RealtimeReplaySegment(
    val canonicalInput: FloatArray,
    val frameCount: Int,
    val trigger: String,
    val endpointTimestampMs: Long,
    val speculativeMatched: Boolean,
)

/**
 * Production-aligned wall-clock replay evaluation session.
 *
 * Mirrors `MainActivity`'s real-camera pipeline:
 * 1. Depth-one replaceable pending-frame pacing (no unbounded queue buildup).
 * 2. Upright isotropic projection (`LiveSkeletonCanonicalizer.toUprightIsotropic`).
 * 3. 12-point bimanual wrist+fingertip speed (units/sec) & unified endpoint detector
 *    (`80 ms` speculative, `180 ms` hands-dropped, `280 ms` hold-still).
 * 4. Valley-aware soft-cap splitting (`164..180` frames) with `10`-frame tail overlap.
 * 5. Canonical shoulder framing (`LiveSkeletonCanonicalizer.canonicalizeSequenceChannelFirst`)
 *    plus live framing quality diagnostics (`LiveFramingAdvisor`).
 */
internal class RealtimeReplayEvaluationSession(
    private val minFrameIntervalMs: Long = DEFAULT_MIN_FRAME_INTERVAL_MS,
    private val handSpeedThreshold: Float = DEFAULT_HAND_SPEED_THRESHOLD,
    private val speculativeMs: Long = DEFAULT_SPECULATIVE_MS,
    private val handsDroppedMs: Long = DEFAULT_HANDS_DROPPED_MS,
    private val holdStillMs: Long = DEFAULT_HOLD_STILL_MS,
    private val softCapWindowStartFrames: Int = DEFAULT_SOFT_CAP_WINDOW_START,
    private val softCapHardFrames: Int = DEFAULT_SOFT_CAP_HARD,
    private val softCapOverlapFrames: Int = DEFAULT_SOFT_CAP_OVERLAP,
    private val softCapValleySpeed: Float = DEFAULT_SOFT_CAP_VALLEY_SPEED,
) {
    private enum class State { IDLE, DETECTING, STABLE, LOCKED }

    private data class QueuedFrame(
        val timestampMs: Long,
        val frame: HolisticFrame,
        val inputWidth: Int,
        val inputHeight: Int,
        val rotationDegrees: Int,
    )

    private val resampler = TemporalFrameResampler()
    private val sequenceBuffer = HolisticSequenceBuffer(
        maximumFrames = softCapHardFrames,
        smoothingFactor = 1.0f,
    )
    private val endpointDetector = GestureEndpointDetector(
        motionThreshold = handSpeedThreshold,
        stableDurationMs = holdStillMs,
        minimumBufferedFrames = MINIMUM_FRAMES,
        speculativeDurationMs = speculativeMs,
        handsDroppedDurationMs = handsDroppedMs,
    )
    private val frameRepairer = CausalHolisticFrameRepairer()
    private val framingAdvisor = LiveFramingAdvisor()

    private var state = State.IDLE
    private var lastHandJoints: FloatArray? = null
    private var lastHandTimestampMs: Long? = null
    private var handSpeedPerSec = 0f
    private var speculativeFrozen = false

    // Wall-clock depth-1 queue pacing state
    private var lastAcceptedTimestampMs: Long? = null
    private var workerBusyUntilMs: Long = Long.MIN_VALUE
    private var pendingSlot: QueuedFrame? = null

    private var cameraOrDecoderFrames = 0
    private var gateAccepted = 0
    private var taskSubmitted = 0
    private var taskCallbacks = 0
    private var taskBusyDrops = 0
    private var queueReplacements = 0
    private var maxQueueDepth = 0
    private var maxRetainedAgeMs = 0.0
    private var finalizationStartedAtMs = 0L
    private var finalizationCompletedAtMs = 0L
    private var speculativeTriggers = 0
    private var softCapSplits = 0
    private var droppedShortSegments = 0
    private var framingWarningFrames = 0

    private val emittedSegments = mutableListOf<RealtimeReplaySegment>()

    /**
     * Feeds one decoded frame arriving at wall-clock [timestampMs] whose landmarker execution
     * takes [simulatedLandmarkerMs]. Enforces frame-rate gating and depth-1 replacement.
     */
    fun offerFrame(
        timestampMs: Long,
        frame: HolisticFrame,
        simulatedLandmarkerMs: Long = 0L,
        inputWidth: Int = 1280,
        inputHeight: Int = 1280,
        rotationDegrees: Int = 0,
    ): List<RealtimeReplaySegment> {
        cameraOrDecoderFrames += 1
        val prevAccepted = lastAcceptedTimestampMs
        if (prevAccepted != null && timestampMs - prevAccepted < minFrameIntervalMs) {
            return emptyList()
        }
        lastAcceptedTimestampMs = timestampMs
        gateAccepted += 1

        val produced = mutableListOf<RealtimeReplaySegment>()
        // Drain pending frame if worker finished before this frame arrived.
        drainPendingIfReady(timestampMs, simulatedLandmarkerMs, produced)

        val incoming = QueuedFrame(
            timestampMs = timestampMs,
            frame = frame,
            inputWidth = inputWidth,
            inputHeight = inputHeight,
            rotationDegrees = rotationDegrees,
        )
        if (timestampMs < workerBusyUntilMs) {
            if (pendingSlot != null) {
                queueReplacements += 1
            }
            pendingSlot = incoming
            maxQueueDepth = maxOf(maxQueueDepth, 1)
            return produced
        }

        executeFrame(incoming, submittedAtMs = timestampMs, simulatedLandmarkerMs = simulatedLandmarkerMs, out = produced)
        return produced
    }

    /**
     * Flushes any retained depth-1 frame and trailing utterance at end of clip.
     */
    fun finish(endTimestampMs: Long, simulatedLandmarkerMs: Long = 0L): List<RealtimeReplaySegment> {
        val produced = mutableListOf<RealtimeReplaySegment>()
        val pending = pendingSlot
        if (pending != null) {
            pendingSlot = null
            val submitAt = maxOf(endTimestampMs, workerBusyUntilMs)
            executeFrame(pending, submittedAtMs = submitAt, simulatedLandmarkerMs = simulatedLandmarkerMs, out = produced)
        }
        finalizationStartedAtMs = maxOf(endTimestampMs, workerBusyUntilMs.coerceAtLeast(0L))
        if (sequenceBuffer.size >= MINIMUM_FRAMES) {
            emitCurrentSegment(
                trigger = "clip_end",
                timestampMs = finalizationStartedAtMs,
                overlapFrames = 0,
                out = produced,
            )
        } else if (sequenceBuffer.size > 0) {
            droppedShortSegments += 1
            sequenceBuffer.clear()
        }
        finalizationCompletedAtMs = finalizationStartedAtMs
        resetTrackingState()
        return produced
    }

    fun allSegments(): List<RealtimeReplaySegment> = emittedSegments.toList()

    fun lifecycleMetrics(): RealtimeReplayLifecycleMetrics = RealtimeReplayLifecycleMetrics(
        cameraOrDecoderFrames = cameraOrDecoderFrames,
        gateAccepted = gateAccepted,
        taskSubmitted = taskSubmitted,
        taskCallbacks = taskCallbacks,
        taskBusyDrops = taskBusyDrops,
        queueReplacements = queueReplacements,
        maxQueueDepth = maxQueueDepth,
        retainedFrameAgeMs = maxRetainedAgeMs,
        finalizationStartedAtMs = finalizationStartedAtMs,
        finalizationCompletedAtMs = finalizationCompletedAtMs,
        speculativeTriggers = speculativeTriggers,
        softCapSplits = softCapSplits,
        droppedShortSegments = droppedShortSegments,
        framingWarningFrames = framingWarningFrames,
    )

    private fun drainPendingIfReady(
        nowMs: Long,
        simulatedLandmarkerMs: Long,
        out: MutableList<RealtimeReplaySegment>,
    ) {
        val pending = pendingSlot ?: return
        if (nowMs >= workerBusyUntilMs) {
            pendingSlot = null
            executeFrame(pending, submittedAtMs = workerBusyUntilMs, simulatedLandmarkerMs = simulatedLandmarkerMs, out = out)
        }
    }

    private fun executeFrame(
        queued: QueuedFrame,
        submittedAtMs: Long,
        simulatedLandmarkerMs: Long,
        out: MutableList<RealtimeReplaySegment>,
    ) {
        taskSubmitted += 1
        val ageMs = (submittedAtMs - queued.timestampMs).coerceAtLeast(0L).toDouble()
        if (ageMs > maxRetainedAgeMs) maxRetainedAgeMs = ageMs
        workerBusyUntilMs = submittedAtMs + simulatedLandmarkerMs.coerceAtLeast(0L)
        taskCallbacks += 1

        val repaired = frameRepairer.repair(queued.timestampMs, queued.frame)
        val hasHands = repaired.frame.hasHands
        val uprightJoints = LiveSkeletonCanonicalizer.toUprightIsotropic(
            rawJoints = repaired.frame.joints,
            inputWidth = queued.inputWidth,
            inputHeight = queued.inputHeight,
            rotationDegrees = queued.rotationDegrees,
        )
        val normRot = ((queued.rotationDegrees % 360) + 360) % 360
        val uprightW = if (normRot == 90 || normRot == 270) queued.inputHeight else queued.inputWidth
        val uprightH = if (normRot == 90 || normRot == 270) queued.inputWidth else queued.inputHeight
        val aspect = if (uprightW > 0 && uprightH > 0) uprightW.toFloat() / uprightH.toFloat() else 1.0f
        if (framingAdvisor.update(uprightJoints, hasHands, aspect) != LiveFramingHint.GOOD) {
            framingWarningFrames += 1
        }

        if (hasHands) {
            handSpeedPerSec = computeHandSpeedPerSecond(
                currentJoints = uprightJoints,
                previousJoints = lastHandJoints,
                dtMs = lastHandTimestampMs?.let { queued.timestampMs - it } ?: 0L,
            )
            lastHandJoints = uprightJoints.copyOf()
            lastHandTimestampMs = queued.timestampMs

            if (state == State.IDLE) {
                state = State.DETECTING
                speculativeFrozen = false
                resampler.reset()
                sequenceBuffer.clear()
                endpointDetector.reset()
            } else if (state == State.LOCKED) {
                if (handSpeedPerSec < handSpeedThreshold) return
                state = State.DETECTING
                speculativeFrozen = false
                resampler.reset()
                sequenceBuffer.clear()
                endpointDetector.reset()
            }

            if (handSpeedPerSec < handSpeedThreshold) {
                if (state == State.DETECTING) state = State.STABLE
            } else if (state == State.STABLE) {
                state = State.DETECTING
                speculativeFrozen = false
            }

            if (!speculativeFrozen) {
                resampler.add(queued.timestampMs, uprightJoints).forEach { resampled ->
                    sequenceBuffer.add(resampled)
                }
                val reachedHardCap = sequenceBuffer.hasReachedCap(softCapHardFrames)
                val reachedValleySplit = sequenceBuffer.size >= softCapWindowStartFrames &&
                    handSpeedPerSec < softCapValleySpeed
                if (reachedHardCap || reachedValleySplit) {
                    softCapSplits += 1
                    speculativeFrozen = false
                    emitCurrentSegment(
                        trigger = if (reachedValleySplit) "soft_cap_valley" else "soft_cap_hard",
                        timestampMs = queued.timestampMs,
                        overlapFrames = softCapOverlapFrames,
                        out = out,
                    )
                    endpointDetector.reset()
                    return
                }
            }
        } else if (state == State.IDLE || state == State.LOCKED) {
            if (state == State.LOCKED) {
                state = State.IDLE
                lastHandJoints = null
                lastHandTimestampMs = null
                handSpeedPerSec = 0f
            }
            return
        } else {
            handSpeedPerSec = 0f
        }

        when (
            endpointDetector.evaluate(
                timestampMs = queued.timestampMs,
                motion = handSpeedPerSec,
                bufferedFrames = sequenceBuffer.size,
                handsPresent = hasHands,
            )
        ) {
            EndpointSignal.SPECULATE -> {
                speculativeFrozen = true
                speculativeTriggers += 1
            }
            EndpointSignal.FINALIZE -> {
                val trigger = if (hasHands) "hold_still" else "hands_dropped"
                val hadSpeculative = speculativeFrozen
                speculativeFrozen = false
                state = if (hasHands) State.LOCKED else State.IDLE
                if (!hasHands) {
                    lastHandJoints = null
                    lastHandTimestampMs = null
                    handSpeedPerSec = 0f
                }
                endpointDetector.reset()
                emitCurrentSegment(
                    trigger = trigger,
                    timestampMs = queued.timestampMs,
                    overlapFrames = 0,
                    speculativeMatched = hadSpeculative,
                    out = out,
                )
                resampler.reset()
                frameRepairer.reset()
            }
            EndpointSignal.NONE -> {
                val stableAt = endpointDetector.stableStartMs
                if (!hasHands && sequenceBuffer.size < MINIMUM_FRAMES && stableAt != null &&
                    queued.timestampMs - stableAt >= handsDroppedMs
                ) {
                    if (sequenceBuffer.size > 0) droppedShortSegments += 1
                    state = State.IDLE
                    speculativeFrozen = false
                    sequenceBuffer.clear()
                    resampler.reset()
                    endpointDetector.reset()
                    lastHandJoints = null
                    lastHandTimestampMs = null
                    handSpeedPerSec = 0f
                }
            }
        }
    }

    private fun emitCurrentSegment(
        trigger: String,
        timestampMs: Long,
        overlapFrames: Int,
        speculativeMatched: Boolean = false,
        out: MutableList<RealtimeReplaySegment>,
    ) {
        val raw = if (overlapFrames > 0) {
            sequenceBuffer.finishWithOverlap(overlapFrames, includeScheduledSnapshot = true)
        } else {
            sequenceBuffer.finish(includeScheduledSnapshot = true)
        } ?: return
        val canonical = LiveSkeletonCanonicalizer.canonicalizeSequenceChannelFirst(raw)
        val frameCount = canonical.size / (3 * CSL_DAILY_POINT_COUNT)
        val segment = RealtimeReplaySegment(
            canonicalInput = canonical,
            frameCount = frameCount,
            trigger = trigger,
            endpointTimestampMs = timestampMs,
            speculativeMatched = speculativeMatched,
        )
        emittedSegments.add(segment)
        out.add(segment)
    }

    private fun resetTrackingState() {
        state = State.IDLE
        speculativeFrozen = false
        lastHandJoints = null
        lastHandTimestampMs = null
        handSpeedPerSec = 0f
        resampler.reset()
        sequenceBuffer.clear()
        endpointDetector.reset()
        frameRepairer.reset()
        framingAdvisor.reset()
    }

    private companion object {
        const val MINIMUM_FRAMES = 32
        const val DEFAULT_MIN_FRAME_INTERVAL_MS = 66L // ~15 FPS
        const val DEFAULT_HAND_SPEED_THRESHOLD = 0.28f
        const val DEFAULT_SPECULATIVE_MS = 80L
        const val DEFAULT_HANDS_DROPPED_MS = 180L
        const val DEFAULT_HOLD_STILL_MS = 280L
        const val DEFAULT_SOFT_CAP_WINDOW_START = 164
        const val DEFAULT_SOFT_CAP_HARD = 180
        const val DEFAULT_SOFT_CAP_OVERLAP = 10
        const val DEFAULT_SOFT_CAP_VALLEY_SPEED = 0.45f
        val MOTION_LANDMARK_INDICES = intArrayOf(9, 13, 17, 21, 25, 29, 30, 34, 38, 42, 46, 50)

        fun computeHandSpeedPerSecond(
            currentJoints: FloatArray,
            previousJoints: FloatArray?,
            dtMs: Long,
        ): Float {
            if (previousJoints == null || dtMs <= 0L) return 0f
            val dtSec = (dtMs / 1000f).coerceAtLeast(1f / 120f)
            var maxDist = 0f
            for (node in MOTION_LANDMARK_INDICES) {
                val base = node * 3
                val cx = currentJoints[base]
                val cy = currentJoints[base + 1]
                val px = previousJoints[base]
                val py = previousJoints[base + 1]
                if ((cx == 0f && cy == 0f) || (px == 0f && py == 0f)) continue
                val dx = cx - px
                val dy = cy - py
                val dist = sqrt(dx * dx + dy * dy)
                if (dist > maxDist) maxDist = dist
            }
            return maxDist / dtSec
        }
    }
}
