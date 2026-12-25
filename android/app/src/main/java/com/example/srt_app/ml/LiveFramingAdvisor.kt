package com.example.srt_app.ml

import kotlin.math.abs
import kotlin.math.hypot

/**
 * Live camera framing & tracking quality state computed from upright isotropic 77-pt skeletons.
 */
enum class LiveFramingHint {
    GOOD,
    SHOW_SHOULDERS,
    TOO_CLOSE,
    TOO_FAR,
    CENTER_TORSO,
    HANDS_NEAR_EDGE,
}

/**
 * Hysteresis-stabilized framing advisor that checks shoulder geometry and hand proximity to the
 * visible camera boundaries so users get actionable guidance without distracting flicker.
 */
internal class LiveFramingAdvisor(
    private val enterFrames: Int = DEFAULT_ENTER_FRAMES,
    private val exitFrames: Int = DEFAULT_EXIT_FRAMES,
) {
    private var currentHint: LiveFramingHint = LiveFramingHint.GOOD
    private var pendingHint: LiveFramingHint = LiveFramingHint.GOOD
    private var pendingCount: Int = 0

    init {
        require(enterFrames >= 1) { "enterFrames must be >= 1" }
        require(exitFrames >= 1) { "exitFrames must be >= 1" }
    }

    val activeHint: LiveFramingHint
        get() = currentHint

    fun reset() {
        currentHint = LiveFramingHint.GOOD
        pendingHint = LiveFramingHint.GOOD
        pendingCount = 0
    }

    fun update(
        uprightJoints: FloatArray,
        hasHands: Boolean,
        uprightAspectRatio: Float = 1.0f,
    ): LiveFramingHint {
        val raw = evaluateFrame(
            uprightJoints = uprightJoints,
            hasHands = hasHands,
            uprightAspectRatio = uprightAspectRatio,
        )
        if (raw == currentHint) {
            pendingHint = raw
            pendingCount = 0
            return currentHint
        }
        if (raw == pendingHint) {
            pendingCount += 1
        } else {
            pendingHint = raw
            pendingCount = 1
        }
        val threshold = if (raw == LiveFramingHint.GOOD) exitFrames else enterFrames
        if (pendingCount >= threshold) {
            currentHint = raw
            pendingCount = 0
        }
        return currentHint
    }

    internal fun evaluateFrame(
        uprightJoints: FloatArray,
        hasHands: Boolean,
        uprightAspectRatio: Float = 1.0f,
    ): LiveFramingHint {
        if (uprightJoints.size < CSL_DAILY_POINT_COUNT * 3) return LiveFramingHint.GOOD
        val aspect = uprightAspectRatio.takeIf { it.isFinite() && it > 0.1f } ?: 1.0f
        val halfSpanX = 0.5f * aspect
        val minVisibleX = 0.5f - halfSpanX
        val maxVisibleX = 0.5f + halfSpanX

        val lx = uprightJoints[LEFT_SHOULDER_NODE * 3]
        val ly = uprightJoints[LEFT_SHOULDER_NODE * 3 + 1]
        val rx = uprightJoints[RIGHT_SHOULDER_NODE * 3]
        val ry = uprightJoints[RIGHT_SHOULDER_NODE * 3 + 1]
        val lValid = abs(lx) + abs(ly) > EPS
        val rValid = abs(rx) + abs(ry) > EPS
        val hasShoulders = lValid && rValid

        if (!hasShoulders) {
            return if (hasHands) LiveFramingHint.SHOW_SHOULDERS else LiveFramingHint.GOOD
        }

        val shoulderWidth = hypot((lx - rx).toDouble(), (ly - ry).toDouble()).toFloat()
        val shoulderCx = 0.5f * (lx + rx)
        val shoulderCy = 0.5f * (ly + ry)

        val maxComfortableShoulderWidth = MAX_SHOULDER_WIDTH_FRACTION * minOf(1.0f, aspect)
        if (shoulderWidth > maxComfortableShoulderWidth) {
            return LiveFramingHint.TOO_CLOSE
        }
        if (shoulderWidth >= MIN_VALID_SHOULDER_WIDTH && shoulderWidth < MIN_COMFORTABLE_SHOULDER_WIDTH) {
            return LiveFramingHint.TOO_FAR
        }
        if (
            abs(shoulderCx - 0.5f) > MAX_CENTER_OFFSET_FRACTION * aspect ||
            shoulderCy < MIN_SHOULDER_Y ||
            shoulderCy > MAX_SHOULDER_Y
        ) {
            return LiveFramingHint.CENTER_TORSO
        }

        if (hasHands) {
            val edgeMarginX = EDGE_MARGIN_FRACTION * aspect
            for (node in HAND_KEY_NODES) {
                val base = node * 3
                val x = uprightJoints[base]
                val y = uprightJoints[base + 1]
                val z = uprightJoints[base + 2]
                if (abs(x) + abs(y) + abs(z) <= EPS) continue
                if (
                    x < minVisibleX + edgeMarginX ||
                    x > maxVisibleX - edgeMarginX ||
                    y < EDGE_MARGIN_Y ||
                    y > 1.0f - EDGE_MARGIN_Y
                ) {
                    return LiveFramingHint.HANDS_NEAR_EDGE
                }
            }
        }

        return LiveFramingHint.GOOD
    }

    private companion object {
        const val LEFT_SHOULDER_NODE = 1
        const val RIGHT_SHOULDER_NODE = 2
        const val EPS = 1e-6f
        const val MIN_VALID_SHOULDER_WIDTH = 0.04f
        const val MIN_COMFORTABLE_SHOULDER_WIDTH = 0.14f
        const val MAX_SHOULDER_WIDTH_FRACTION = 0.62f
        const val MAX_CENTER_OFFSET_FRACTION = 0.30f
        const val MIN_SHOULDER_Y = 0.18f
        const val MAX_SHOULDER_Y = 0.86f
        const val EDGE_MARGIN_FRACTION = 0.04f
        const val EDGE_MARGIN_Y = 0.04f
        const val DEFAULT_ENTER_FRAMES = 5
        const val DEFAULT_EXIT_FRAMES = 3

        // Left & right wrists and fingertips (Holistic77 indices)
        val HAND_KEY_NODES = intArrayOf(9, 13, 17, 21, 25, 29, 30, 34, 38, 42, 46, 50)
    }
}
