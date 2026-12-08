package com.example.srt_app.ui

import com.example.srt_app.ml.NormalizedPoint
import kotlin.math.abs
import kotlin.math.exp

/**
 * UI-only, frame-rate-independent exponential smoother for 15–24 FPS MediaPipe hand landmarks
 * rendered on 60–120Hz displays.
 *
 * - Strictly operates on display-projected normalized coordinates [0..1] for visual rendering only
 *   (never alters ML sequence buffers).
 * - Matches two-hand order by wrist proximity to prevent cross-screen jumps if detection order swaps.
 * - Snaps immediately on hand appearance, disappearance, or large jumps to prevent ghosting trails.
 * - Reuses flat FloatArrays so every 60/120Hz draw frame performs zero heap allocations.
 */
internal class SkeletonOverlaySmoother(
    private val lambdaPerSec: Float = 42f,
    private val snapDistanceThreshold: Float = 0.24f,
    private val convergenceEpsilon: Float = 0.0008f,
) {
    private val currentHands = Array(MAX_HANDS) { FloatArray(LANDMARKS_PER_HAND * 2) }
    private val targetHands = Array(MAX_HANDS) { FloatArray(LANDMARKS_PER_HAND * 2) }
    private val scratchHands = Array(MAX_HANDS) { FloatArray(LANDMARKS_PER_HAND * 2) }
    private val currentCounts = IntArray(MAX_HANDS)
    private val targetCounts = IntArray(MAX_HANDS)
    private val scratchCounts = IntArray(MAX_HANDS)

    var activeHandCount: Int = 0
        private set

    var hasPendingMotion: Boolean = false
        private set

    fun clear() {
        activeHandCount = 0
        hasPendingMotion = false
        for (i in 0 until MAX_HANDS) {
            currentCounts[i] = 0
            targetCounts[i] = 0
        }
    }

    /**
     * Ingests a new [SkeletonOverlayFrame] and projects all hand landmarks into display-normalized
     * [0..1] coordinates with zero per-point allocations.
     */
    fun updateTarget(
        frame: SkeletonOverlayFrame,
        mirrorHorizontally: Boolean,
        immediate: Boolean = false,
    ) {
        val hands = frame.handLandmarks
        if (hands.isNullOrEmpty()) {
            clear()
            return
        }

        val count = hands.size.coerceAtMost(MAX_HANDS)
        for (h in 0 until count) {
            val pts = hands[h]
            val ptCount = pts.size.coerceAtMost(LANDMARKS_PER_HAND)
            scratchCounts[h] = ptCount
            val dst = scratchHands[h]
            for (i in 0 until ptCount) {
                val pt = pts[i]
                projectToNormalizedDisplay(
                    x = pt.x,
                    y = pt.y,
                    inputWidth = frame.inputWidth,
                    inputHeight = frame.inputHeight,
                    rotationDegrees = frame.rotationDegrees,
                    cropLeft = frame.cropLeft,
                    cropTop = frame.cropTop,
                    cropRight = frame.cropRight,
                    cropBottom = frame.cropBottom,
                    mirrorHorizontally = mirrorHorizontally,
                    out = dst,
                    outOffset = i * 2,
                )
            }
        }

        // If hand count changed or immediate snap requested, copy directly with no trailing ghost.
        if (immediate || activeHandCount != count) {
            activeHandCount = count
            for (h in 0 until count) {
                val len = scratchCounts[h] * 2
                scratchHands[h].copyInto(targetHands[h], 0, 0, len)
                scratchHands[h].copyInto(currentHands[h], 0, 0, len)
                targetCounts[h] = scratchCounts[h]
                currentCounts[h] = scratchCounts[h]
            }
            hasPendingMotion = false
            return
        }

        // Match 2 hands by wrist (index 0) distance to guard against transient index swaps.
        val swapTwoHands = count == 2 && currentCounts[0] > 0 && currentCounts[1] > 0 &&
            scratchCounts[0] > 0 && scratchCounts[1] > 0 && run {
                val direct = squaredDist(currentHands[0], scratchHands[0]) +
                    squaredDist(currentHands[1], scratchHands[1])
                val swapped = squaredDist(currentHands[0], scratchHands[1]) +
                    squaredDist(currentHands[1], scratchHands[0])
                swapped + 0.0004f < direct
            }

        val snapSq = snapDistanceThreshold * snapDistanceThreshold
        var anyDiff = false
        for (h in 0 until count) {
            val srcIdx = if (swapTwoHands) 1 - h else h
            val ptCount = scratchCounts[srcIdx]
            val len = ptCount * 2
            val src = scratchHands[srcIdx]
            val tgt = targetHands[h]
            val cur = currentHands[h]
            src.copyInto(tgt, 0, 0, len)
            targetCounts[h] = ptCount

            if (currentCounts[h] != ptCount || (ptCount > 0 && squaredDist(cur, tgt) > snapSq)) {
                src.copyInto(cur, 0, 0, len)
                currentCounts[h] = ptCount
            } else {
                for (k in 0 until len) {
                    if (abs(tgt[k] - cur[k]) > convergenceEpsilon) {
                        anyDiff = true
                        break
                    }
                }
            }
        }
        hasPendingMotion = anyDiff
    }

    /**
     * Advances smoothed display coordinates by [dtSec].
     * Returns true if further animation frames are needed to converge.
     */
    fun step(dtSec: Float): Boolean {
        if (activeHandCount == 0 || !hasPendingMotion) {
            hasPendingMotion = false
            return false
        }
        val clampedDt = dtSec.coerceIn(0.0005f, 0.05f)
        val alpha = 1f - exp(-lambdaPerSec * clampedDt)
        var maxResidual = 0f

        for (h in 0 until activeHandCount) {
            val cur = currentHands[h]
            val tgt = targetHands[h]
            val len = currentCounts[h] * 2
            for (k in 0 until len) {
                val next = cur[k] + (tgt[k] - cur[k]) * alpha
                val residual = abs(tgt[k] - next)
                if (residual <= convergenceEpsilon) {
                    cur[k] = tgt[k]
                } else {
                    cur[k] = next
                    if (residual > maxResidual) maxResidual = residual
                }
            }
        }

        hasPendingMotion = maxResidual > convergenceEpsilon
        return hasPendingMotion
    }

    fun pointCount(handIndex: Int): Int = currentCounts[handIndex]

    fun normalizedCoords(handIndex: Int): FloatArray = currentHands[handIndex]

    companion object {
        const val MAX_HANDS = 2
        const val LANDMARKS_PER_HAND = 21

        private fun squaredDist(a: FloatArray, b: FloatArray): Float {
            val dx = a[0] - b[0]
            val dy = a[1] - b[1]
            return dx * dx + dy * dy
        }
    }
}

/**
 * Zero-allocation display-normalized [0..1] projection matching [landmarkDisplayPoint].
 */
internal fun projectToNormalizedDisplay(
    x: Float,
    y: Float,
    inputWidth: Int,
    inputHeight: Int,
    rotationDegrees: Int,
    cropLeft: Int,
    cropTop: Int,
    cropRight: Int,
    cropBottom: Int,
    mirrorHorizontally: Boolean,
    out: FloatArray,
    outOffset: Int,
) {
    if (inputWidth <= 0 || inputHeight <= 0) {
        out[outOffset] = x
        out[outOffset + 1] = y
        return
    }
    val hasValidCrop = cropLeft >= 0 && cropTop >= 0 &&
        cropRight > cropLeft && cropBottom > cropTop &&
        cropRight <= inputWidth && cropBottom <= inputHeight
    val left = if (hasValidCrop) cropLeft.toFloat() else 0f
    val top = if (hasValidCrop) cropTop.toFloat() else 0f
    val right = if (hasValidCrop) cropRight.toFloat() else inputWidth.toFloat()
    val bottom = if (hasValidCrop) cropBottom.toFloat() else inputHeight.toFloat()
    val cropRelativeX = (x * inputWidth - left) / (right - left)
    val cropRelativeY = (y * inputHeight - top) / (bottom - top)
    val normalizedRotation = ((rotationDegrees % 360) + 360) % 360
    val rx: Float
    val ry: Float
    when (normalizedRotation) {
        90 -> {
            rx = 1f - cropRelativeY
            ry = cropRelativeX
        }
        180 -> {
            rx = 1f - cropRelativeX
            ry = 1f - cropRelativeY
        }
        270 -> {
            rx = cropRelativeY
            ry = 1f - cropRelativeX
        }
        else -> {
            rx = cropRelativeX
            ry = cropRelativeY
        }
    }
    out[outOffset] = if (mirrorHorizontally) 1f - rx else rx
    out[outOffset + 1] = ry
}
