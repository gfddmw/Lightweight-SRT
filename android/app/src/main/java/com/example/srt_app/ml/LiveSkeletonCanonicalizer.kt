package com.example.srt_app.ml

import kotlin.math.abs
import kotlin.math.hypot

/**
 * Aligns live Android CameraX + MediaPipe Holistic 77-point skeletons to the exact
 * upright, 1:1 isotropic, torso-centered coordinate distribution used during CSL-Daily training.
 *
 * Fixes three critical live-camera domain gaps without retraining the acoustic model:
 * 1. Rotation fix: MediaPipe Tasks returns landmarks in the unrotated sensor buffer frame
 *    (90/270 deg sideways in portrait mode); rotates all 77 points upright.
 * 2. Aspect-ratio & framing normalization: Undoes 3:4 portrait / 4:3 landscape stretching and
 *    scales/centers the signer via robust median shoulder midpoint & width to match CSL-Daily's
 *    canonical 1280x1280 framing (`cx=0.508, cy=0.564, sw=0.303`).
 * 3. Bidirectional missing-part gap interpolation + edge extension matching the desktop extractor.
 */
internal object LiveSkeletonCanonicalizer {
    private const val CHANNEL_COUNT = 3
    private const val POINT_COUNT = CSL_DAILY_POINT_COUNT
    private const val LEFT_SHOULDER_NODE = 1
    private const val RIGHT_SHOULDER_NODE = 2

    // Canonical CSL-Daily 1280x1280 shoulder framing statistics (median over Dev clips).
    internal const val TARGET_SHOULDER_CENTER_X = 0.508f
    internal const val TARGET_SHOULDER_CENTER_Y = 0.564f
    internal const val TARGET_SHOULDER_WIDTH = 0.303f
    private const val MIN_VALID_SHOULDER_WIDTH = 0.04f
    private const val MIN_SCALE = 0.45f
    private const val MAX_SCALE = 3.0f
    private const val EPS = 1e-6f

    private val PART_RANGES = arrayOf(
        0 until 9,    // upper body
        9 until 30,   // left hand
        30 until 51,  // right hand
        51 until 77,  // face
    )

    /**
     * Rotates raw MediaPipe sensor-space `[77 * 3]` joints into upright 1:1 isotropic coordinates.
     *
     * Matches `LandmarkDisplayTransform.kt` rotation semantics (without selfie display mirroring,
     * since CameraX ImageAnalysis frames are unmirrored and training clips face the camera unmirrored).
     */
    fun toUprightIsotropic(
        rawJoints: FloatArray,
        inputWidth: Int,
        inputHeight: Int,
        rotationDegrees: Int,
    ): FloatArray {
        require(rawJoints.size == POINT_COUNT * CHANNEL_COUNT) {
            "Expected ${POINT_COUNT * CHANNEL_COUNT} values, got ${rawJoints.size}"
        }
        val normRot = ((rotationDegrees % 360) + 360) % 360
        val uprightW = if (normRot == 90 || normRot == 270) inputHeight else inputWidth
        val uprightH = if (normRot == 90 || normRot == 270) inputWidth else inputHeight
        val aspect = if (uprightW > 0 && uprightH > 0) {
            uprightW.toFloat() / uprightH.toFloat()
        } else {
            1.0f
        }

        val out = FloatArray(rawJoints.size)
        for (node in 0 until POINT_COUNT) {
            val base = node * CHANNEL_COUNT
            val x = rawJoints[base]
            val y = rawJoints[base + 1]
            val z = rawJoints[base + 2]
            if (x == 0f && y == 0f && z == 0f) continue

            val ux: Float
            val uy: Float
            when (normRot) {
                90 -> {
                    ux = 1.0f - y
                    uy = x
                }
                180 -> {
                    ux = 1.0f - x
                    uy = 1.0f - y
                }
                270 -> {
                    ux = y
                    uy = 1.0f - x
                }
                else -> {
                    ux = x
                    uy = y
                }
            }
            out[base] = 0.5f + (ux - 0.5f) * aspect
            out[base + 1] = uy
            out[base + 2] = z * aspect
        }
        return out
    }

    /**
     * Canonicalizes a channel-first `[3, T, 77]` sequence right before ONNX inference:
     * 1. Bidirectional per-part linear interpolation + edge extension for missing zero frames.
     * 2. Orientation safeguard if an OEM front/video pipeline inverted horizontal shoulder order.
     * 3. Robust median torso-box (shoulder midpoint + width) alignment to CSL-Daily canonical space.
     */
    fun canonicalizeSequenceChannelFirst(channelFirst: FloatArray): FloatArray {
        val valuesPerFrame = CHANNEL_COUNT * POINT_COUNT
        if (channelFirst.isEmpty() || channelFirst.size % valuesPerFrame != 0) {
            return channelFirst
        }
        val frameCount = channelFirst.size / valuesPerFrame
        if (frameCount <= 0) return channelFirst

        val out = channelFirst.copyOf()
        val planeSize = frameCount * POINT_COUNT

        // Step 1: Bidirectional per-part missing-frame interpolation + edge extension.
        interpolateMissingParts(out, frameCount, planeSize)

        // Step 2: Gather robust median shoulder geometry across valid body frames.
        val cxSamples = FloatArray(frameCount)
        val cySamples = FloatArray(frameCount)
        val swSamples = FloatArray(frameCount)
        val dxSamples = FloatArray(frameCount)
        var validCount = 0

        for (t in 0 until frameCount) {
            val rowBase = t * POINT_COUNT
            val lx = out[rowBase + LEFT_SHOULDER_NODE]
            val ly = out[planeSize + rowBase + LEFT_SHOULDER_NODE]
            val rx = out[rowBase + RIGHT_SHOULDER_NODE]
            val ry = out[planeSize + rowBase + RIGHT_SHOULDER_NODE]
            val lValid = abs(lx) + abs(ly) > EPS
            val rValid = abs(rx) + abs(ry) > EPS
            if (lValid && rValid) {
                val dx = lx - rx
                val dy = ly - ry
                val sw = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                if (sw >= MIN_VALID_SHOULDER_WIDTH) {
                    cxSamples[validCount] = 0.5f * (lx + rx)
                    cySamples[validCount] = 0.5f * (ly + ry)
                    swSamples[validCount] = sw
                    dxSamples[validCount] = dx
                    validCount++
                }
            }
        }
        if (validCount == 0) return out

        val medianDx = medianOfPrefix(dxSamples, validCount)
        val flipX = medianDx < -0.02f
        val medianCxRaw = medianOfPrefix(cxSamples, validCount)
        val medianCx = if (flipX) 1.0f - medianCxRaw else medianCxRaw
        val medianCy = medianOfPrefix(cySamples, validCount)
        val medianSw = medianOfPrefix(swSamples, validCount)
        val scale = (TARGET_SHOULDER_WIDTH / medianSw).coerceIn(MIN_SCALE, MAX_SCALE)

        // Step 3: Apply horizontal orientation fix (if needed) + canonical torso alignment.
        for (t in 0 until frameCount) {
            val rowBase = t * POINT_COUNT
            for (node in 0 until POINT_COUNT) {
                val ix = rowBase + node
                val iy = planeSize + rowBase + node
                val iz = 2 * planeSize + rowBase + node
                val x = out[ix]
                val y = out[iy]
                val z = out[iz]
                if (abs(x) + abs(y) + abs(z) <= EPS) continue
                val ux = if (flipX) 1.0f - x else x
                out[ix] = TARGET_SHOULDER_CENTER_X + (ux - medianCx) * scale
                out[iy] = TARGET_SHOULDER_CENTER_Y + (y - medianCy) * scale
                out[iz] = z * scale
            }
        }
        return out
    }

    private fun interpolateMissingParts(
        data: FloatArray,
        frameCount: Int,
        planeSize: Int,
    ) {
        val validFrames = IntArray(frameCount)
        for (part in PART_RANGES) {
            var count = 0
            for (t in 0 until frameCount) {
                val rowBase = t * POINT_COUNT
                var present = false
                for (node in part) {
                    if (
                        abs(data[rowBase + node]) +
                        abs(data[planeSize + rowBase + node]) +
                        abs(data[2 * planeSize + rowBase + node]) > EPS
                    ) {
                        present = true
                        break
                    }
                }
                if (present) validFrames[count++] = t
            }
            if (count == 0 || count == frameCount) continue

            // Extend first valid frame backward and last valid frame forward.
            val first = validFrames[0]
            for (t in 0 until first) {
                copyPartFrame(data, first, t, part, planeSize)
            }
            val last = validFrames[count - 1]
            for (t in last + 1 until frameCount) {
                copyPartFrame(data, last, t, part, planeSize)
            }

            // Linearly interpolate interior gaps.
            for (i in 0 until count - 1) {
                val start = validFrames[i]
                val end = validFrames[i + 1]
                val span = end - start
                if (span <= 1) continue
                val invSpan = 1.0f / span.toFloat()
                for (t in start + 1 until end) {
                    val ratio = (t - start) * invSpan
                    val dstRow = t * POINT_COUNT
                    val srcRowA = start * POINT_COUNT
                    val srcRowB = end * POINT_COUNT
                    for (c in 0 until CHANNEL_COUNT) {
                        val cOff = c * planeSize
                        for (node in part) {
                            val a = data[cOff + srcRowA + node]
                            val b = data[cOff + srcRowB + node]
                            data[cOff + dstRow + node] = a + (b - a) * ratio
                        }
                    }
                }
            }
        }
    }

    private fun copyPartFrame(
        data: FloatArray,
        srcFrame: Int,
        dstFrame: Int,
        part: IntRange,
        planeSize: Int,
    ) {
        val srcRow = srcFrame * POINT_COUNT
        val dstRow = dstFrame * POINT_COUNT
        for (c in 0 until CHANNEL_COUNT) {
            val cOff = c * planeSize
            for (node in part) {
                data[cOff + dstRow + node] = data[cOff + srcRow + node]
            }
        }
    }

    private fun medianOfPrefix(values: FloatArray, count: Int): Float {
        val slice = values.copyOf(count)
        slice.sort()
        val mid = count / 2
        return if (count % 2 == 1) slice[mid] else 0.5f * (slice[mid - 1] + slice[mid])
    }
}
