package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.hypot

class LiveSkeletonCanonicalizerTest {
    @Test
    fun `upright square video is preserved as exact identity`() {
        val raw = FloatArray(CSL_DAILY_POINT_COUNT * 3)
        raw[0] = 0.52f; raw[1] = 0.45f; raw[2] = -0.10f
        raw[9 * 3] = 0.68f; raw[9 * 3 + 1] = 0.72f; raw[9 * 3 + 2] = -0.05f

        val out = LiveSkeletonCanonicalizer.toUprightIsotropic(raw, 1280, 1280, 0)

        assertEquals(0.52f, out[0], 1e-6f)
        assertEquals(0.45f, out[1], 1e-6f)
        assertEquals(-0.10f, out[2], 1e-6f)
        assertEquals(0.68f, out[9 * 3], 1e-6f)
        assertEquals(0.72f, out[9 * 3 + 1], 1e-6f)
        assertEquals(-0.05f, out[9 * 3 + 2], 1e-6f)
        // Missing nodes remain exact zero
        assertEquals(0.0f, out[30 * 3], 1e-6f)
    }

    @Test
    fun `portrait 90 degree back camera rotates upright and removes 3 to 4 stretch`() {
        val raw = FloatArray(CSL_DAILY_POINT_COUNT * 3)
        // In unrotated 640x480 sensor space with rotation=90:
        // uprightX = 1 - y, uprightY = x; uprightW = 480, uprightH = 640 -> aspect = 0.75
        // Left shoulder at upright (0.70, 0.50) => raw (x=0.50, y=0.30)
        // Right shoulder at upright (0.30, 0.50) => raw (x=0.50, y=0.70)
        raw[1 * 3] = 0.50f; raw[1 * 3 + 1] = 0.30f; raw[1 * 3 + 2] = -0.20f
        raw[2 * 3] = 0.50f; raw[2 * 3 + 1] = 0.70f; raw[2 * 3 + 2] = -0.20f

        val out = LiveSkeletonCanonicalizer.toUprightIsotropic(raw, 640, 480, 90)

        // Isotropic X: 0.5 + (0.70 - 0.5) * 0.75 = 0.65; 0.5 + (0.30 - 0.5) * 0.75 = 0.35
        assertEquals(0.65f, out[1 * 3], 1e-5f)
        assertEquals(0.50f, out[1 * 3 + 1], 1e-5f)
        assertEquals(-0.15f, out[1 * 3 + 2], 1e-5f)
        assertEquals(0.35f, out[2 * 3], 1e-5f)
        assertEquals(0.50f, out[2 * 3 + 1], 1e-5f)
    }

    @Test
    fun `canonicalizeSequence aligns off-center small monitor framing to CSL-Daily shoulder box`() {
        val frames = 5
        val buf = HolisticSequenceBuffer(
            minimumFrames = 2,
            targetFrames = 2,
            maximumFrames = 10,
            inferenceStride = 2,
            smoothingFactor = 1.0f,
        )
        repeat(frames) { t ->
            val f = FloatArray(CSL_DAILY_POINT_COUNT * 3)
            // Small off-center signer: shoulder center = (0.35, 0.40), width = 0.1515 (half of 0.303)
            f[1 * 3] = 0.42575f; f[1 * 3 + 1] = 0.40f; f[1 * 3 + 2] = -0.05f
            f[2 * 3] = 0.27425f; f[2 * 3 + 1] = 0.40f; f[2 * 3 + 2] = -0.05f
            // Left hand wrist 0.05 to the right and 0.05 below shoulder center
            f[9 * 3] = 0.40f + t * 0.005f; f[9 * 3 + 1] = 0.45f; f[9 * 3 + 2] = -0.02f
            buf.add(f)
        }
        val raw = buf.snapshotChannelFirst()
        val aligned = LiveSkeletonCanonicalizer.canonicalizeSequenceChannelFirst(raw)

        val plane = frames * CSL_DAILY_POINT_COUNT
        val lx = aligned[1]
        val ly = aligned[plane + 1]
        val rx = aligned[2]
        val ry = aligned[plane + 2]
        assertEquals(LiveSkeletonCanonicalizer.TARGET_SHOULDER_CENTER_X, 0.5f * (lx + rx), 1e-3f)
        assertEquals(LiveSkeletonCanonicalizer.TARGET_SHOULDER_CENTER_Y, 0.5f * (ly + ry), 1e-3f)
        assertEquals(
            LiveSkeletonCanonicalizer.TARGET_SHOULDER_WIDTH,
            hypot((lx - rx).toDouble(), (ly - ry).toDouble()).toFloat(),
            1e-3f,
        )
        // Scale is 2.0 -> left hand wrist offset (0.05, 0.05) becomes (0.10, 0.10) from target center
        assertEquals(LiveSkeletonCanonicalizer.TARGET_SHOULDER_CENTER_X + 0.10f, aligned[9], 1e-3f)
        assertEquals(LiveSkeletonCanonicalizer.TARGET_SHOULDER_CENTER_Y + 0.10f, aligned[plane + 9], 1e-3f)
        // Missing right hand stays zero
        assertEquals(0.0f, aligned[30], 1e-6f)
    }

    @Test
    fun `canonicalizeSequence interpolates missing hand gaps bidirectionally and fixes inverted x`() {
        val frames = 5
        val buf = HolisticSequenceBuffer(
            minimumFrames = 2,
            targetFrames = 2,
            maximumFrames = 10,
            inferenceStride = 2,
            smoothingFactor = 1.0f,
        )
        for (t in 0 until frames) {
            val f = FloatArray(CSL_DAILY_POINT_COUNT * 3)
            // Inverted horizontal shoulder order (lsh.x < rsh.x) to trigger flipX safeguard
            f[1 * 3] = 0.35f; f[1 * 3 + 1] = 0.564f; f[1 * 3 + 2] = -0.1f
            f[2 * 3] = 0.653f; f[2 * 3 + 1] = 0.564f; f[2 * 3 + 2] = -0.1f
            // Left hand present only on frames 1 and 3 -> frame 0 extends from 1, frame 2 interpolates, frame 4 extends from 3
            if (t == 1) {
                f[9 * 3] = 0.30f; f[9 * 3 + 1] = 0.60f; f[9 * 3 + 2] = -0.04f
            } else if (t == 3) {
                f[9 * 3] = 0.20f; f[9 * 3 + 1] = 0.80f; f[9 * 3 + 2] = -0.04f
            }
            buf.add(f)
        }

        val aligned = LiveSkeletonCanonicalizer.canonicalizeSequenceChannelFirst(buf.snapshotChannelFirst())
        val plane = frames * CSL_DAILY_POINT_COUNT

        // After flipX, left shoulder must be to the right of right shoulder (matching CSL-Daily convention)
        assertTrue(aligned[1] > aligned[2])
        // Leading frame 0 must equal frame 1; trailing frame 4 must equal frame 3; interior frame 2 is midpoint
        assertEquals(aligned[1 * CSL_DAILY_POINT_COUNT + 9], aligned[0 * CSL_DAILY_POINT_COUNT + 9], 1e-5f)
        assertEquals(aligned[3 * CSL_DAILY_POINT_COUNT + 9], aligned[4 * CSL_DAILY_POINT_COUNT + 9], 1e-5f)
        val y1 = aligned[plane + 1 * CSL_DAILY_POINT_COUNT + 9]
        val y2 = aligned[plane + 2 * CSL_DAILY_POINT_COUNT + 9]
        val y3 = aligned[plane + 3 * CSL_DAILY_POINT_COUNT + 9]
        assertEquals(0.5f * (y1 + y3), y2, 1e-4f)
    }
}
