package com.example.srt_app.ui

import com.example.srt_app.ml.NormalizedPoint
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SkeletonOverlaySmootherTest {

    private fun handAt(x: Float, y: Float): List<NormalizedPoint> =
        List(21) { idx -> NormalizedPoint(x + idx * 0.001f, y + idx * 0.001f, 0f) }

    private fun frameOf(vararg hands: List<NormalizedPoint>): SkeletonOverlayFrame =
        SkeletonOverlayFrame(
            handLandmarks = hands.toList(),
            inputWidth = 100,
            inputHeight = 100,
            rotationDegrees = 0,
            cropLeft = 0,
            cropTop = 0,
            cropRight = 100,
            cropBottom = 100,
        )

    @Test
    fun `first hand appearance snaps immediately without trailing motion`() {
        val smoother = SkeletonOverlaySmoother()
        smoother.updateTarget(frameOf(handAt(0.3f, 0.4f)), mirrorHorizontally = false)

        assertEquals(1, smoother.activeHandCount)
        assertFalse(smoother.hasPendingMotion)
        assertEquals(0.3f, smoother.normalizedCoords(0)[0], 1e-5f)
        assertEquals(0.4f, smoother.normalizedCoords(0)[1], 1e-5f)
    }

    @Test
    fun `subsequent hand motion interpolates smoothly and converges to rest`() {
        val smoother = SkeletonOverlaySmoother()
        smoother.updateTarget(frameOf(handAt(0.30f, 0.40f)), mirrorHorizontally = false)
        smoother.updateTarget(frameOf(handAt(0.36f, 0.44f)), mirrorHorizontally = false)

        assertTrue("Expected pending smooth motion after target update", smoother.hasPendingMotion)

        // Single 60Hz step moves monotonically partway toward target without overshoot
        assertTrue(smoother.step(1f / 60f))
        val midX = smoother.normalizedCoords(0)[0]
        val midY = smoother.normalizedCoords(0)[1]
        assertTrue("Expected midX in (0.30, 0.36), got $midX", midX > 0.30f && midX < 0.36f)
        assertTrue("Expected midY in (0.40, 0.44), got $midY", midY > 0.40f && midY < 0.44f)

        // Converges cleanly within a handful of display frames and stops requesting frames
        var frames = 0
        while (smoother.hasPendingMotion && frames < 30) {
            smoother.step(1f / 60f)
            frames++
        }
        assertFalse("Smoother must converge and idle", smoother.hasPendingMotion)
        assertEquals(0.36f, smoother.normalizedCoords(0)[0], 1e-4f)
        assertEquals(0.44f, smoother.normalizedCoords(0)[1], 1e-4f)
    }

    @Test
    fun `swapped two-hand order matches nearest wrist instead of flying across screen`() {
        val smoother = SkeletonOverlaySmoother()
        val leftHand = handAt(0.20f, 0.50f)
        val rightHand = handAt(0.75f, 0.50f)
        smoother.updateTarget(frameOf(leftHand, rightHand), mirrorHorizontally = false)

        // Swap ordering in next frame with tiny motion
        smoother.updateTarget(
            frameOf(handAt(0.76f, 0.50f), handAt(0.21f, 0.50f)),
            mirrorHorizontally = false,
        )
        smoother.step(1f / 60f)

        // Track 0 must stay near left hand (~0.20), Track 1 near right hand (~0.75)
        assertTrue(smoother.normalizedCoords(0)[0] in 0.20f..0.22f)
        assertTrue(smoother.normalizedCoords(1)[0] in 0.75f..0.77f)
    }

    @Test
    fun `large jump snaps immediately to prevent ghost trails`() {
        val smoother = SkeletonOverlaySmoother()
        smoother.updateTarget(frameOf(handAt(0.10f, 0.20f)), mirrorHorizontally = false)
        smoother.updateTarget(frameOf(handAt(0.80f, 0.80f)), mirrorHorizontally = false)

        assertFalse(smoother.hasPendingMotion)
        assertEquals(0.80f, smoother.normalizedCoords(0)[0], 1e-5f)
        assertEquals(0.80f, smoother.normalizedCoords(0)[1], 1e-5f)
    }

    @Test
    fun `empty landmarks clear active hands`() {
        val smoother = SkeletonOverlaySmoother()
        smoother.updateTarget(frameOf(handAt(0.4f, 0.5f)), mirrorHorizontally = false)
        assertEquals(1, smoother.activeHandCount)

        smoother.updateTarget(SkeletonOverlayFrame(handLandmarks = emptyList()), mirrorHorizontally = false)
        assertEquals(0, smoother.activeHandCount)
        assertFalse(smoother.hasPendingMotion)
    }

    @Test
    fun `zero-allocation projection matches landmarkDisplayPoint with crop rotation and mirror`() {
        val out = FloatArray(2)
        projectToNormalizedDisplay(
            x = 0.5f,
            y = 0.2f,
            inputWidth = 640,
            inputHeight = 480,
            rotationDegrees = 90,
            cropLeft = 0,
            cropTop = 96,
            cropRight = 640,
            cropBottom = 384,
            mirrorHorizontally = true,
            out = out,
            outOffset = 0,
        )
        val expected = landmarkDisplayPoint(
            x = 0.5f,
            y = 0.2f,
            inputWidth = 640,
            inputHeight = 480,
            rotationDegrees = 90,
            cropLeft = 0,
            cropTop = 96,
            cropRight = 640,
            cropBottom = 384,
            mirrorHorizontally = true,
            viewportWidth = 360f,
            viewportHeight = 800f,
        )
        assertEquals(expected.x, out[0] * 360f, 1e-4f)
        assertEquals(expected.y, out[1] * 800f, 1e-4f)
    }

    @Test
    fun `smoothing is refresh-rate independent between 60Hz and 120Hz`() {
        val smoother60 = SkeletonOverlaySmoother()
        val smoother120 = SkeletonOverlaySmoother()
        val start = frameOf(handAt(0.25f, 0.35f))
        val target = frameOf(handAt(0.35f, 0.45f))

        smoother60.updateTarget(start, mirrorHorizontally = false)
        smoother60.updateTarget(target, mirrorHorizontally = false)
        smoother60.step(1f / 60f)

        smoother120.updateTarget(start, mirrorHorizontally = false)
        smoother120.updateTarget(target, mirrorHorizontally = false)
        smoother120.step(1f / 120f)
        smoother120.step(1f / 120f)

        assertEquals(smoother60.normalizedCoords(0)[0], smoother120.normalizedCoords(0)[0], 1e-5f)
        assertEquals(smoother60.normalizedCoords(0)[1], smoother120.normalizedCoords(0)[1], 1e-5f)
    }
}
