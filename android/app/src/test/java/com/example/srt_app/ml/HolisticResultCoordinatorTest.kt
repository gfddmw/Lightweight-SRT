package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class HolisticResultCoordinatorTest {
    @Test
    fun `same timestamp auxiliary results are assembled with hands`() {
        val coordinator = HolisticResultCoordinator()
        coordinator.updatePose(10L, points(25, 0, 0.11f))
        coordinator.updateFace(10L, points(455, 10, 0.51f))

        val result = coordinator.assemble(
            timestampMs = 10L,
            leftHand = points(21, 0, 0.21f),
            rightHand = null,
        )

        assertTrue(result.frame.hasHands)
        assertEquals(10L, result.poseTimestampMs)
        assertEquals(10L, result.faceTimestampMs)
        assertEquals(0.11f, result.frame.joints[0], 0.0001f)
        assertEquals(0.21f, result.frame.joints[9 * 3], 0.0001f)
        assertEquals(0.51f, result.frame.joints[51 * 3], 0.0001f)
    }

    @Test
    fun `future auxiliary results are never mixed into an older hand frame`() {
        val coordinator = HolisticResultCoordinator()
        coordinator.updatePose(20L, points(25, 0, 0.20f))
        coordinator.updateFace(20L, points(455, 10, 0.50f))

        val result = coordinator.assemble(
            timestampMs = 19L,
            leftHand = points(21, 0, 0.21f),
            rightHand = null,
        )

        assertNull(result.poseTimestampMs)
        assertNull(result.faceTimestampMs)
        assertEquals(0.0f, result.frame.joints[0], 0.0001f)
        assertEquals(0.0f, result.frame.joints[51 * 3], 0.0001f)
    }

    @Test
    fun `late stale callbacks cannot replace newer auxiliary cache`() {
        val coordinator = HolisticResultCoordinator()
        coordinator.updatePose(20L, points(25, 0, 0.20f))
        coordinator.updatePose(10L, points(25, 0, 0.10f))

        val result = coordinator.assemble(
            timestampMs = 21L,
            leftHand = points(21, 0, 0.21f),
            rightHand = null,
        )

        assertEquals(20L, result.poseTimestampMs)
        assertEquals(0.20f, result.frame.joints[0], 0.0001f)
    }

    @Test
    fun `no-hand result clears auxiliary cache for the next sequence`() {
        val coordinator = HolisticResultCoordinator()
        coordinator.updatePose(10L, points(25, 0, 0.10f))

        val noHands = coordinator.assemble(11L, null, null)
        val nextSequence = coordinator.assemble(
            timestampMs = 12L,
            leftHand = points(21, 0, 0.21f),
            rightHand = null,
        )

        assertFalse(noHands.frame.hasHands)
        assertNull(nextSequence.poseTimestampMs)
        assertEquals(0.0f, nextSequence.frame.joints[0], 0.0001f)
    }

    @Test
    fun `late auxiliary callback from a finished sequence is rejected`() {
        val coordinator = HolisticResultCoordinator()
        coordinator.updatePose(10L, points(25, 0, 0.10f))
        coordinator.assemble(20L, null, null)

        coordinator.updatePose(19L, points(25, 0, 0.19f))
        val nextSequence = coordinator.assemble(
            timestampMs = 21L,
            leftHand = points(21, 0, 0.21f),
            rightHand = null,
        )

        assertNull(nextSequence.poseTimestampMs)
        assertEquals(0.0f, nextSequence.frame.joints[0], 0.0001f)
    }

    private fun points(size: Int, index: Int, x: Float): List<NormalizedPoint> {
        return List(size) { pointIndex ->
            if (pointIndex == index) NormalizedPoint(x, 0.0f, 0.0f)
            else NormalizedPoint.ZERO
        }
    }
}
