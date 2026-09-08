package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class HandLandmarkAssignmentTest {
    @Test
    fun `assigns distinct labels without changing landmark ownership`() {
        val left = pointsAt(0.8f)
        val right = pointsAt(0.2f)

        val result = assignSignerHands(
            candidates = listOf(
                LabeledHandLandmarks("Left", left),
                LabeledHandLandmarks("Right", right),
            ),
            inputMirrored = false,
        )

        assertSame(left, result.left)
        assertSame(right, result.right)
        assertFalse(result.conflictResolved)
    }

    @Test
    fun `maps distinct labels through mirrored input`() {
        val detectedLeft = pointsAt(0.2f)
        val detectedRight = pointsAt(0.8f)

        val result = assignSignerHands(
            candidates = listOf(
                LabeledHandLandmarks("Left", detectedLeft),
                LabeledHandLandmarks("Right", detectedRight),
            ),
            inputMirrored = true,
        )

        assertSame(detectedRight, result.left)
        assertSame(detectedLeft, result.right)
        assertFalse(result.conflictResolved)
    }

    @Test
    fun `keeps a single labeled hand`() {
        val right = pointsAt(0.3f)

        val result = assignSignerHands(
            candidates = listOf(LabeledHandLandmarks("Right", right)),
            inputMirrored = false,
        )

        assertNull(result.left)
        assertSame(right, result.right)
        assertFalse(result.conflictResolved)
    }

    @Test
    fun `resolves duplicate labels by horizontal order without dropping a hand`() {
        val imageLeft = pointsAt(0.2f)
        val imageRight = pointsAt(0.8f)

        val result = assignSignerHands(
            candidates = listOf(
                LabeledHandLandmarks("Right", imageRight),
                LabeledHandLandmarks("Right", imageLeft),
            ),
            inputMirrored = false,
        )

        assertSame(imageRight, result.left)
        assertSame(imageLeft, result.right)
        assertTrue(result.conflictResolved)
    }

    @Test
    fun `returns empty assignment for no candidates`() {
        val result = assignSignerHands(emptyList(), inputMirrored = false)

        assertNull(result.left)
        assertNull(result.right)
        assertFalse(result.conflictResolved)
        assertEquals(0, result.detectedHandCount)
    }

    private fun pointsAt(x: Float): List<NormalizedPoint> {
        return List(21) { index -> NormalizedPoint(x, index / 21.0f, 0.0f) }
    }
}
