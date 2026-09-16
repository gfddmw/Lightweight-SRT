package com.example.srt_app.ml

import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Test

class HandIdentityTrackerTest {
    @Test
    fun `same-frame pose wrists override incorrect handedness labels`() {
        val tracker = HandIdentityTracker()
        val imageLeft = pointsAt(0.2f)
        val imageRight = pointsAt(0.8f)
        tracker.updatePose(100L, poseWithWrists(leftX = 0.2f, rightX = 0.8f))

        val result = tracker.assign(
            timestampMs = 100L,
            candidates = listOf(
                LabeledHandLandmarks("Right", imageLeft, 0.99f),
                LabeledHandLandmarks("Left", imageRight, 0.99f),
            ),
            inputMirrored = false,
        )

        assertSame(imageLeft, result.left)
        assertSame(imageRight, result.right)
    }

    @Test
    fun `mirrored handedness is used when pose and tracks are unavailable`() {
        val tracker = HandIdentityTracker()
        val candidate = pointsAt(0.25f)

        val result = tracker.assign(
            timestampMs = 100L,
            candidates = listOf(LabeledHandLandmarks("Left", candidate, 0.9f)),
            inputMirrored = true,
        )

        assertNull(result.left)
        assertSame(candidate, result.right)
    }

    @Test
    fun `trajectory prediction preserves identities while hands cross`() {
        val tracker = HandIdentityTracker(maxTrackAgeMs = 500L)
        val left0 = pointsAt(0.2f)
        val right0 = pointsAt(0.8f)
        tracker.updatePose(0L, poseWithWrists(leftX = 0.2f, rightX = 0.8f))
        tracker.assign(
            0L,
            listOf(
                LabeledHandLandmarks("Left", left0),
                LabeledHandLandmarks("Right", right0),
            ),
            false,
        )
        val left1 = pointsAt(0.4f)
        val right1 = pointsAt(0.6f)
        tracker.updatePose(100L, null)
        tracker.assign(
            100L,
            listOf(
                LabeledHandLandmarks("Left", left1),
                LabeledHandLandmarks("Right", right1),
            ),
            false,
        )
        val crossedLeft = pointsAt(0.65f)
        val crossedRight = pointsAt(0.35f)

        val result = tracker.assign(
            200L,
            listOf(
                LabeledHandLandmarks("Right", crossedRight),
                LabeledHandLandmarks("Left", crossedLeft),
            ),
            false,
        )

        assertSame(crossedLeft, result.left)
        assertSame(crossedRight, result.right)
    }

    @Test
    fun `short one-hand dropout retains the surviving track identity`() {
        val tracker = HandIdentityTracker(maxTrackAgeMs = 300L)
        val left = pointsAt(0.2f)
        val right = pointsAt(0.8f)
        tracker.updatePose(0L, poseWithWrists(leftX = 0.2f, rightX = 0.8f))
        tracker.assign(
            0L,
            listOf(
                LabeledHandLandmarks("Left", left),
                LabeledHandLandmarks("Right", right),
            ),
            false,
        )
        tracker.updatePose(100L, null)
        tracker.assign(100L, emptyList(), false)
        val reappearedRight = pointsAt(0.77f)

        val result = tracker.assign(
            200L,
            listOf(LabeledHandLandmarks("Left", reappearedRight, 0.9f)),
            false,
        )

        assertNull(result.left)
        assertSame(reappearedRight, result.right)
    }

    @Test
    fun `expired pose and tracks fall back to handedness`() {
        val tracker = HandIdentityTracker(maxPoseAgeMs = 50L, maxTrackAgeMs = 50L)
        tracker.updatePose(0L, poseWithWrists(leftX = 0.2f, rightX = 0.8f))
        tracker.assign(
            0L,
            listOf(LabeledHandLandmarks("Left", pointsAt(0.2f))),
            false,
        )
        val right = pointsAt(0.25f)

        val result = tracker.assign(
            100L,
            listOf(LabeledHandLandmarks("Right", right)),
            false,
        )

        assertNull(result.left)
        assertSame(right, result.right)
    }

    private fun pointsAt(x: Float): List<NormalizedPoint> =
        List(21) { index -> NormalizedPoint(x, index / 21.0f, 0.0f) }

    private fun poseWithWrists(leftX: Float, rightX: Float): List<NormalizedPoint> =
        List(33) { index ->
            when (index) {
                15 -> NormalizedPoint(leftX, 0.5f, 0.0f)
                16 -> NormalizedPoint(rightX, 0.5f, 0.0f)
                else -> NormalizedPoint.ZERO
            }
        }
}
