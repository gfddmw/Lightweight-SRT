package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Test

class LiveFramingAdvisorTest {
    private fun jointsWith(
        leftShoulder: Pair<Float, Float>? = 0.65f to 0.55f,
        rightShoulder: Pair<Float, Float>? = 0.35f to 0.55f,
        leftWrist: Pair<Float, Float>? = 0.58f to 0.62f,
        rightWrist: Pair<Float, Float>? = 0.42f to 0.62f,
    ): FloatArray {
        val joints = FloatArray(CSL_DAILY_POINT_COUNT * 3)
        leftShoulder?.let { (x, y) ->
            joints[1 * 3] = x
            joints[1 * 3 + 1] = y
        }
        rightShoulder?.let { (x, y) ->
            joints[2 * 3] = x
            joints[2 * 3 + 1] = y
        }
        leftWrist?.let { (x, y) ->
            joints[9 * 3] = x
            joints[9 * 3 + 1] = y
        }
        rightWrist?.let { (x, y) ->
            joints[30 * 3] = x
            joints[30 * 3 + 1] = y
        }
        return joints
    }

    @Test
    fun `ideal centered upper-body framing returns GOOD`() {
        val advisor = LiveFramingAdvisor(enterFrames = 1, exitFrames = 1)
        val joints = jointsWith()
        assertEquals(
            LiveFramingHint.GOOD,
            advisor.evaluateFrame(joints, hasHands = true, uprightAspectRatio = 0.75f),
        )
    }

    @Test
    fun `missing shoulders while signing prompts SHOW_SHOULDERS`() {
        val advisor = LiveFramingAdvisor(enterFrames = 1, exitFrames = 1)
        val joints = jointsWith(leftShoulder = null, rightShoulder = null)
        assertEquals(
            LiveFramingHint.SHOW_SHOULDERS,
            advisor.evaluateFrame(joints, hasHands = true, uprightAspectRatio = 0.75f),
        )
        // Idle empty scene stays quiet
        assertEquals(
            LiveFramingHint.GOOD,
            advisor.evaluateFrame(joints, hasHands = false, uprightAspectRatio = 0.75f),
        )
    }

    @Test
    fun `detects too close, too far, and off-center torso`() {
        val advisor = LiveFramingAdvisor(enterFrames = 1, exitFrames = 1)
        val tooClose = jointsWith(leftShoulder = 0.78f to 0.55f, rightShoulder = 0.22f to 0.55f)
        assertEquals(
            LiveFramingHint.TOO_CLOSE,
            advisor.evaluateFrame(tooClose, hasHands = true, uprightAspectRatio = 0.75f),
        )

        val tooFar = jointsWith(leftShoulder = 0.55f to 0.55f, rightShoulder = 0.45f to 0.55f)
        assertEquals(
            LiveFramingHint.TOO_FAR,
            advisor.evaluateFrame(tooFar, hasHands = true, uprightAspectRatio = 0.75f),
        )

        val offCenter = jointsWith(leftShoulder = 0.90f to 0.55f, rightShoulder = 0.65f to 0.55f)
        assertEquals(
            LiveFramingHint.CENTER_TORSO,
            advisor.evaluateFrame(offCenter, hasHands = true, uprightAspectRatio = 0.75f),
        )
    }

    @Test
    fun `detects hands near visible portrait aspect boundary`() {
        val advisor = LiveFramingAdvisor(enterFrames = 1, exitFrames = 1)
        // Portrait 3:4 -> visible X range is [0.125, 0.875]; x=0.14 is within 4% edge margin (0.125 + 0.03 = 0.155)
        val nearLeftEdge = jointsWith(leftWrist = 0.14f to 0.60f)
        assertEquals(
            LiveFramingHint.HANDS_NEAR_EDGE,
            advisor.evaluateFrame(nearLeftEdge, hasHands = true, uprightAspectRatio = 0.75f),
        )
    }

    @Test
    fun `hysteresis requires sustained bad frames to enter and sustained good frames to clear`() {
        val advisor = LiveFramingAdvisor(enterFrames = 3, exitFrames = 2)
        val good = jointsWith()
        val tooClose = jointsWith(leftShoulder = 0.78f to 0.55f, rightShoulder = 0.22f to 0.55f)

        assertEquals(LiveFramingHint.GOOD, advisor.update(tooClose, hasHands = true, uprightAspectRatio = 0.75f))
        assertEquals(LiveFramingHint.GOOD, advisor.update(tooClose, hasHands = true, uprightAspectRatio = 0.75f))
        assertEquals(LiveFramingHint.TOO_CLOSE, advisor.update(tooClose, hasHands = true, uprightAspectRatio = 0.75f))

        // Single good frame does not clear immediately
        assertEquals(LiveFramingHint.TOO_CLOSE, advisor.update(good, hasHands = true, uprightAspectRatio = 0.75f))
        assertEquals(LiveFramingHint.GOOD, advisor.update(good, hasHands = true, uprightAspectRatio = 0.75f))

        // Reset restores GOOD immediately
        repeat(3) { advisor.update(tooClose, hasHands = true, uprightAspectRatio = 0.75f) }
        assertEquals(LiveFramingHint.TOO_CLOSE, advisor.activeHint)
        advisor.reset()
        assertEquals(LiveFramingHint.GOOD, advisor.activeHint)
    }
}
