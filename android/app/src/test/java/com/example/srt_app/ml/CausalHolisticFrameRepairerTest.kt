package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CausalHolisticFrameRepairerTest {
    @Test
    fun `missing holistic parts are held independently within their age limits`() {
        val repairer = CausalHolisticFrameRepairer(
            handHoldMs = 800L,
            auxiliaryHoldMs = 500L,
        )
        val first = emptyFrame().apply {
            setPoint(0, 1.0f)
            setPoint(9, 2.0f)
            setPoint(51, 3.0f)
        }
        val second = emptyFrame().apply { setPoint(30, 4.0f) }

        repairer.repair(0L, HolisticFrame(first, hasHands = true))
        val atFourHundred = repairer.repair(
            400L,
            HolisticFrame(second, hasHands = true),
        )
        val atSixHundred = repairer.repair(
            600L,
            HolisticFrame(emptyFrame(), hasHands = false),
        )

        assertEquals(1.0f, atFourHundred.frame.joints.x(0), 0.0001f)
        assertEquals(2.0f, atFourHundred.frame.joints.x(9), 0.0001f)
        assertEquals(4.0f, atFourHundred.frame.joints.x(30), 0.0001f)
        assertEquals(3.0f, atFourHundred.frame.joints.x(51), 0.0001f)
        assertEquals(0.0f, atSixHundred.frame.joints.x(0), 0.0001f)
        assertEquals(0.0f, atSixHundred.frame.joints.x(51), 0.0001f)
        assertEquals(2.0f, atSixHundred.frame.joints.x(9), 0.0001f)
        assertEquals(4.0f, atSixHundred.frame.joints.x(30), 0.0001f)
        assertTrue(atSixHundred.frame.hasHands)
        assertFalse(atSixHundred.observedHands)
    }

    @Test
    fun `transient hand loss remains usable and expires after hold window`() {
        val repairer = CausalHolisticFrameRepairer(handHoldMs = 800L)
        val hands = emptyFrame().apply { setPoint(9, 0.4f, 0.5f, 0.1f) }
        repairer.repair(0L, HolisticFrame(hands, hasHands = true))

        val transient = repairer.repair(
            500L,
            HolisticFrame(emptyFrame(), hasHands = false),
        )
        val expired = repairer.repair(
            801L,
            HolisticFrame(emptyFrame(), hasHands = false),
        )

        assertTrue(transient.frame.hasHands)
        assertEquals(NormalizedPoint(0.4f, 0.5f, 0.1f), transient.wrist)
        assertFalse(expired.frame.hasHands)
        assertEquals(null, expired.wrist)
    }

    @Test
    fun `reset prevents landmarks leaking into the next sentence`() {
        val repairer = CausalHolisticFrameRepairer()
        val hands = emptyFrame().apply { setPoint(9, 0.4f) }
        repairer.repair(0L, HolisticFrame(hands, hasHands = true))

        repairer.reset()
        val next = repairer.repair(10L, HolisticFrame(emptyFrame(), hasHands = false))

        assertFalse(next.frame.hasHands)
        assertEquals(0.0f, next.frame.joints.x(9), 0.0001f)
    }

    private fun emptyFrame() = FloatArray(CSL_DAILY_POINT_COUNT * 3)

    private fun FloatArray.setPoint(
        node: Int,
        x: Float,
        y: Float = 0.0f,
        z: Float = 0.0f,
    ) {
        this[node * 3] = x
        this[node * 3 + 1] = y
        this[node * 3 + 2] = z
    }

    private fun FloatArray.x(node: Int): Float = this[node * 3]
}
