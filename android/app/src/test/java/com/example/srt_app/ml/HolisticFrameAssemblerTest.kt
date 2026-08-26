package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Test

class HolisticFrameAssemblerTest {
    private val assembler = HolisticFrameAssembler()

    @Test
    fun `assembler uses body hands and face in training order`() {
        val pose = points(33, 100.0f)
        val leftHand = points(21, 200.0f)
        val rightHand = points(21, 300.0f)
        val face = points(478, 400.0f)

        val frame = assembler.assemble(pose, leftHand, rightHand, face)

        assertEquals(77 * 3, frame.joints.size)
        assertPointEquals(pose[0], frame.joints, 0)
        assertPointEquals(pose[11], frame.joints, 1)
        assertPointEquals(leftHand[0], frame.joints, 9)
        assertPointEquals(rightHand[0], frame.joints, 30)
        assertPointEquals(face[10], frame.joints, 51)
        assertPointEquals(face[152], frame.joints, 76)
        assertEquals(true, frame.hasHands)
    }

    @Test
    fun `missing optional parts are zero filled without changing layout`() {
        val rightHand = points(21, 300.0f)

        val frame = assembler.assemble(null, null, rightHand, null)

        assertPointEquals(NormalizedPoint.ZERO, frame.joints, 0)
        assertPointEquals(NormalizedPoint.ZERO, frame.joints, 9)
        assertPointEquals(rightHand[0], frame.joints, 30)
        assertPointEquals(NormalizedPoint.ZERO, frame.joints, 76)
        assertEquals(true, frame.hasHands)
    }

    private fun points(count: Int, offset: Float): List<NormalizedPoint> {
        return List(count) { index ->
            NormalizedPoint(offset + index, offset + index + 0.1f, offset + index + 0.2f)
        }
    }

    private fun assertPointEquals(expected: NormalizedPoint, frame: FloatArray, node: Int) {
        val offset = node * 3
        assertEquals(expected.x, frame[offset], 0.0001f)
        assertEquals(expected.y, frame[offset + 1], 0.0001f)
        assertEquals(expected.z, frame[offset + 2], 0.0001f)
    }
}
