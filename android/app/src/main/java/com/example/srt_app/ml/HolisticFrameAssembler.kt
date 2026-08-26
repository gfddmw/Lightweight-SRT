package com.example.srt_app.ml

data class NormalizedPoint(
    val x: Float,
    val y: Float,
    val z: Float,
) {
    companion object {
        val ZERO = NormalizedPoint(0.0f, 0.0f, 0.0f)
    }
}

data class HolisticFrame(
    val joints: FloatArray,
    val hasHands: Boolean,
)

internal class HolisticFrameAssembler {
    fun assemble(
        pose: List<NormalizedPoint>?,
        leftHand: List<NormalizedPoint>?,
        rightHand: List<NormalizedPoint>?,
        face: List<NormalizedPoint>?,
    ): HolisticFrame {
        val output = FloatArray(CSL_DAILY_POINT_COUNT * 3)
        var node = 0
        for (index in BODY_INDICES) writePoint(output, node++, pose.pointOrZero(index))
        for (index in 0 until HAND_POINT_COUNT) {
            writePoint(output, node++, leftHand.pointOrZero(index))
        }
        for (index in 0 until HAND_POINT_COUNT) {
            writePoint(output, node++, rightHand.pointOrZero(index))
        }
        for (index in FACE_INDICES) writePoint(output, node++, face.pointOrZero(index))
        check(node == CSL_DAILY_POINT_COUNT)
        return HolisticFrame(
            joints = output,
            hasHands = !leftHand.isNullOrEmpty() || !rightHand.isNullOrEmpty(),
        )
    }

    private fun writePoint(output: FloatArray, node: Int, point: NormalizedPoint) {
        val offset = node * 3
        output[offset] = point.x
        output[offset + 1] = point.y
        output[offset + 2] = point.z
    }

    private fun List<NormalizedPoint>?.pointOrZero(index: Int): NormalizedPoint {
        return this?.getOrNull(index) ?: NormalizedPoint.ZERO
    }

    internal companion object {
        const val HAND_POINT_COUNT = 21
        val BODY_INDICES = intArrayOf(0, 11, 12, 13, 14, 15, 16, 23, 24)
        val FACE_INDICES = intArrayOf(
            10, 70, 63, 105, 336, 296, 334, 33, 159, 133, 362, 386, 263,
            1, 2, 98, 327, 61, 13, 291, 14, 78, 308, 234, 454, 152,
        )
    }
}
