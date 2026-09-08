package com.example.srt_app.ml

internal data class CausalHolisticRepair(
    val frame: HolisticFrame,
    val wrist: NormalizedPoint?,
    val observedHands: Boolean,
)

/** Forward-fills short per-part MediaPipe dropouts without using future frames. */
internal class CausalHolisticFrameRepairer(
    private val handHoldMs: Long = 800L,
    private val auxiliaryHoldMs: Long = 500L,
) {
    private data class TimedPart(val timestampMs: Long, val values: FloatArray)

    private val cachedParts = arrayOfNulls<TimedPart>(PART_RANGES.size)
    private var lastTimestampMs: Long? = null

    init {
        require(handHoldMs >= 0L)
        require(auxiliaryHoldMs >= 0L)
    }

    @Synchronized
    fun repair(timestampMs: Long, frame: HolisticFrame): CausalHolisticRepair {
        require(frame.joints.size == CSL_DAILY_POINT_COUNT * CHANNEL_COUNT)
        if (lastTimestampMs?.let { timestampMs < it } == true) reset()
        lastTimestampMs = timestampMs

        val output = frame.joints.copyOf()
        val available = BooleanArray(PART_RANGES.size)
        PART_RANGES.forEachIndexed { partIndex, part ->
            if (hasValues(frame.joints, part)) {
                cachedParts[partIndex] = TimedPart(
                    timestampMs,
                    copyPart(frame.joints, part),
                )
                available[partIndex] = true
            } else {
                val cached = cachedParts[partIndex]
                val holdMs = if (partIndex in HAND_PART_INDICES) {
                    handHoldMs
                } else {
                    auxiliaryHoldMs
                }
                if (cached != null && timestampMs - cached.timestampMs <= holdMs) {
                    pastePart(cached.values, output, part)
                    available[partIndex] = true
                } else {
                    cachedParts[partIndex] = null
                    clearPart(output, part)
                }
            }
        }

        val hasLeftHand = available[LEFT_HAND_PART_INDEX]
        val hasRightHand = available[RIGHT_HAND_PART_INDEX]
        val wristNode = when {
            hasLeftHand -> LEFT_HAND_WRIST_NODE
            hasRightHand -> RIGHT_HAND_WRIST_NODE
            else -> null
        }
        return CausalHolisticRepair(
            frame = HolisticFrame(output, hasLeftHand || hasRightHand),
            wrist = wristNode?.let { output.point(it) },
            observedHands = frame.hasHands,
        )
    }

    @Synchronized
    fun reset() {
        cachedParts.fill(null)
        lastTimestampMs = null
    }

    private fun hasValues(values: FloatArray, part: IntRange): Boolean {
        return part.any { node ->
            val offset = node * CHANNEL_COUNT
            values[offset] != 0.0f ||
                values[offset + 1] != 0.0f ||
                values[offset + 2] != 0.0f
        }
    }

    private fun copyPart(values: FloatArray, part: IntRange): FloatArray {
        val output = FloatArray(part.count() * CHANNEL_COUNT)
        var destination = 0
        for (node in part) {
            val source = node * CHANNEL_COUNT
            repeat(CHANNEL_COUNT) { channel ->
                output[destination++] = values[source + channel]
            }
        }
        return output
    }

    private fun pastePart(partValues: FloatArray, output: FloatArray, part: IntRange) {
        var source = 0
        for (node in part) {
            val destination = node * CHANNEL_COUNT
            repeat(CHANNEL_COUNT) { channel ->
                output[destination + channel] = partValues[source++]
            }
        }
    }

    private fun clearPart(output: FloatArray, part: IntRange) {
        for (node in part) {
            val offset = node * CHANNEL_COUNT
            repeat(CHANNEL_COUNT) { channel -> output[offset + channel] = 0.0f }
        }
    }

    private fun FloatArray.point(node: Int): NormalizedPoint {
        val offset = node * CHANNEL_COUNT
        return NormalizedPoint(this[offset], this[offset + 1], this[offset + 2])
    }

    private companion object {
        const val CHANNEL_COUNT = 3
        const val LEFT_HAND_PART_INDEX = 1
        const val RIGHT_HAND_PART_INDEX = 2
        const val LEFT_HAND_WRIST_NODE = 9
        const val RIGHT_HAND_WRIST_NODE = 30
        val HAND_PART_INDICES = LEFT_HAND_PART_INDEX..RIGHT_HAND_PART_INDEX
        val PART_RANGES = arrayOf(
            0 until 9,
            9 until 30,
            30 until 51,
            51 until 77,
        )
    }
}
