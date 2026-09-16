package com.example.srt_app.ml

internal data class LabeledHandLandmarks(
    val label: String,
    val points: List<NormalizedPoint>,
    val handednessScore: Float = 0.0f,
)

internal data class AssignedSignerHands(
    val left: List<NormalizedPoint>?,
    val right: List<NormalizedPoint>?,
    val conflictResolved: Boolean,
) {
    val detectedHandCount: Int
        get() = listOfNotNull(left, right).size
}

internal fun assignSignerHands(
    candidates: List<LabeledHandLandmarks>,
    inputMirrored: Boolean,
): AssignedSignerHands {
    require(candidates.size <= 2) { "at most two hand candidates are supported" }
    if (candidates.isEmpty()) return AssignedSignerHands(null, null, false)

    val assignments = candidates.map { candidate ->
        signerHand(candidate.label, inputMirrored) to candidate.points
    }
    if (assignments.size == 1) {
        val (hand, points) = assignments.single()
        return if (hand == SignerHand.LEFT) {
            AssignedSignerHands(points, null, false)
        } else {
            AssignedSignerHands(null, points, false)
        }
    }

    val first = assignments[0]
    val second = assignments[1]
    if (first.first != second.first) {
        return AssignedSignerHands(
            left = assignments.first { it.first == SignerHand.LEFT }.second,
            right = assignments.first { it.first == SignerHand.RIGHT }.second,
            conflictResolved = false,
        )
    }

    val orderedByX = candidates.sortedBy { candidate ->
        candidate.points.map(NormalizedPoint::x).average()
    }
    val imageLeft = orderedByX[0].points
    val imageRight = orderedByX[1].points
    return if (inputMirrored) {
        AssignedSignerHands(left = imageLeft, right = imageRight, conflictResolved = true)
    } else {
        AssignedSignerHands(left = imageRight, right = imageLeft, conflictResolved = true)
    }
}
