package com.example.srt_app.ml

import kotlin.math.hypot

/** Assigns anatomical hand identity using pose first, then causal wrist trajectories. */
internal class HandIdentityTracker(
    private val maxPoseAgeMs: Long = DEFAULT_MAX_POSE_AGE_MS,
    private val maxTrackAgeMs: Long = DEFAULT_MAX_TRACK_AGE_MS,
    private val maxWristSpeedPerSecond: Float = DEFAULT_MAX_WRIST_SPEED_PER_SECOND,
) {
    private data class TimedPose(
        val timestampMs: Long,
        val points: List<NormalizedPoint>?,
    )

    private data class TimedPoint(
        val timestampMs: Long,
        val point: NormalizedPoint,
    )

    private data class Track(
        val previous: TimedPoint?,
        val current: TimedPoint,
    )

    private var pose: TimedPose? = null
    private var leftTrack: Track? = null
    private var rightTrack: Track? = null

    fun updatePose(timestampMs: Long, points: List<NormalizedPoint>?) {
        require(timestampMs >= 0L) { "pose timestamp must be non-negative" }
        if (timestampMs >= (pose?.timestampMs ?: Long.MIN_VALUE)) {
            pose = TimedPose(timestampMs, points)
        }
    }

    fun assign(
        timestampMs: Long,
        candidates: List<LabeledHandLandmarks>,
        inputMirrored: Boolean,
    ): AssignedSignerHands {
        require(timestampMs >= 0L) { "hand timestamp must be non-negative" }
        require(candidates.size <= 2) { "at most two hand candidates are supported" }
        expireTracks(timestampMs)
        if (candidates.isEmpty()) return AssignedSignerHands(null, null, false)

        val poseReferences = poseReferences(timestampMs)
        val assigned = when {
            poseReferences.isNotEmpty() -> assignToReferences(
                timestampMs,
                candidates,
                poseReferences,
                inputMirrored,
                enforceSpeedGuard = false,
            )
            trackReferences(timestampMs).isNotEmpty() -> assignToReferences(
                timestampMs,
                candidates,
                trackReferences(timestampMs),
                inputMirrored,
                enforceSpeedGuard = true,
            )
            else -> assignSignerHands(candidates, inputMirrored)
        }
        updateTracks(timestampMs, assigned)
        return assigned
    }

    fun reset() {
        pose = null
        leftTrack = null
        rightTrack = null
    }

    private fun poseReferences(timestampMs: Long): Map<SignerHand, NormalizedPoint> {
        val latest = pose ?: return emptyMap()
        if (timestampMs - latest.timestampMs !in 0..maxPoseAgeMs) return emptyMap()
        val points = latest.points ?: return emptyMap()
        return buildMap {
            points.getOrNull(POSE_LEFT_WRIST)?.takeUnless { it == NormalizedPoint.ZERO }
                ?.let { put(SignerHand.LEFT, it) }
            points.getOrNull(POSE_RIGHT_WRIST)?.takeUnless { it == NormalizedPoint.ZERO }
                ?.let { put(SignerHand.RIGHT, it) }
        }
    }

    private fun trackReferences(timestampMs: Long): Map<SignerHand, NormalizedPoint> =
        buildMap {
            predicted(leftTrack, timestampMs)?.let { put(SignerHand.LEFT, it) }
            predicted(rightTrack, timestampMs)?.let { put(SignerHand.RIGHT, it) }
        }

    private fun predicted(track: Track?, timestampMs: Long): NormalizedPoint? {
        track ?: return null
        val ageMs = timestampMs - track.current.timestampMs
        if (ageMs !in 0..maxTrackAgeMs) return null
        val previous = track.previous ?: return track.current.point
        val observedDeltaMs = track.current.timestampMs - previous.timestampMs
        if (observedDeltaMs <= 0L) return track.current.point
        val scale = ageMs.toFloat() / observedDeltaMs.toFloat()
        return NormalizedPoint(
            x = track.current.point.x + (track.current.point.x - previous.point.x) * scale,
            y = track.current.point.y + (track.current.point.y - previous.point.y) * scale,
            z = track.current.point.z + (track.current.point.z - previous.point.z) * scale,
        )
    }

    private fun assignToReferences(
        timestampMs: Long,
        candidates: List<LabeledHandLandmarks>,
        references: Map<SignerHand, NormalizedPoint>,
        inputMirrored: Boolean,
        enforceSpeedGuard: Boolean,
    ): AssignedSignerHands {
        fun cost(index: Int, hand: SignerHand): Float {
            val reference = references[hand] ?: return Float.POSITIVE_INFINITY
            val wrist = candidates[index].points.firstOrNull()
                ?: return Float.POSITIVE_INFINITY
            if (enforceSpeedGuard && !withinSpeedGuard(hand, wrist, timestampMs)) {
                return Float.POSITIVE_INFINITY
            }
            val labelPenalty = if (
                signerHand(candidates[index].label, inputMirrored) == hand
            ) {
                0.0f
            } else {
                HANDEDNESS_TIE_BREAK_WEIGHT * candidates[index].handednessScore.coerceIn(0.0f, 1.0f)
            }
            return distance(wrist, reference) + labelPenalty
        }

        val indices = candidates.indices
        val chosen = if (candidates.size == 1) {
            val index = indices.single()
            val options = SignerHand.entries
                .map { hand -> hand to cost(index, hand) }
                .filter { (_, value) -> value.isFinite() }
            options.minByOrNull { it.second }?.first?.let { hand ->
                if (hand == SignerHand.LEFT) index to null else null to index
            }
        } else {
            val direct = cost(0, SignerHand.LEFT) + cost(1, SignerHand.RIGHT)
            val crossed = cost(1, SignerHand.LEFT) + cost(0, SignerHand.RIGHT)
            when {
                direct.isFinite() && direct <= crossed -> 0 to 1
                crossed.isFinite() -> 1 to 0
                else -> null
            }
        }
        if (chosen == null) return assignSignerHands(candidates, inputMirrored)

        val left = chosen.first?.let { candidates[it].points }
        val right = chosen.second?.let { candidates[it].points }
        val conflictsWithLabels = listOfNotNull(
            chosen.first?.let { signerHand(candidates[it].label, inputMirrored) != SignerHand.LEFT },
            chosen.second?.let { signerHand(candidates[it].label, inputMirrored) != SignerHand.RIGHT },
        ).any { it }
        return AssignedSignerHands(left, right, conflictsWithLabels)
    }

    private fun withinSpeedGuard(
        hand: SignerHand,
        candidate: NormalizedPoint,
        timestampMs: Long,
    ): Boolean {
        val track = if (hand == SignerHand.LEFT) leftTrack else rightTrack
        track ?: return true
        val elapsedMs = timestampMs - track.current.timestampMs
        if (elapsedMs <= 0L) return true
        val speed = distance(candidate, track.current.point) * 1_000.0f / elapsedMs
        return speed <= maxWristSpeedPerSecond
    }

    private fun updateTracks(timestampMs: Long, assigned: AssignedSignerHands) {
        assigned.left?.firstOrNull()?.let { point ->
            leftTrack = Track(leftTrack?.current, TimedPoint(timestampMs, point))
        }
        assigned.right?.firstOrNull()?.let { point ->
            rightTrack = Track(rightTrack?.current, TimedPoint(timestampMs, point))
        }
    }

    private fun expireTracks(timestampMs: Long) {
        if (leftTrack?.let { timestampMs - it.current.timestampMs > maxTrackAgeMs } == true) {
            leftTrack = null
        }
        if (rightTrack?.let { timestampMs - it.current.timestampMs > maxTrackAgeMs } == true) {
            rightTrack = null
        }
    }

    private fun distance(left: NormalizedPoint, right: NormalizedPoint): Float =
        hypot(left.x - right.x, left.y - right.y)

    private companion object {
        const val POSE_LEFT_WRIST = 15
        const val POSE_RIGHT_WRIST = 16
        const val DEFAULT_MAX_POSE_AGE_MS = 250L
        const val DEFAULT_MAX_TRACK_AGE_MS = 400L
        const val DEFAULT_MAX_WRIST_SPEED_PER_SECOND = 5.0f
        const val HANDEDNESS_TIE_BREAK_WEIGHT = 0.02f
    }
}
