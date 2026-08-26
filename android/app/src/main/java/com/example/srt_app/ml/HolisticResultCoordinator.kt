package com.example.srt_app.ml

internal data class CoordinatedHolisticFrame(
    val frame: HolisticFrame,
    val poseTimestampMs: Long?,
    val faceTimestampMs: Long?,
)

internal class HolisticResultCoordinator(
    private val assembler: HolisticFrameAssembler = HolisticFrameAssembler(),
) {
    private data class TimedLandmarks(
        val timestampMs: Long,
        val points: List<NormalizedPoint>?,
    )

    private var pose: TimedLandmarks? = null
    private var face: TimedLandmarks? = null
    private var discardAuxiliaryThroughTimestampMs = Long.MIN_VALUE

    @Synchronized
    fun updatePose(timestampMs: Long, points: List<NormalizedPoint>?) {
        if (timestampMs <= discardAuxiliaryThroughTimestampMs) return
        if (timestampMs >= (pose?.timestampMs ?: Long.MIN_VALUE)) {
            pose = TimedLandmarks(timestampMs, points)
        }
    }

    @Synchronized
    fun updateFace(timestampMs: Long, points: List<NormalizedPoint>?) {
        if (timestampMs <= discardAuxiliaryThroughTimestampMs) return
        if (timestampMs >= (face?.timestampMs ?: Long.MIN_VALUE)) {
            face = TimedLandmarks(timestampMs, points)
        }
    }

    @Synchronized
    fun assemble(
        timestampMs: Long,
        leftHand: List<NormalizedPoint>?,
        rightHand: List<NormalizedPoint>?,
    ): CoordinatedHolisticFrame {
        val hasHands = !leftHand.isNullOrEmpty() || !rightHand.isNullOrEmpty()
        if (!hasHands) {
            pose = null
            face = null
            discardAuxiliaryThroughTimestampMs = timestampMs
            return CoordinatedHolisticFrame(
                frame = assembler.assemble(null, null, null, null),
                poseTimestampMs = null,
                faceTimestampMs = null,
            )
        }
        val matchingPose = pose?.takeIf { it.timestampMs <= timestampMs }
        val matchingFace = face?.takeIf { it.timestampMs <= timestampMs }
        return CoordinatedHolisticFrame(
            frame = assembler.assemble(
                pose = matchingPose?.points,
                leftHand = leftHand,
                rightHand = rightHand,
                face = matchingFace?.points,
            ),
            poseTimestampMs = matchingPose?.timestampMs,
            faceTimestampMs = matchingFace?.timestampMs,
        )
    }

    @Synchronized
    fun reset() {
        pose = null
        face = null
        discardAuxiliaryThroughTimestampMs = Long.MIN_VALUE
    }
}
