package com.example.srt_app.ml

internal data class HolisticTaskDecision(
    val frameIndex: Long,
    val runHands: Boolean,
    val runPose: Boolean,
    val runFace: Boolean,
)

internal class HolisticTaskSchedule(
    private val poseInterval: Int = 3,
    private val faceInterval: Int = 5,
) {
    private var frameIndex = 0L

    init {
        require(poseInterval > 0)
        require(faceInterval > 0)
    }

    @Synchronized
    fun next(forceAuxiliary: Boolean = false): HolisticTaskDecision {
        val current = frameIndex++
        return HolisticTaskDecision(
            frameIndex = current,
            runHands = true,
            runPose = forceAuxiliary || current % poseInterval == 0L,
            runFace = forceAuxiliary || current % faceInterval == 0L,
        )
    }

    @Synchronized
    fun reset() {
        frameIndex = 0L
    }
}
