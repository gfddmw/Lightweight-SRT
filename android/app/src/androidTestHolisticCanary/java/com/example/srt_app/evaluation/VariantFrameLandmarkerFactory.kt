package com.example.srt_app.evaluation

import android.content.Context
import android.os.SystemClock
import com.example.srt_app.ml.AndroidFrontEnd
import com.example.srt_app.ml.NormalizedPoint
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.holisticlandmarker.HolisticLandmarker

internal fun createVariantFrameLandmarker(
    context: Context,
    frontEnd: AndroidFrontEnd,
    handConfidence: Float,
): CslDailyFrameLandmarker? {
    require(frontEnd == AndroidFrontEnd.HOLISTIC_CANARY) {
        "holistic canary APK cannot run front end ${frontEnd.manifestName}"
    }
    return IntegratedHolisticFrameLandmarker(context, handConfidence)
}

private class IntegratedHolisticFrameLandmarker(
    context: Context,
    handConfidence: Float,
) : CslDailyFrameLandmarker {
    private val landmarker = HolisticLandmarker.createFromOptions(
        context,
        HolisticLandmarker.HolisticLandmarkerOptions.builder()
            .setBaseOptions(
                BaseOptions.builder()
                    .setDelegate(Delegate.CPU)
                    .setModelAssetPath(HOLISTIC_TASK)
                    .build(),
            )
            .setRunningMode(RunningMode.VIDEO)
            .setMinFaceDetectionConfidence(AUXILIARY_CONFIDENCE)
            .setMinFacePresenceConfidence(AUXILIARY_CONFIDENCE)
            .setMinPoseDetectionConfidence(AUXILIARY_CONFIDENCE)
            .setMinPosePresenceConfidence(AUXILIARY_CONFIDENCE)
            .setMinHandLandmarksConfidence(handConfidence)
            .setOutputFaceBlendshapes(false)
            .setOutputPoseSegmentationMasks(false)
            .build(),
    )

    override fun detect(
        image: MPImage,
        imageProcessingOptions: ImageProcessingOptions,
        timestampMs: Long,
    ): FrameLandmarkerResult {
        val startedAt = SystemClock.elapsedRealtimeNanos()
        val result = landmarker.detectForVideo(
            image,
            imageProcessingOptions,
            timestampMs,
        )
        val elapsedNs = SystemClock.elapsedRealtimeNanos() - startedAt
        return FrameLandmarkerResult(
            pose = result.poseLandmarks().toPointsOrNull(),
            face = result.faceLandmarks().toPointsOrNull(),
            leftHand = result.leftHandLandmarks().toPointsOrNull(),
            rightHand = result.rightHandLandmarks().toPointsOrNull(),
            elapsedNs = elapsedNs,
        )
    }

    override fun close() {
        landmarker.close()
    }

    private fun List<NormalizedLandmark>.toPointsOrNull(): List<NormalizedPoint>? =
        takeIf(List<NormalizedLandmark>::isNotEmpty)?.map {
            NormalizedPoint(it.x(), it.y(), it.z())
        }

    private companion object {
        const val HOLISTIC_TASK = "holistic_landmarker.task"
        const val AUXILIARY_CONFIDENCE = 0.5f
    }
}
