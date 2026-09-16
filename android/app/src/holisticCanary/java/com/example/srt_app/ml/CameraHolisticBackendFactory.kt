package com.example.srt_app.ml

import android.content.Context
import com.example.srt_app.camera.CameraLandmarkerDelegate
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.holisticlandmarker.HolisticLandmarker

internal object CameraHolisticBackendFactory {
    const val frontEndName = "holistic_canary"

    fun create(
        context: Context,
        handConfidence: Float,
        delegate: CameraLandmarkerDelegate,
        resultListener: (CameraHolisticResult, MPImage) -> Unit,
        errorListener: (RuntimeException) -> Unit,
    ): CameraHolisticBackend {
        val task = HolisticLandmarker.createFromOptions(
            context,
            HolisticLandmarker.HolisticLandmarkerOptions.builder()
                .setBaseOptions(
                    BaseOptions.builder()
                        .setDelegate(
                            when (delegate) {
                                CameraLandmarkerDelegate.CPU -> Delegate.CPU
                                CameraLandmarkerDelegate.GPU -> Delegate.GPU
                            },
                        )
                        .setModelAssetPath(HOLISTIC_TASK)
                        .build(),
                )
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setMinFaceDetectionConfidence(AUXILIARY_CONFIDENCE)
                .setMinFacePresenceConfidence(AUXILIARY_CONFIDENCE)
                .setMinPoseDetectionConfidence(AUXILIARY_CONFIDENCE)
                .setMinPosePresenceConfidence(AUXILIARY_CONFIDENCE)
                .setMinHandLandmarksConfidence(handConfidence)
                .setOutputFaceBlendshapes(false)
                .setOutputPoseSegmentationMasks(false)
                .setResultListener { result, input ->
                    resultListener(
                        CameraHolisticResult(
                            timestampMs = result.timestampMs(),
                            pose = result.poseLandmarks().toPointsOrNull(),
                            face = result.faceLandmarks().toPointsOrNull(),
                            leftHand = result.leftHandLandmarks().toPointsOrNull(),
                            rightHand = result.rightHandLandmarks().toPointsOrNull(),
                        ),
                        input,
                    )
                }
                .setErrorListener(errorListener)
                .build(),
        )
        return IntegratedCameraHolisticBackend(task)
    }

    private fun List<NormalizedLandmark>.toPointsOrNull(): List<NormalizedPoint>? =
        takeIf { it.isNotEmpty() }?.map { landmark ->
            NormalizedPoint(landmark.x(), landmark.y(), landmark.z())
        }

    private const val HOLISTIC_TASK = "holistic_landmarker.task"
    private const val AUXILIARY_CONFIDENCE = 0.5f
}

private class IntegratedCameraHolisticBackend(
    private val task: HolisticLandmarker,
) : CameraHolisticBackend {
    override fun detectAsync(
        image: MPImage,
        imageProcessingOptions: ImageProcessingOptions,
        timestampMs: Long,
    ) {
        task.detectAsync(image, imageProcessingOptions, timestampMs)
    }

    override fun close() {
        task.close()
    }
}
