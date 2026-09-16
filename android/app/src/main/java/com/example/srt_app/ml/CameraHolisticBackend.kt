package com.example.srt_app.ml

import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions

internal data class CameraHolisticResult(
    val timestampMs: Long,
    val pose: List<NormalizedPoint>?,
    val face: List<NormalizedPoint>?,
    val leftHand: List<NormalizedPoint>?,
    val rightHand: List<NormalizedPoint>?,
)

internal interface CameraHolisticBackend {
    fun detectAsync(
        image: MPImage,
        imageProcessingOptions: ImageProcessingOptions,
        timestampMs: Long,
    )

    fun close()
}
