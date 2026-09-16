package com.example.srt_app.evaluation

import com.example.srt_app.ml.NormalizedPoint
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import java.io.Closeable

internal data class FrameLandmarkerResult(
    val pose: List<NormalizedPoint>?,
    val face: List<NormalizedPoint>?,
    val leftHand: List<NormalizedPoint>?,
    val rightHand: List<NormalizedPoint>?,
    val elapsedNs: Long,
)

internal interface CslDailyFrameLandmarker : Closeable {
    fun detect(
        image: MPImage,
        imageProcessingOptions: ImageProcessingOptions,
        timestampMs: Long,
    ): FrameLandmarkerResult
}
