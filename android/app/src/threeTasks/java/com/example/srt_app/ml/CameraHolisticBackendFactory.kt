package com.example.srt_app.ml

import android.content.Context
import com.example.srt_app.camera.CameraLandmarkerDelegate
import com.google.mediapipe.framework.image.MPImage

internal object CameraHolisticBackendFactory {
    const val frontEndName = "three_tasks"

    @Suppress("UNUSED_PARAMETER")
    fun create(
        context: Context,
        handConfidence: Float,
        delegate: CameraLandmarkerDelegate,
        resultListener: (CameraHolisticResult, MPImage) -> Unit,
        errorListener: (RuntimeException) -> Unit,
    ): CameraHolisticBackend? = null
}
