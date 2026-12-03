package com.example.srt_app.camera

enum class CameraLandmarkerDelegate(val launchName: String) {
    CPU("cpu"),
    GPU("gpu");

    companion object {
        fun fromLaunchName(value: String?): CameraLandmarkerDelegate {
            val normalized = value?.trim()?.lowercase().orEmpty()
            if (normalized.isEmpty()) return GPU
            return entries.firstOrNull { it.launchName == normalized }
                ?: throw IllegalArgumentException(
                    "camera delegate must be one of ${entries.map { it.launchName }}",
                )
        }
    }
}

enum class CameraInputFormat(val launchName: String) {
    RGBA("rgba"),
    YUV("yuv");

    companion object {
        fun fromLaunchName(value: String?): CameraInputFormat {
            val normalized = value?.trim()?.lowercase().orEmpty()
            if (normalized.isEmpty()) return RGBA
            return entries.firstOrNull { it.launchName == normalized }
                ?: throw IllegalArgumentException(
                    "camera input format must be one of ${entries.map { it.launchName }}",
                )
        }
    }
}

internal data class CameraCanaryConfig(
    val activeFramesPerSecond: Double,
    val idleFramesPerSecond: Double = DEFAULT_IDLE_FRAMES_PER_SECOND,
    val forceActive: Boolean = false,
    val delegate: CameraLandmarkerDelegate = CameraLandmarkerDelegate.GPU,
    val includeImageCapture: Boolean = false,
    val forceCamera30Fps: Boolean = false,
    val inputFormat: CameraInputFormat = CameraInputFormat.RGBA,
    val handDetectionConfidenceOverride: Float? = null,
    val enableLiveTrace: Boolean = false,
) {
    companion object {
        const val DEFAULT_ACTIVE_FRAMES_PER_SECOND = 15.0
        const val DEFAULT_IDLE_FRAMES_PER_SECOND = 5.0
        const val DEFAULT_HAND_DETECTION_CONFIDENCE = 0.5f
        val SUPPORTED_ACTIVE_FRAMES_PER_SECOND = setOf(10.0, 12.0, 15.0, 20.0, 24.0)

        fun fromRequestedFps(
            requested: Double?,
            forceActive: Boolean = false,
            requestedDelegate: String? = null,
            includeImageCapture: Boolean = false,
            forceCamera30Fps: Boolean = false,
            requestedInputFormat: String? = null,
            requestedHandDetectionConfidence: Float? = null,
            enableLiveTrace: Boolean = false,
        ): CameraCanaryConfig {
            val active = requested ?: DEFAULT_ACTIVE_FRAMES_PER_SECOND
            require(active in SUPPORTED_ACTIVE_FRAMES_PER_SECOND) {
                "camera active FPS must be one of $SUPPORTED_ACTIVE_FRAMES_PER_SECOND"
            }
            requestedHandDetectionConfidence?.let {
                require(it in 0.0f..1.0f) {
                    "hand detection confidence must be between 0 and 1"
                }
            }
            return CameraCanaryConfig(
                activeFramesPerSecond = active,
                forceActive = forceActive,
                delegate = CameraLandmarkerDelegate.fromLaunchName(requestedDelegate),
                includeImageCapture = includeImageCapture,
                forceCamera30Fps = forceCamera30Fps,
                inputFormat = CameraInputFormat.fromLaunchName(requestedInputFormat),
                handDetectionConfidenceOverride = requestedHandDetectionConfidence,
                enableLiveTrace = enableLiveTrace,
            )
        }

        fun fromAdbFloatExtra(
            requested: Float?,
            forceActive: Boolean = false,
            requestedDelegate: String? = null,
            includeImageCapture: Boolean = false,
            forceCamera30Fps: Boolean = false,
            requestedInputFormat: String? = null,
            requestedHandDetectionConfidence: Float? = null,
            enableLiveTrace: Boolean = false,
        ): CameraCanaryConfig = fromRequestedFps(
            requested = requested?.toDouble(),
            forceActive = forceActive,
            requestedDelegate = requestedDelegate,
            includeImageCapture = includeImageCapture,
            forceCamera30Fps = forceCamera30Fps,
            requestedInputFormat = requestedInputFormat,
            requestedHandDetectionConfidence = requestedHandDetectionConfidence,
            enableLiveTrace = enableLiveTrace,
        )
    }
}
