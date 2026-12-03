package com.example.srt_app.camera

import android.os.SystemClock
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.example.srt_app.ml.HolisticLandmarkerHelper

/**
 * 负责视频帧获取与缓存的图像分析器。
 * 绑定到 CameraX 的 ImageAnalysis 用例中，支持后端异步初始化后无锁挂载。
 */
internal class SignFrameAnalyzer(
    @Volatile var holisticLandmarkerHelper: HolisticLandmarkerHelper? = null,
    activeFramesPerSecond: Double = CameraCanaryConfig.DEFAULT_ACTIVE_FRAMES_PER_SECOND,
    idleFramesPerSecond: Double = CameraCanaryConfig.DEFAULT_IDLE_FRAMES_PER_SECOND,
    private val forceActive: Boolean = false,
) : ImageAnalysis.Analyzer {
    private val frameRateGate = FrameRateGate(
        activeFramesPerSecond = activeFramesPerSecond,
        idleFramesPerSecond = idleFramesPerSecond,
    )

    override fun analyze(image: ImageProxy) {
        val analyzerStartedAtNs = SystemClock.elapsedRealtimeNanos()
        val helper = holisticLandmarkerHelper
        if (helper == null) {
            image.close()
            return
        }
        if (
            !frameRateGate.shouldProcess(
                timestampNs = image.imageInfo.timestamp,
                active = forceActive || helper.isHandTrackingActive(),
            )
        ) {
            image.close()
            return
        }

        helper.detectLiveStream(
            imageProxy = image,
            analyzerStartedAtNs = analyzerStartedAtNs,
        )
    }
}
