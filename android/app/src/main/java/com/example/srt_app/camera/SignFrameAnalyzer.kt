package com.example.srt_app.camera

import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.example.srt_app.ml.HolisticLandmarkerHelper

/**
 * 负责视频帧获取与缓存的图像分析器。
 * 绑定到 CameraX 的 ImageAnalysis 用例中。
 */
internal class SignFrameAnalyzer(
    private val holisticLandmarkerHelper: HolisticLandmarkerHelper?,
    private val frameRateGate: FrameRateGate = FrameRateGate(
        activeFramesPerSecond = 15.0,
        idleFramesPerSecond = 5.0,
    ),
) : ImageAnalysis.Analyzer {

    override fun analyze(image: ImageProxy) {
        if (holisticLandmarkerHelper == null) {
            image.close()
            return
        }
        if (
            !frameRateGate.shouldProcess(
                timestampNs = image.imageInfo.timestamp,
                active = holisticLandmarkerHelper.isHandTrackingActive(),
            )
        ) {
            image.close()
            return
        }

        holisticLandmarkerHelper.detectLiveStream(image)
    }
}
