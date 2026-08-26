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
    private val isExternalProcessing: () -> Boolean
) : ImageAnalysis.Analyzer {

    override fun analyze(image: ImageProxy) {
        // 如果外部正在忙，或者识别器未就绪，则丢弃当前帧
        if (isExternalProcessing() || holisticLandmarkerHelper == null) {
            image.close()
            return
        }

        holisticLandmarkerHelper.detectLiveStream(image)
    }
}
