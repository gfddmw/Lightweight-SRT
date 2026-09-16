package com.example.srt_app.camera

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class CameraCanaryConfigTest {
    @Test
    fun `defaults to fifteen fps and accepts only planned cadence candidates`() {
        assertEquals(15.0, CameraCanaryConfig.fromRequestedFps(null).activeFramesPerSecond, 0.0)
        assertEquals(false, CameraCanaryConfig.fromRequestedFps(null).forceActive)
        assertEquals(10.0, CameraCanaryConfig.fromRequestedFps(10.0).activeFramesPerSecond, 0.0)
        assertEquals(12.0, CameraCanaryConfig.fromRequestedFps(12.0).activeFramesPerSecond, 0.0)
        assertEquals(15.0, CameraCanaryConfig.fromRequestedFps(15.0).activeFramesPerSecond, 0.0)
        assertThrows(IllegalArgumentException::class.java) {
            CameraCanaryConfig.fromRequestedFps(11.0)
        }

        assertEquals(
            true,
            CameraCanaryConfig.fromRequestedFps(10.0, forceActive = true).forceActive,
        )
        assertEquals(
            12.0,
            CameraCanaryConfig.fromAdbFloatExtra(12.0f).activeFramesPerSecond,
            0.0,
        )
        assertEquals(
            CameraLandmarkerDelegate.GPU,
            CameraCanaryConfig.fromAdbFloatExtra(
                requested = 10.0f,
                requestedDelegate = "gpu",
            ).delegate,
        )
        assertThrows(IllegalArgumentException::class.java) {
            CameraCanaryConfig.fromAdbFloatExtra(
                requested = 10.0f,
                requestedDelegate = "nnapi",
            )
        }
        assertEquals(
            false,
            CameraCanaryConfig.fromAdbFloatExtra(
                requested = 12.0f,
                includeImageCapture = false,
            ).includeImageCapture,
        )
        assertEquals(
            true,
            CameraCanaryConfig.fromAdbFloatExtra(
                requested = 12.0f,
                forceCamera30Fps = true,
            ).forceCamera30Fps,
        )
        assertEquals(
            CameraInputFormat.YUV,
            CameraCanaryConfig.fromAdbFloatExtra(
                requested = 12.0f,
                requestedInputFormat = "yuv",
            ).inputFormat,
        )
        assertEquals(
            0.3f,
            CameraCanaryConfig.fromAdbFloatExtra(
                requested = 12.0f,
                requestedHandDetectionConfidence = 0.3f,
            ).handDetectionConfidenceOverride,
        )
        assertThrows(IllegalArgumentException::class.java) {
            CameraCanaryConfig.fromAdbFloatExtra(
                requested = 12.0f,
                requestedInputFormat = "nv21",
            )
        }
        assertThrows(IllegalArgumentException::class.java) {
            CameraCanaryConfig.fromAdbFloatExtra(
                requested = 12.0f,
                requestedHandDetectionConfidence = 1.1f,
            )
        }
    }
}
