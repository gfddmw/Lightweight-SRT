package com.example.srt_app.ml

import android.graphics.PixelFormat
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CameraRgbaInputLayoutTest {
    @Test
    fun acceptsPackedCameraXRgbaPlane() {
        assertTrue(
            CameraRgbaInputLayout.isDirectlyConsumable(
                imageFormat = PixelFormat.RGBA_8888,
                width = 640,
                height = 480,
                planeCount = 1,
                pixelStride = 4,
                rowStride = 640 * 4,
                bufferRemaining = 640 * 480 * 4,
            ),
        )
    }

    @Test
    fun rejectsYuvAndPaddedRgbaPlanes() {
        assertFalse(
            CameraRgbaInputLayout.isDirectlyConsumable(
                imageFormat = 35,
                width = 640,
                height = 480,
                planeCount = 3,
                pixelStride = 1,
                rowStride = 640,
                bufferRemaining = 640 * 480,
            ),
        )
        assertFalse(
            CameraRgbaInputLayout.isDirectlyConsumable(
                imageFormat = PixelFormat.RGBA_8888,
                width = 641,
                height = 480,
                planeCount = 1,
                pixelStride = 4,
                rowStride = 2_624,
                bufferRemaining = 2_624 * 480,
            ),
        )
    }
}
