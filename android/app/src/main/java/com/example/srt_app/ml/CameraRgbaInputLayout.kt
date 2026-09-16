package com.example.srt_app.ml

import android.graphics.PixelFormat

/** Requirements imposed by MediaPipe's packed RGBA ByteBuffer packet creator. */
internal object CameraRgbaInputLayout {
    fun isDirectlyConsumable(
        imageFormat: Int,
        width: Int,
        height: Int,
        planeCount: Int,
        pixelStride: Int,
        rowStride: Int,
        bufferRemaining: Int,
    ): Boolean {
        if (imageFormat != PixelFormat.RGBA_8888 || width <= 0 || height <= 0) return false
        if (planeCount != 1 || pixelStride != RGBA_BYTES_PER_PIXEL) return false
        val packedRowBytes = width.toLong() * RGBA_BYTES_PER_PIXEL
        if (rowStride.toLong() != packedRowBytes) return false
        return bufferRemaining.toLong() >= packedRowBytes * height
    }

    private const val RGBA_BYTES_PER_PIXEL = 4
}
