package com.example.srt_app.ml.evaluation

/** Converts planar or interleaved YUV_420_888 plane bytes into opaque ARGB pixels. */
internal object Yuv420ToArgbConverter {
    fun convert(
        width: Int,
        height: Int,
        y: ByteArray,
        yRowStride: Int,
        yPixelStride: Int,
        u: ByteArray,
        uRowStride: Int,
        uPixelStride: Int,
        v: ByteArray,
        vRowStride: Int,
        vPixelStride: Int,
    ): IntArray {
        require(width > 0 && height > 0) { "image dimensions must be positive" }
        val pixels = IntArray(width * height)
        for (row in 0 until height) {
            val yRow = row * yRowStride
            val chromaRow = row / 2
            for (column in 0 until width) {
                val yValue = y[yRow + column * yPixelStride].toInt() and 0xff
                val chromaColumn = column / 2
                val uValue = u[chromaRow * uRowStride + chromaColumn * uPixelStride]
                    .toInt() and 0xff
                val vValue = v[chromaRow * vRowStride + chromaColumn * vPixelStride]
                    .toInt() and 0xff
                val luminance = maxOf(0, yValue - 16)
                val blueDifference = uValue - 128
                val redDifference = vValue - 128
                val red = clamp((298 * luminance + 409 * redDifference + 128) shr 8)
                val green = clamp(
                    (298 * luminance - 100 * blueDifference - 208 * redDifference + 128) shr 8,
                )
                val blue = clamp((298 * luminance + 516 * blueDifference + 128) shr 8)
                pixels[row * width + column] =
                    OPAQUE_ALPHA or (red shl 16) or (green shl 8) or blue
            }
        }
        return pixels
    }

    private fun clamp(value: Int): Int = value.coerceIn(0, 255)

    private const val OPAQUE_ALPHA = -0x1000000
}
