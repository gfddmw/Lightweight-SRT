package com.example.srt_app.ml.evaluation

import org.junit.Assert.assertArrayEquals
import org.junit.Test

class Yuv420ToArgbConverterTest {
    @Test
    fun `converts limited range black and white pixels`() {
        val pixels = Yuv420ToArgbConverter.convert(
            width = 2,
            height = 1,
            y = byteArrayOf(16, 0, 235.toByte(), 0),
            yRowStride = 4,
            yPixelStride = 2,
            u = byteArrayOf(128.toByte()),
            uRowStride = 1,
            uPixelStride = 1,
            v = byteArrayOf(128.toByte()),
            vRowStride = 1,
            vPixelStride = 1,
        )

        assertArrayEquals(intArrayOf(0xff000000.toInt(), 0xffffffff.toInt()), pixels)
    }

    @Test
    fun `honors chroma pixel strides`() {
        val pixels = Yuv420ToArgbConverter.convert(
            width = 2,
            height = 2,
            y = byteArrayOf(81, 81, 81, 81),
            yRowStride = 2,
            yPixelStride = 1,
            u = byteArrayOf(90, 0, 0),
            uRowStride = 3,
            uPixelStride = 2,
            v = byteArrayOf(240.toByte(), 0, 0),
            vRowStride = 3,
            vPixelStride = 2,
        )

        assertArrayEquals(IntArray(4) { 0xffff0000.toInt() }, pixels)
    }
}
