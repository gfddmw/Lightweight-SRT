package com.example.srt_app.ml.evaluation

import java.io.ByteArrayInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class HolisticFeatureFileTest {
    @Test
    fun `reader returns channel first holistic features`() {
        val values = FloatArray(3 * 2 * 77) { it.toFloat() }
        val feature = HolisticFeatureFile.read(ByteArrayInputStream(encoded(values, frames = 2)))

        assertEquals(2, feature.frameCount)
        assertEquals(77, feature.pointCount)
        assertTrue(values.contentEquals(feature.channelFirstValues))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `reader rejects wrong magic`() {
        val bytes = encoded(FloatArray(3 * 77), frames = 1)
        bytes[0] = 'X'.code.toByte()
        HolisticFeatureFile.read(ByteArrayInputStream(bytes))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `reader rejects a non holistic point count`() {
        val bytes = encoded(FloatArray(3 * 77), frames = 1)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).putInt(12, 42)
        HolisticFeatureFile.read(ByteArrayInputStream(bytes))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `reader rejects truncated payload`() {
        val bytes = encoded(FloatArray(3 * 77), frames = 1)
        HolisticFeatureFile.read(ByteArrayInputStream(bytes.copyOf(bytes.size - 1)))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `reader rejects trailing bytes`() {
        val bytes = encoded(FloatArray(3 * 77), frames = 1)
        HolisticFeatureFile.read(ByteArrayInputStream(bytes + byteArrayOf(0)))
    }

    private fun encoded(values: FloatArray, frames: Int): ByteArray {
        return ByteBuffer.allocate(16 + values.size * Float.SIZE_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
            .put(byteArrayOf('S'.code.toByte(), 'R'.code.toByte(), 'T'.code.toByte(), 'F'.code.toByte()))
            .putInt(1)
            .putInt(frames)
            .putInt(77)
            .also { buffer -> values.forEach(buffer::putFloat) }
            .array()
    }
}
