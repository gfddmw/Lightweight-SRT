package com.example.srt_app.ml.evaluation

import java.io.InputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

internal data class HolisticFeature(
    val frameCount: Int,
    val pointCount: Int,
    val channelFirstValues: FloatArray,
)

internal object HolisticFeatureFile {
    private val magic = byteArrayOf('S'.code.toByte(), 'R'.code.toByte(), 'T'.code.toByte(), 'F'.code.toByte())

    fun read(input: InputStream): HolisticFeature {
        val headerBytes = input.readExactly(HEADER_SIZE, "truncated SRTF header")
        require(headerBytes.copyOfRange(0, 4).contentEquals(magic)) { "invalid SRTF magic" }
        val header = ByteBuffer.wrap(headerBytes).order(ByteOrder.LITTLE_ENDIAN)
        header.position(4)
        val version = header.int
        val frameCount = header.int
        val pointCount = header.int
        require(version == VERSION) { "unsupported SRTF version: $version" }
        require(frameCount in 1..MAX_FRAME_COUNT) { "invalid SRTF frame count: $frameCount" }
        require(pointCount == POINT_COUNT) { "SRTF point count must be $POINT_COUNT" }

        val valueCount = CHANNEL_COUNT * frameCount * pointCount
        val payload = input.readExactly(
            valueCount * Float.SIZE_BYTES,
            "truncated SRTF payload",
        )
        require(input.read() == -1) { "SRTF file contains trailing bytes" }
        val floats = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val values = FloatArray(valueCount)
        floats.get(values)
        return HolisticFeature(frameCount, pointCount, values)
    }

    fun write(output: OutputStream, feature: HolisticFeature) {
        require(feature.frameCount in 1..MAX_FRAME_COUNT) {
            "invalid SRTF frame count: ${feature.frameCount}"
        }
        require(feature.pointCount == POINT_COUNT) {
            "SRTF point count must be $POINT_COUNT"
        }
        val expectedValues = CHANNEL_COUNT * feature.frameCount * feature.pointCount
        require(feature.channelFirstValues.size == expectedValues) {
            "expected $expectedValues SRTF values, got ${feature.channelFirstValues.size}"
        }
        val bytes = ByteBuffer.allocate(HEADER_SIZE + expectedValues * Float.SIZE_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
            .put(magic)
            .putInt(VERSION)
            .putInt(feature.frameCount)
            .putInt(feature.pointCount)
        feature.channelFirstValues.forEach(bytes::putFloat)
        output.write(bytes.array())
    }

    fun fromFrameMajor(frames: List<FloatArray>): HolisticFeature {
        require(frames.isNotEmpty()) { "cannot encode an empty holistic sequence" }
        frames.forEach { frame ->
            require(frame.size == POINT_COUNT * CHANNEL_COUNT) {
                "expected ${POINT_COUNT * CHANNEL_COUNT} frame values, got ${frame.size}"
            }
        }
        val values = FloatArray(CHANNEL_COUNT * frames.size * POINT_COUNT)
        for (channel in 0 until CHANNEL_COUNT) {
            for (time in frames.indices) {
                for (node in 0 until POINT_COUNT) {
                    values[channel * frames.size * POINT_COUNT + time * POINT_COUNT + node] =
                        frames[time][node * CHANNEL_COUNT + channel]
                }
            }
        }
        return HolisticFeature(frames.size, POINT_COUNT, values)
    }

    private fun InputStream.readExactly(size: Int, message: String): ByteArray {
        val output = ByteArray(size)
        var offset = 0
        while (offset < size) {
            val count = read(output, offset, size - offset)
            require(count > 0) { message }
            offset += count
        }
        return output
    }

    private const val HEADER_SIZE = 16
    private const val VERSION = 1
    private const val CHANNEL_COUNT = 3
    private const val POINT_COUNT = 77
    private const val MAX_FRAME_COUNT = 10_000
}
