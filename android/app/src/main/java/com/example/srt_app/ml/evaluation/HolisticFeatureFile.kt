package com.example.srt_app.ml.evaluation

import java.io.InputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

internal data class HolisticFeature(
    val frameCount: Int,
    val pointCount: Int,
    val channelFirstValues: FloatArray,
    val presentationTimestampsUs: LongArray? = null,
)

internal data class HolisticDerivedStreams(
    val joint: HolisticFeature,
    val bone: HolisticFeature,
    val motion: HolisticFeature,
)

internal data class DenseFloatTensor(
    val shape: IntArray,
    val values: FloatArray,
)

internal object HolisticFeatureFile {
    private val magic = byteArrayOf('S'.code.toByte(), 'R'.code.toByte(), 'T'.code.toByte(), 'F'.code.toByte())
    private val tensorMagic = byteArrayOf('S'.code.toByte(), 'R'.code.toByte(), 'T'.code.toByte(), 'T'.code.toByte())

    fun read(input: InputStream): HolisticFeature {
        val headerBytes = input.readExactly(HEADER_SIZE, "truncated SRTF header")
        require(headerBytes.copyOfRange(0, 4).contentEquals(magic)) { "invalid SRTF magic" }
        val header = ByteBuffer.wrap(headerBytes).order(ByteOrder.LITTLE_ENDIAN)
        header.position(4)
        val version = header.int
        val frameCount = header.int
        val pointCount = header.int
        require(version == LEGACY_VERSION || version == TIMESTAMPED_VERSION) {
            "unsupported SRTF version: $version"
        }
        require(frameCount in 1..MAX_FRAME_COUNT) { "invalid SRTF frame count: $frameCount" }
        require(pointCount == POINT_COUNT) { "SRTF point count must be $POINT_COUNT" }

        val timestamps = if (version == TIMESTAMPED_VERSION) {
            val timestampPayload = input.readExactly(
                frameCount * Long.SIZE_BYTES,
                "truncated SRTF timestamp payload",
            )
            val timestampBuffer = ByteBuffer.wrap(timestampPayload).order(ByteOrder.LITTLE_ENDIAN)
            LongArray(frameCount) { timestampBuffer.long }.also(::validateTimestamps)
        } else {
            null
        }

        val valueCount = CHANNEL_COUNT * frameCount * pointCount
        val payload = input.readExactly(
            valueCount * Float.SIZE_BYTES,
            "truncated SRTF payload",
        )
        require(input.read() == -1) { "SRTF file contains trailing bytes" }
        val floats = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val values = FloatArray(valueCount)
        floats.get(values)
        require(values.all(Float::isFinite)) { "SRTF payload contains non-finite values" }
        return HolisticFeature(frameCount, pointCount, values, timestamps)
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
        require(feature.channelFirstValues.all(Float::isFinite)) {
            "SRTF payload contains non-finite values"
        }
        feature.presentationTimestampsUs?.let { timestamps ->
            require(timestamps.size == feature.frameCount) {
                "expected ${feature.frameCount} SRTF timestamps, got ${timestamps.size}"
            }
            validateTimestamps(timestamps)
        }
        val timestampBytes = if (feature.presentationTimestampsUs == null) {
            0
        } else {
            feature.frameCount * Long.SIZE_BYTES
        }
        val version = if (feature.presentationTimestampsUs == null) {
            LEGACY_VERSION
        } else {
            TIMESTAMPED_VERSION
        }
        val bytes = ByteBuffer.allocate(
            HEADER_SIZE + timestampBytes + expectedValues * Float.SIZE_BYTES,
        )
            .order(ByteOrder.LITTLE_ENDIAN)
            .put(magic)
            .putInt(version)
            .putInt(feature.frameCount)
            .putInt(feature.pointCount)
        feature.presentationTimestampsUs?.forEach(bytes::putLong)
        feature.channelFirstValues.forEach(bytes::putFloat)
        output.write(bytes.array())
    }

    fun fromFrameMajor(
        frames: List<FloatArray>,
        presentationTimestampsUs: LongArray? = null,
    ): HolisticFeature {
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
        presentationTimestampsUs?.let { timestamps ->
            require(timestamps.size == frames.size) {
                "expected ${frames.size} frame timestamps, got ${timestamps.size}"
            }
            validateTimestamps(timestamps)
        }
        return HolisticFeature(
            frames.size,
            POINT_COUNT,
            values,
            presentationTimestampsUs?.copyOf(),
        )
    }

    /** The exact three streams derived inside the exported Android model wrapper. */
    fun derivedStreams(feature: HolisticFeature): HolisticDerivedStreams {
        require(feature.pointCount == POINT_COUNT)
        val expectedValues = CHANNEL_COUNT * feature.frameCount * POINT_COUNT
        require(feature.channelFirstValues.size == expectedValues)
        val bone = FloatArray(expectedValues)
        val motion = FloatArray(expectedValues)
        for (channel in 0 until CHANNEL_COUNT) {
            for (time in 0 until feature.frameCount) {
                for (node in 0 until POINT_COUNT) {
                    val index = channel * feature.frameCount * POINT_COUNT +
                        time * POINT_COUNT + node
                    val parent = HOLISTIC_PARENT[node]
                    if (parent >= 0) {
                        val parentIndex = channel * feature.frameCount * POINT_COUNT +
                            time * POINT_COUNT + parent
                        bone[index] = feature.channelFirstValues[index] -
                            feature.channelFirstValues[parentIndex]
                    }
                    if (time > 0) {
                        val previousIndex = index - POINT_COUNT
                        motion[index] = feature.channelFirstValues[index] -
                            feature.channelFirstValues[previousIndex]
                    }
                }
            }
        }
        fun stream(values: FloatArray) = HolisticFeature(
            frameCount = feature.frameCount,
            pointCount = POINT_COUNT,
            channelFirstValues = values,
            presentationTimestampsUs = feature.presentationTimestampsUs?.copyOf(),
        )
        return HolisticDerivedStreams(
            joint = stream(feature.channelFirstValues.copyOf()),
            bone = stream(bone),
            motion = stream(motion),
        )
    }

    fun writeTensor(output: OutputStream, shape: IntArray, values: FloatArray) {
        val valueCount = validateTensorShape(shape)
        require(values.size == valueCount) {
            "expected $valueCount tensor values, got ${values.size}"
        }
        require(values.all(Float::isFinite)) { "SRTT payload contains non-finite values" }
        val bytes = ByteBuffer.allocate(
            TENSOR_HEADER_SIZE + shape.size * Int.SIZE_BYTES + values.size * Float.SIZE_BYTES,
        ).order(ByteOrder.LITTLE_ENDIAN)
            .put(tensorMagic)
            .putInt(TENSOR_VERSION)
            .putInt(shape.size)
        shape.forEach(bytes::putInt)
        values.forEach(bytes::putFloat)
        output.write(bytes.array())
    }

    fun readTensor(input: InputStream): DenseFloatTensor {
        val headerBytes = input.readExactly(TENSOR_HEADER_SIZE, "truncated SRTT header")
        require(headerBytes.copyOfRange(0, 4).contentEquals(tensorMagic)) {
            "invalid SRTT magic"
        }
        val header = ByteBuffer.wrap(headerBytes).order(ByteOrder.LITTLE_ENDIAN)
        header.position(4)
        require(header.int == TENSOR_VERSION) { "unsupported SRTT version" }
        val rank = header.int
        require(rank in 1..MAX_TENSOR_RANK) { "invalid SRTT rank: $rank" }
        val shapeBytes = input.readExactly(rank * Int.SIZE_BYTES, "truncated SRTT shape")
        val shapeBuffer = ByteBuffer.wrap(shapeBytes).order(ByteOrder.LITTLE_ENDIAN)
        val shape = IntArray(rank) { shapeBuffer.int }
        val valueCount = validateTensorShape(shape)
        val payload = input.readExactly(
            valueCount * Float.SIZE_BYTES,
            "truncated SRTT payload",
        )
        require(input.read() == -1) { "SRTT file contains trailing bytes" }
        val floatBuffer = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val values = FloatArray(valueCount)
        floatBuffer.get(values)
        require(values.all(Float::isFinite)) { "SRTT payload contains non-finite values" }
        return DenseFloatTensor(shape, values)
    }

    private fun validateTensorShape(shape: IntArray): Int {
        require(shape.size in 1..MAX_TENSOR_RANK) { "invalid tensor rank: ${shape.size}" }
        require(shape.all { it > 0 }) { "tensor dimensions must be positive" }
        val valueCount = shape.fold(1L) { count, dimension ->
            require(count <= MAX_TENSOR_VALUES / dimension) { "tensor shape multiplication overflow" }
            count * dimension
        }
        require(valueCount <= MAX_TENSOR_VALUES) { "tensor is too large: $valueCount values" }
        return valueCount.toInt()
    }

    private fun validateTimestamps(timestamps: LongArray) {
        require(timestamps.all { it >= 0L }) {
            "SRTF presentation timestamps must be non-negative"
        }
        require(timestamps.indices.drop(1).all { timestamps[it] > timestamps[it - 1] }) {
            "SRTF presentation timestamps must be strictly increasing"
        }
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
    private const val TENSOR_HEADER_SIZE = 12
    private const val LEGACY_VERSION = 1
    private const val TIMESTAMPED_VERSION = 2
    private const val CHANNEL_COUNT = 3
    private const val POINT_COUNT = 77
    private const val MAX_FRAME_COUNT = 10_000
    private const val TENSOR_VERSION = 1
    private const val MAX_TENSOR_RANK = 8
    private const val MAX_TENSOR_VALUES = 25_000_000L
    private val HOLISTIC_PARENT = intArrayOf(
        -1, 0, 0, 1, 2, 3, 4, 1, 2,
        -1, 9, 10, 11, 12, 9, 14, 15, 16, 9, 18, 19, 20, 9, 22, 23, 24, 9, 26,
        27, 28,
        -1, 30, 31, 32, 33, 30, 35, 36, 37, 30, 39, 40, 41, 30, 43, 44, 45,
        30, 47, 48, 49,
        -1, 51, 52, 53, 51, 55, 56, 53, 58, 59, 56, 61, 62, 51, 64, 64, 64,
        64, 68, 69, 70, 68, 70, 64, 64, 74,
    )
}
