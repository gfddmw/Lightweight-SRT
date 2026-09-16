package com.example.srt_app.evaluation

import android.graphics.Bitmap
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.os.SystemClock
import android.os.Trace
import com.example.srt_app.ml.AndroidFrameInputPath
import com.example.srt_app.ml.evaluation.VideoFrameSamplingPolicy
import com.example.srt_app.ml.evaluation.Yuv420ToArgbConverter
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import java.io.File

internal data class SequentialVideoDecodeResult(
    val decodedFrames: Int,
    val sampledFrames: Int,
    val decodeElapsedNs: Long,
    val durationMs: Long,
    val sourceFps: Double?,
    val rotationDegrees: Int,
    val stageTimings: DecodeStageTimings,
)

/** Sequential surface decoder that only materializes frames selected by presentation time. */
internal class SequentialMediaCodecVideoDecoder(
    private val targetFps: Double,
    private val frameInputPath: AndroidFrameInputPath,
    private val materializeBitmapForFingerprint: Boolean = false,
    private val reportProgress: (String) -> Unit = {},
) {
    fun decode(
        video: File,
        onFrame: (
            image: MPImage,
            fingerprintBitmap: Bitmap?,
            presentationTimeUs: Long,
            decodedFrames: Int,
            sampledFrames: Int,
            decodeElapsedNs: Long,
            rotationDegrees: Int,
        ) -> Unit,
    ): SequentialVideoDecodeResult {
        require(video.isFile) { "video does not exist: $video" }
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        var decodeElapsedNs = 0L
        val stageTimings = DecodeStageTimingAccumulator(SystemClock::elapsedRealtimeNanos)
        try {
            reportProgress("video_decode phase=extractor_setup event=start")
            extractor.setDataSource(video.absolutePath)
            val trackIndex = (0 until extractor.trackCount).firstOrNull { index ->
                extractor.getTrackFormat(index).getString(MediaFormat.KEY_MIME)
                    ?.startsWith(VIDEO_MIME_PREFIX) == true
            } ?: error("video track is unavailable: $video")
            extractor.selectTrack(trackIndex)
            val format = extractor.getTrackFormat(trackIndex)
            val mime = requireNotNull(format.getString(MediaFormat.KEY_MIME))
            val width = format.getInteger(MediaFormat.KEY_WIDTH)
            val height = format.getInteger(MediaFormat.KEY_HEIGHT)
            val durationMs = if (format.containsKey(MediaFormat.KEY_DURATION)) {
                format.getLong(MediaFormat.KEY_DURATION) / MICROSECONDS_PER_MILLISECOND
            } else {
                0L
            }
            val sourceFps = if (format.containsKey(MediaFormat.KEY_FRAME_RATE)) {
                format.getInteger(MediaFormat.KEY_FRAME_RATE).toDouble()
            } else {
                null
            }
            val rotation = if (format.containsKey(MediaFormat.KEY_ROTATION)) {
                format.getInteger(MediaFormat.KEY_ROTATION)
            } else {
                0
            }
            reportProgress(
                "video_decode phase=extractor_setup event=complete mime=$mime " +
                    "width=$width height=$height duration_ms=$durationMs " +
                    "source_fps=${sourceFps ?: "unknown"} rotation=$rotation",
            )

            format.setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible,
            )
            reportProgress("video_decode phase=output_mode event=byte_buffer_yuv420_flexible")
            reportProgress("video_decode phase=codec_create event=start mime=$mime")
            val decoder = MediaCodec.createDecoderByType(mime).apply {
                reportProgress("video_decode phase=codec_configure event=start")
                configure(format, null, null, 0)
                reportProgress("video_decode phase=codec_configure event=complete")
                reportProgress("video_decode phase=codec_start event=start")
                start()
                reportProgress("video_decode phase=codec_start event=complete")
            }
            codec = decoder

            val samplingPolicy = VideoFrameSamplingPolicy(targetFps)
            val bufferInfo = MediaCodec.BufferInfo()
            var inputComplete = false
            var outputComplete = false
            var decodedFrames = 0
            var sampledFrames = 0
            var inputBuffersQueued = 0
            var outputBuffersReceived = 0
            while (!outputComplete) {
                if (!inputComplete) {
                    val startedAt = SystemClock.elapsedRealtimeNanos()
                    val inputIndex = stageTimings.measure(DecodeStage.CODEC_WAIT) {
                        traceSection("srt.codec.input_wait") {
                            decoder.dequeueInputBuffer(CODEC_TIMEOUT_US)
                        }
                    }
                    if (inputIndex >= 0) {
                        val inputBuffer = requireNotNull(decoder.getInputBuffer(inputIndex))
                        val sampleSize = extractor.readSampleData(inputBuffer, 0)
                        if (sampleSize < 0) {
                            decoder.queueInputBuffer(
                                inputIndex,
                                0,
                                0,
                                0L,
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM,
                            )
                            inputComplete = true
                        } else {
                            decoder.queueInputBuffer(
                                inputIndex,
                                0,
                                sampleSize,
                                extractor.sampleTime,
                                0,
                            )
                            extractor.advance()
                        }
                        inputBuffersQueued += 1
                        if (inputBuffersQueued == 1) {
                            reportProgress(
                                "video_decode phase=input_queue event=first_buffer " +
                                    "sample_size=$sampleSize",
                            )
                        }
                    }
                    decodeElapsedNs += SystemClock.elapsedRealtimeNanos() - startedAt
                }

                val outputStartedAt = SystemClock.elapsedRealtimeNanos()
                val outputIndex = stageTimings.measure(DecodeStage.CODEC_WAIT) {
                    traceSection("srt.codec.output_wait") {
                        decoder.dequeueOutputBuffer(bufferInfo, CODEC_TIMEOUT_US)
                    }
                }
                if (outputIndex >= 0) {
                    outputBuffersReceived += 1
                    if (outputBuffersReceived == 1) {
                        reportProgress(
                            "video_decode phase=output_dequeue event=first_buffer " +
                                "size=${bufferInfo.size} pts_us=${bufferInfo.presentationTimeUs} " +
                                "flags=${bufferInfo.flags}",
                        )
                    }
                    val isCodecConfig = bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0
                    val hasFrame = !isCodecConfig &&
                        bufferInfo.size > 0 &&
                        bufferInfo.presentationTimeUs >= 0L
                    if (hasFrame) decodedFrames += 1
                    val sample = hasFrame && samplingPolicy.shouldSample(bufferInfo.presentationTimeUs)
                    if (sample) {
                        if (sampledFrames == 0) {
                            reportProgress(
                                "video_decode phase=output_image event=acquire_first_image " +
                                    "pts_us=${bufferInfo.presentationTimeUs}",
                            )
                        }
                        val outputImage = decoder.getOutputImage(outputIndex)
                            ?: error("decoder exposed no YUV image at pts_us=${bufferInfo.presentationTimeUs}")
                        try {
                            if (sampledFrames == 0) {
                                reportProgress("video_decode phase=yuv_to_bitmap event=start")
                            }
                            val bitmap = if (
                                frameInputPath == AndroidFrameInputPath.BITMAP_SCALAR ||
                                materializeBitmapForFingerprint
                            ) {
                                outputImage.toBitmap(width, height, stageTimings)
                            } else {
                                null
                            }
                            val image = when (frameInputPath) {
                                AndroidFrameInputPath.BITMAP_SCALAR ->
                                    BitmapImageBuilder(requireNotNull(bitmap)).build()
                            }
                            sampledFrames += 1
                            decodeElapsedNs += SystemClock.elapsedRealtimeNanos() - outputStartedAt
                            if (sampledFrames == 1) {
                                reportProgress(
                                    "video_decode phase=yuv_to_bitmap event=complete " +
                                        "frame_input_path=${frameInputPath.name.lowercase()} " +
                                        "width=${image.width} height=${image.height}",
                                )
                                reportProgress("video_decode phase=frame_callback event=start sampled_frames=1")
                            }
                            try {
                                onFrame(
                                    image,
                                    bitmap,
                                bufferInfo.presentationTimeUs,
                                    decodedFrames,
                                    sampledFrames,
                                    decodeElapsedNs,
                                    rotation,
                                )
                            } finally {
                                image.close()
                                bitmap?.recycle()
                            }
                        } finally {
                            outputImage.close()
                            decoder.releaseOutputBuffer(outputIndex, false)
                        }
                    } else {
                        decoder.releaseOutputBuffer(outputIndex, false)
                        decodeElapsedNs += SystemClock.elapsedRealtimeNanos() - outputStartedAt
                    }
                    outputComplete = bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                } else {
                    decodeElapsedNs += SystemClock.elapsedRealtimeNanos() - outputStartedAt
                }
            }
            return SequentialVideoDecodeResult(
                decodedFrames = decodedFrames,
                sampledFrames = sampledFrames,
                decodeElapsedNs = decodeElapsedNs,
                durationMs = durationMs,
                sourceFps = sourceFps,
                rotationDegrees = rotation,
                stageTimings = stageTimings.snapshot(),
            )
        } finally {
            runCatching { codec?.stop() }
            codec?.release()
            extractor.release()
        }
    }

    private fun Image.toBitmap(
        width: Int,
        height: Int,
        timings: DecodeStageTimingAccumulator,
    ): Bitmap {
        require(planes.size == YUV_PLANE_COUNT) {
            "expected three YUV planes, found ${planes.size}"
        }
        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]
        val planeBytes = timings.measure(DecodeStage.PLANE_COPY) {
            traceSection("srt.yuv.plane_copy") {
                Triple(
                    yPlane.buffer.toByteArray(),
                    uPlane.buffer.toByteArray(),
                    vPlane.buffer.toByteArray(),
                )
            }
        }
        val pixels = timings.measure(DecodeStage.YUV_CONVERSION) {
            traceSection("srt.yuv.convert") {
                Yuv420ToArgbConverter.convert(
                    width = width,
                    height = height,
                    y = planeBytes.first,
                    yRowStride = yPlane.rowStride,
                    yPixelStride = yPlane.pixelStride,
                    u = planeBytes.second,
                    uRowStride = uPlane.rowStride,
                    uPixelStride = uPlane.pixelStride,
                    v = planeBytes.third,
                    vRowStride = vPlane.rowStride,
                    vPixelStride = vPlane.pixelStride,
                )
            }
        }
        return timings.measure(DecodeStage.BITMAP_ALLOCATION) {
            traceSection("srt.bitmap.allocate") {
                Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
            }
        }
    }

    private fun java.nio.ByteBuffer.toByteArray(): ByteArray {
        val source = duplicate().apply { rewind() }
        return ByteArray(source.remaining()).also(source::get)
    }

    private fun <T> traceSection(name: String, block: () -> T): T {
        Trace.beginSection(name)
        try {
            return block()
        } finally {
            Trace.endSection()
        }
    }

    private companion object {
        const val VIDEO_MIME_PREFIX = "video/"
        const val CODEC_TIMEOUT_US = 10_000L
        const val MICROSECONDS_PER_MILLISECOND = 1_000L
        const val YUV_PLANE_COUNT = 3
    }
}
