package com.example.srt_app.ml

import com.google.gson.Gson
import java.io.BufferedWriter
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.util.UUID

/**
 * Opt-in durable canary trace for devices that suppress application logcat tags.
 *
 * Disabled by default in production so camera hot paths incur zero per-frame file I/O.
 * When enabled, keeps a single buffered writer open and caps file growth at [maxBytes].
 */
internal class CameraLiveTrace(
    private val output: File,
    private val sessionAttributes: Map<String, Any> = emptyMap(),
    private val sessionId: () -> String = { UUID.randomUUID().toString() },
    private val wallClockMs: () -> Long = System::currentTimeMillis,
    private val enabled: Boolean = true,
    private val maxBytes: Long = DEFAULT_MAX_BYTES,
) : Closeable {
    private val gson = Gson()
    private var writer: BufferedWriter? = null
    private var writtenBytes: Long = 0L

    init {
        if (enabled) {
            runCatching {
                output.parentFile?.mkdirs()
                val stream = FileOutputStream(output, false)
                writer = BufferedWriter(OutputStreamWriter(stream, Charsets.UTF_8), 8 * 1024)
                appendLocked(
                    mapOf(
                        "event" to "session_start",
                        "session_id" to sessionId(),
                        "wall_clock_ms" to wallClockMs(),
                    ) + sessionAttributes,
                )
            }
        }
    }

    @Synchronized
    fun recordSubmission(
        frameIndex: Long,
        inputPath: String,
        materializationMs: Long,
        captureAgeMs: Long,
        cameraDeliveryAgeMs: Long,
        analyzerToSubmitMs: Long,
        taskSubmissionMs: Long,
        width: Int,
        height: Int,
    ) {
        if (!enabled) return
        appendLocked(
            mapOf(
                "event" to "camera_submit",
                "wall_clock_ms" to wallClockMs(),
                "frame" to frameIndex,
                "input_path" to inputPath,
                "materialization_ms" to materializationMs,
                "capture_age_ms" to captureAgeMs,
                "camera_delivery_age_ms" to cameraDeliveryAgeMs,
                "analyzer_to_submit_ms" to analyzerToSubmitMs,
                "task_submission_ms" to taskSubmissionMs,
                "width" to width,
                "height" to height,
            ),
        )
    }

    @Synchronized
    fun recordCompletion(frameIndex: Long, inferenceMs: Long) {
        if (!enabled) return
        appendLocked(
            mapOf(
                "event" to "landmarks_complete",
                "wall_clock_ms" to wallClockMs(),
                "frame" to frameIndex,
                "inference_ms" to inferenceMs,
            ),
        )
    }

    fun recordFrameAdmission(captureTimestampNs: Long, slotDepth: Int) {
        if (!enabled) return
        recordFrameLifecycle("frame_admission", captureTimestampNs, slotDepth)
    }

    fun recordFrameReplacement(
        captureTimestampNs: Long,
        replacedCaptureTimestampNs: Long,
        slotDepth: Int,
    ) {
        if (!enabled) return
        recordFrameLifecycle(
            event = "frame_replacement",
            captureTimestampNs = captureTimestampNs,
            slotDepth = slotDepth,
            extras = mapOf("replaced_capture_timestamp_ns" to replacedCaptureTimestampNs),
        )
    }

    fun recordFrameSubmission(captureTimestampNs: Long, frameIndex: Long, slotDepth: Int) {
        if (!enabled) return
        recordFrameLifecycle(
            "frame_submission",
            captureTimestampNs,
            slotDepth,
            mapOf("frame" to frameIndex),
        )
    }

    fun recordFrameCallback(captureTimestampNs: Long, frameIndex: Long, slotDepth: Int) {
        if (!enabled) return
        recordFrameLifecycle(
            "frame_callback",
            captureTimestampNs,
            slotDepth,
            mapOf("frame" to frameIndex),
        )
    }

    fun recordFrameClose(captureTimestampNs: Long, reason: String, slotDepth: Int) {
        if (!enabled) return
        recordFrameLifecycle(
            "frame_close",
            captureTimestampNs,
            slotDepth,
            mapOf("reason" to reason),
        )
    }

    @Synchronized
    fun recordError(stage: String, message: String) {
        if (!enabled) return
        appendLocked(
            mapOf(
                "event" to "error",
                "wall_clock_ms" to wallClockMs(),
                "stage" to stage,
                "message" to message,
            ),
        )
    }

    @Synchronized
    override fun close() {
        runCatching { writer?.close() }
        writer = null
    }

    private fun appendLocked(event: Map<String, Any>) {
        val activeWriter = writer ?: return
        if (writtenBytes >= maxBytes) return
        runCatching {
            val line = gson.toJson(event) + "\n"
            activeWriter.write(line)
            activeWriter.flush()
            writtenBytes += line.toByteArray(Charsets.UTF_8).size.toLong()
        }
    }

    @Synchronized
    private fun recordFrameLifecycle(
        event: String,
        captureTimestampNs: Long,
        slotDepth: Int,
        extras: Map<String, Any> = emptyMap(),
    ) {
        appendLocked(
            mapOf(
                "event" to event,
                "wall_clock_ms" to wallClockMs(),
                "capture_timestamp_ns" to captureTimestampNs,
                "slot_depth" to slotDepth,
            ) + extras,
        )
    }

    private companion object {
        const val DEFAULT_MAX_BYTES = 4L * 1024L * 1024L
    }
}
