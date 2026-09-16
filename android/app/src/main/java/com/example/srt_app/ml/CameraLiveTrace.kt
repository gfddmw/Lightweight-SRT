package com.example.srt_app.ml

import com.google.gson.Gson
import java.io.File
import java.util.UUID

/** Small durable canary trace for devices that suppress application logcat tags. */
internal class CameraLiveTrace(
    private val output: File,
    private val sessionAttributes: Map<String, Any> = emptyMap(),
    private val sessionId: () -> String = { UUID.randomUUID().toString() },
    private val wallClockMs: () -> Long = System::currentTimeMillis,
) {
    private val gson = Gson()

    init {
        runCatching {
            output.parentFile?.mkdirs()
            output.writeText(
                gson.toJson(
                    mapOf(
                        "event" to "session_start",
                        "session_id" to sessionId(),
                        "wall_clock_ms" to wallClockMs(),
                    ) +
                        sessionAttributes,
                ) + "\n",
            )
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
        append(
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
        append(
            mapOf(
                "event" to "landmarks_complete",
                "wall_clock_ms" to wallClockMs(),
                "frame" to frameIndex,
                "inference_ms" to inferenceMs,
            ),
        )
    }

    fun recordFrameAdmission(captureTimestampNs: Long, slotDepth: Int) {
        recordFrameLifecycle("frame_admission", captureTimestampNs, slotDepth)
    }

    fun recordFrameReplacement(
        captureTimestampNs: Long,
        replacedCaptureTimestampNs: Long,
        slotDepth: Int,
    ) {
        recordFrameLifecycle(
            event = "frame_replacement",
            captureTimestampNs = captureTimestampNs,
            slotDepth = slotDepth,
            extras = mapOf("replaced_capture_timestamp_ns" to replacedCaptureTimestampNs),
        )
    }

    fun recordFrameSubmission(captureTimestampNs: Long, frameIndex: Long, slotDepth: Int) {
        recordFrameLifecycle(
            "frame_submission",
            captureTimestampNs,
            slotDepth,
            mapOf("frame" to frameIndex),
        )
    }

    fun recordFrameCallback(captureTimestampNs: Long, frameIndex: Long, slotDepth: Int) {
        recordFrameLifecycle(
            "frame_callback",
            captureTimestampNs,
            slotDepth,
            mapOf("frame" to frameIndex),
        )
    }

    fun recordFrameClose(captureTimestampNs: Long, reason: String, slotDepth: Int) {
        recordFrameLifecycle(
            "frame_close",
            captureTimestampNs,
            slotDepth,
            mapOf("reason" to reason),
        )
    }

    @Synchronized
    fun recordError(stage: String, message: String) {
        append(
            mapOf(
                "event" to "error",
                "wall_clock_ms" to wallClockMs(),
                "stage" to stage,
                "message" to message,
            ),
        )
    }

    private fun append(event: Map<String, Any>) {
        runCatching { output.appendText(gson.toJson(event) + "\n") }
    }

    @Synchronized
    private fun recordFrameLifecycle(
        event: String,
        captureTimestampNs: Long,
        slotDepth: Int,
        extras: Map<String, Any> = emptyMap(),
    ) {
        append(
            mapOf(
                "event" to event,
                "wall_clock_ms" to wallClockMs(),
                "capture_timestamp_ns" to captureTimestampNs,
                "slot_depth" to slotDepth,
            ) + extras,
        )
    }
}
