package com.example.srt_app.ml

import com.google.gson.JsonParser
import java.io.File
import java.nio.file.Files
import org.junit.Assert.assertEquals
import org.junit.Test

class CameraLiveTraceTest {
    @Test
    fun writesMachineReadableSubmissionAndCompletionEvents() {
        val output = File(Files.createTempDirectory("camera-live-trace").toFile(), "latest.jsonl")
        val trace = CameraLiveTrace(
            output,
            sessionAttributes = mapOf(
                "active_fps" to 12.0,
                "delegate" to "cpu",
            ),
            sessionId = { "session-123" },
            wallClockMs = { 1234L },
        )

        trace.recordSubmission(
            frameIndex = 15,
            inputPath = "rgba_byte_buffer",
            materializationMs = 1,
            captureAgeMs = 7,
            cameraDeliveryAgeMs = 5,
            analyzerToSubmitMs = 2,
            taskSubmissionMs = 1,
            width = 640,
            height = 480,
        )
        trace.recordCompletion(frameIndex = 15, inferenceMs = 61)
        trace.recordFrameAdmission(captureTimestampNs = 10L, slotDepth = 0)
        trace.recordFrameReplacement(
            captureTimestampNs = 20L,
            replacedCaptureTimestampNs = 10L,
            slotDepth = 1,
        )
        trace.recordFrameSubmission(captureTimestampNs = 20L, frameIndex = 15, slotDepth = 0)
        trace.recordFrameCallback(captureTimestampNs = 20L, frameIndex = 15, slotDepth = 0)
        trace.recordFrameClose(captureTimestampNs = 20L, reason = "submitted", slotDepth = 0)
        trace.recordError(stage = "initialization", message = "GPU unavailable")

        val events = output.readLines().map(JsonParser::parseString)
        assertEquals(listOf(
            "session_start",
            "camera_submit",
            "landmarks_complete",
            "frame_admission",
            "frame_replacement",
            "frame_submission",
            "frame_callback",
            "frame_close",
            "error",
        ), events.map {
            it.asJsonObject.get("event").asString
        })
        assertEquals(12.0, events[0].asJsonObject.get("active_fps").asDouble, 0.0)
        assertEquals("cpu", events[0].asJsonObject.get("delegate").asString)
        assertEquals("session-123", events[0].asJsonObject.get("session_id").asString)
        assertEquals("rgba_byte_buffer", events[1].asJsonObject.get("input_path").asString)
        assertEquals(5L, events[1].asJsonObject.get("camera_delivery_age_ms").asLong)
        assertEquals(2L, events[1].asJsonObject.get("analyzer_to_submit_ms").asLong)
        assertEquals(1L, events[1].asJsonObject.get("task_submission_ms").asLong)
        assertEquals(61L, events[2].asJsonObject.get("inference_ms").asLong)
        assertEquals(10L, events[3].asJsonObject.get("capture_timestamp_ns").asLong)
        assertEquals(10L, events[4].asJsonObject.get("replaced_capture_timestamp_ns").asLong)
        assertEquals(15L, events[5].asJsonObject.get("frame").asLong)
        assertEquals("submitted", events[7].asJsonObject.get("reason").asString)
        assertEquals("initialization", events[8].asJsonObject.get("stage").asString)
        assertEquals("GPU unavailable", events[8].asJsonObject.get("message").asString)
        trace.close()
    }

    @Test
    fun disabledTracePerformsNoDiskWrite() {
        val output = File(Files.createTempDirectory("camera-live-trace-off").toFile(), "disabled.jsonl")
        val trace = CameraLiveTrace(output, enabled = false)
        trace.recordFrameAdmission(captureTimestampNs = 10L, slotDepth = 0)
        trace.recordFrameSubmission(captureTimestampNs = 10L, frameIndex = 1L, slotDepth = 0)
        trace.recordCompletion(frameIndex = 1L, inferenceMs = 20L)
        trace.close()
        assertEquals(false, output.exists())
    }
}
