package com.example.srt_app.evaluation

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import com.example.srt_app.ml.HolisticFrameAssembler
import com.example.srt_app.ml.HolisticResultCoordinator
import com.example.srt_app.ml.HolisticTaskSchedule
import com.example.srt_app.ml.NormalizedPoint
import com.example.srt_app.ml.SignerHand
import com.example.srt_app.ml.evaluation.HolisticEvaluationSession
import com.example.srt_app.ml.evaluation.OfflineAlignedSequenceSession
import com.example.srt_app.ml.evaluation.VideoSequenceMode
import com.example.srt_app.ml.signerHand
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import java.io.Closeable
import java.io.File
import java.util.concurrent.TimeUnit

internal data class VideoPipelineResult(
    val modelInputs: List<FloatArray>,
    val decodedFrames: Int,
    val sampledFrames: Int,
    val handDetectedFrames: Int,
    val droppedShortSegments: Int,
    val preprocessingMs: Long,
    val videoDecodeMs: Long,
    val handLandmarkerMs: Long,
    val poseLandmarkerMs: Long,
    val faceLandmarkerMs: Long,
    val resamplingMs: Long,
    val endpointDetectionMs: Long,
)

/** Synchronous replay of the app's MediaPipe-to-sequence path for prerecorded clips. */
internal class CslDailyVideoPipeline(
    context: Context,
    minDetectionConfidence: Float = 0.5f,
    private val targetFps: Double = DEFAULT_TARGET_FPS,
    private val sequenceMode: VideoSequenceMode = VideoSequenceMode.ENDPOINT,
    private val reportProgress: (String) -> Unit = {},
) : Closeable {
    private val hands = HandLandmarker.createFromOptions(
        context,
        HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(baseOptions(HAND_TASK))
            .setRunningMode(RunningMode.VIDEO)
            .setNumHands(2)
            .setMinHandDetectionConfidence(minDetectionConfidence)
            .setMinHandPresenceConfidence(minDetectionConfidence)
            .setMinTrackingConfidence(minDetectionConfidence)
            .build(),
    )
    private val pose = PoseLandmarker.createFromOptions(
        context,
        PoseLandmarker.PoseLandmarkerOptions.builder()
            .setBaseOptions(baseOptions(POSE_TASK))
            .setRunningMode(RunningMode.VIDEO)
            .setNumPoses(1)
            .setMinPoseDetectionConfidence(minDetectionConfidence)
            .setMinPosePresenceConfidence(minDetectionConfidence)
            .setMinTrackingConfidence(minDetectionConfidence)
            .build(),
    )
    private val face = FaceLandmarker.createFromOptions(
        context,
        FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(baseOptions(FACE_TASK))
            .setRunningMode(RunningMode.VIDEO)
            .setNumFaces(1)
            .setMinFaceDetectionConfidence(minDetectionConfidence)
            .setMinFacePresenceConfidence(minDetectionConfidence)
            .setMinTrackingConfidence(minDetectionConfidence)
            .build(),
    )
    private var nextMediaPipeTimestampMs = 0L

    fun process(video: File): VideoPipelineResult {
        require(video.isFile) { "video does not exist: $video" }
        val startedAt = SystemClock.elapsedRealtime()
        val endpointSession = if (sequenceMode == VideoSequenceMode.ENDPOINT) {
            HolisticEvaluationSession()
        } else {
            null
        }
        val alignedSession = if (sequenceMode == VideoSequenceMode.WHOLE_CLIP_ALIGNED) {
            OfflineAlignedSequenceSession()
        } else {
            null
        }
        val schedule = HolisticTaskSchedule()
        val coordinator = HolisticResultCoordinator(HolisticFrameAssembler())
        val decoder = SequentialMediaCodecVideoDecoder(targetFps, reportProgress)
        val landmarkerTimings = LandmarkerTimings()
        val outputs = mutableListOf<FloatArray>()
        var handDetectedFrames = 0
        var recentHandsDetected = false
        val clipTimestampOffsetMs = nextMediaPipeTimestampMs
        reportProgress(
            "video_decode event=start target_fps=$targetFps " +
                "sequence_mode=${sequenceMode.manifestName} file=${video.name}",
        )
        val decodeResult = decoder.decode(video) {
                bitmap,
                localTimestampMs,
                decodedFrames,
                sampledFrames,
                decodeElapsedNs,
                rotationDegrees,
            ->
            if (sampledFrames == 1) {
                reportProgress("video_frame phase=mediapipe event=start sampled_frames=1")
            }
            val taskTimestampMs = maxOf(
                nextMediaPipeTimestampMs,
                clipTimestampOffsetMs + localTimestampMs,
            )
            nextMediaPipeTimestampMs = taskTimestampMs + 1L
            val options = ImageProcessingOptions.builder()
                .setRotationDegrees(rotationDegrees)
                .build()
            val observation = detectFrame(
                bitmap = bitmap,
                options = options,
                taskTimestampMs = taskTimestampMs,
                decision = schedule.next(),
                recentHandsDetected = recentHandsDetected,
                coordinator = coordinator,
                timings = landmarkerTimings,
            )
            if (sampledFrames == 1) {
                reportProgress("video_frame phase=mediapipe event=complete sampled_frames=1")
            }
            if (observation.wrist != null) handDetectedFrames += 1
            recentHandsDetected = observation.wrist != null
            if (endpointSession != null) {
                outputs += endpointSession.observe(
                    timestampMs = localTimestampMs,
                    frame = observation.frame,
                    wrist = observation.wrist,
                )
            } else {
                requireNotNull(alignedSession).observe(
                    timestampMs = localTimestampMs,
                    frame = observation.frame,
                )
            }
            if (sampledFrames % PROGRESS_FRAME_INTERVAL == 0) {
                val resamplingNs = endpointSession?.resamplingElapsedNs
                    ?: requireNotNull(alignedSession).resamplingElapsedNs
                val endpointNs = endpointSession?.endpointDetectionElapsedNs ?: 0L
                reportProgress(
                    "video_progress sampled_frames=$sampledFrames " +
                        "decoded_frames=$decodedFrames pts_ms=$localTimestampMs " +
                        "decode_ms=${decodeElapsedNs.toMilliseconds()} " +
                        "hand_ms=${landmarkerTimings.handNs.toMilliseconds()} " +
                        "pose_ms=${landmarkerTimings.poseNs.toMilliseconds()} " +
                        "face_ms=${landmarkerTimings.faceNs.toMilliseconds()} " +
                        "resampling_ms=${resamplingNs.toMilliseconds()} " +
                        "endpoint_detection_ms=${endpointNs.toMilliseconds()}",
                )
            }
        }
        outputs += endpointSession?.finish() ?: requireNotNull(alignedSession).finish()
        require(decodeResult.decodedFrames > 0) { "video decoder produced no frames" }
        require(decodeResult.sampledFrames > 0) { "video sampler produced no frames" }
        reportProgress(
            "video_decode event=complete decoded_frames=${decodeResult.decodedFrames} " +
                "sampled_frames=${decodeResult.sampledFrames} duration_ms=${decodeResult.durationMs} " +
                "source_fps=${decodeResult.sourceFps ?: "unknown"} " +
                "decode_ms=${decodeResult.decodeElapsedNs.toMilliseconds()}",
        )
        return VideoPipelineResult(
            modelInputs = outputs,
            decodedFrames = decodeResult.decodedFrames,
            sampledFrames = decodeResult.sampledFrames,
            handDetectedFrames = handDetectedFrames,
            droppedShortSegments = endpointSession?.droppedShortSegments ?: 0,
            preprocessingMs = SystemClock.elapsedRealtime() - startedAt,
            videoDecodeMs = decodeResult.decodeElapsedNs.toMilliseconds(),
            handLandmarkerMs = landmarkerTimings.handNs.toMilliseconds(),
            poseLandmarkerMs = landmarkerTimings.poseNs.toMilliseconds(),
            faceLandmarkerMs = landmarkerTimings.faceNs.toMilliseconds(),
            resamplingMs = (
                endpointSession?.resamplingElapsedNs
                    ?: requireNotNull(alignedSession).resamplingElapsedNs
                ).toMilliseconds(),
            endpointDetectionMs = (
                endpointSession?.endpointDetectionElapsedNs ?: 0L
                ).toMilliseconds(),
        )
    }

    private fun detectFrame(
        bitmap: Bitmap,
        options: ImageProcessingOptions,
        taskTimestampMs: Long,
        decision: com.example.srt_app.ml.HolisticTaskDecision,
        recentHandsDetected: Boolean,
        coordinator: HolisticResultCoordinator,
        timings: LandmarkerTimings,
    ): FrameObservation {
        val image = BitmapImageBuilder(bitmap).build()
        try {
            if (recentHandsDetected && decision.runPose) {
                val startedAt = SystemClock.elapsedRealtimeNanos()
                val result = pose.detectForVideo(image, options, taskTimestampMs)
                timings.poseNs += SystemClock.elapsedRealtimeNanos() - startedAt
                coordinator.updatePose(
                    taskTimestampMs,
                    result.landmarks().firstOrNull()?.toPoints(),
                )
            }
            if (recentHandsDetected && decision.runFace) {
                val startedAt = SystemClock.elapsedRealtimeNanos()
                val result = face.detectForVideo(image, options, taskTimestampMs)
                timings.faceNs += SystemClock.elapsedRealtimeNanos() - startedAt
                coordinator.updateFace(
                    taskTimestampMs,
                    result.faceLandmarks().firstOrNull()?.toPoints(),
                )
            }
            if (taskTimestampMs == 0L) {
                reportProgress("video_frame phase=hand_landmarker event=start sampled_frames=1")
            }
            val handStartedAt = SystemClock.elapsedRealtimeNanos()
            val handResult = hands.detectForVideo(image, options, taskTimestampMs)
            timings.handNs += SystemClock.elapsedRealtimeNanos() - handStartedAt
            if (taskTimestampMs == 0L) {
                reportProgress("video_frame phase=hand_landmarker event=complete sampled_frames=1")
            }
            val (leftHand, rightHand) = splitHands(handResult)
            val coordinated = coordinator.assemble(taskTimestampMs, leftHand, rightHand)
            val firstWrist = handResult.landmarks().firstOrNull()?.firstOrNull()?.let {
                NormalizedPoint(it.x(), it.y(), it.z())
            }
            return FrameObservation(coordinated.frame, firstWrist)
        } finally {
            image.close()
        }
    }

    private fun splitHands(
        result: com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult,
    ): Pair<List<NormalizedPoint>?, List<NormalizedPoint>?> {
        var left: List<NormalizedPoint>? = null
        var right: List<NormalizedPoint>? = null
        result.landmarks().forEachIndexed { index, landmarks ->
            val label = result.handedness().getOrNull(index)
                ?.firstOrNull()
                ?.categoryName()
                .orEmpty()
            if (signerHand(label, inputMirrored = false) == SignerHand.RIGHT) {
                right = landmarks.toPoints()
            } else {
                left = landmarks.toPoints()
            }
        }
        return left to right
    }

    private fun List<NormalizedLandmark>.toPoints(): List<NormalizedPoint> {
        return map { NormalizedPoint(it.x(), it.y(), it.z()) }
    }

    override fun close() {
        hands.close()
        pose.close()
        face.close()
    }

    private data class FrameObservation(
        val frame: com.example.srt_app.ml.HolisticFrame,
        val wrist: NormalizedPoint?,
    )

    private data class LandmarkerTimings(
        var handNs: Long = 0L,
        var poseNs: Long = 0L,
        var faceNs: Long = 0L,
    )

    private fun Long.toMilliseconds(): Long = TimeUnit.NANOSECONDS.toMillis(this)

    private fun baseOptions(asset: String): BaseOptions {
        return BaseOptions.builder()
            .setDelegate(Delegate.CPU)
            .setModelAssetPath(asset)
            .build()
    }

    private companion object {
        const val HAND_TASK = "hand_landmarker.task"
        const val POSE_TASK = "pose_landmarker_lite.task"
        const val FACE_TASK = "face_landmarker.task"
        const val DEFAULT_TARGET_FPS = 15.0
        const val PROGRESS_FRAME_INTERVAL = 10
    }
}
