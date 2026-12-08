package com.example.srt_app.evaluation

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.os.SystemClock
import com.example.srt_app.ml.HolisticFrameAssembler
import com.example.srt_app.ml.AndroidFrontEnd
import com.example.srt_app.ml.HandIdentityTracker
import com.example.srt_app.ml.CSL_DAILY_POINT_COUNT
import com.example.srt_app.ml.HolisticResultCoordinator
import com.example.srt_app.ml.HolisticTaskSchedule
import com.example.srt_app.ml.LabeledHandLandmarks
import com.example.srt_app.ml.NormalizedPoint
import com.example.srt_app.ml.evaluation.HolisticEvaluationSession
import com.example.srt_app.ml.evaluation.HolisticFeature
import com.example.srt_app.ml.evaluation.HolisticFeatureFile
import com.example.srt_app.ml.evaluation.OfflineAlignedSequenceSession
import com.example.srt_app.ml.evaluation.VideoSequenceMode
import com.google.mediapipe.framework.image.MPImage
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
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.concurrent.TimeUnit

internal data class VideoPipelineResult(
    val modelInputs: List<FloatArray>,
    val decodedFrames: Int,
    val sampledFrames: Int,
    val videoDurationMs: Long,
    val handDetectedFrames: Int,
    val leftHandDetectedFrames: Int,
    val rightHandDetectedFrames: Int,
    val twoHandsDetectedFrames: Int,
    val handednessConflictFrames: Int,
    val handLandmarkerFrames: Int,
    val poseLandmarkerFrames: Int,
    val faceLandmarkerFrames: Int,
    val droppedShortSegments: Int,
    val preprocessingMs: Long,
    val videoDecodeMs: Long,
    val codecWaitMs: Long,
    val planeCopyMs: Long,
    val yuvConversionMs: Long,
    val bitmapAllocationMs: Long,
    val resizeMs: Long,
    val handLandmarkerMs: Long,
    val poseLandmarkerMs: Long,
    val faceLandmarkerMs: Long,
    val resamplingMs: Long,
    val endpointDetectionMs: Long,
    val rawFeature: HolisticFeature?,
    val modelFeature: HolisticFeature?,
    val canonicalFrames: List<CanonicalFrameFingerprint>?,
)

internal data class CanonicalFrameFingerprint(
    val timestampUs: Long,
    val sha256: String,
    val width: Int,
    val height: Int,
)

/** Synchronous replay of the app's MediaPipe-to-sequence path for prerecorded clips. */
internal class CslDailyVideoPipeline(
    context: Context,
    handDetectionConfidence: Float = DEFAULT_HAND_DETECTION_CONFIDENCE,
    handPresenceConfidence: Float = handDetectionConfidence,
    handTrackingConfidence: Float = handDetectionConfidence,
    private val frontEnd: AndroidFrontEnd = AndroidFrontEnd.THREE_TASKS,
    private val targetFps: Double = DEFAULT_TARGET_FPS,
    private val sequenceMode: VideoSequenceMode = VideoSequenceMode.ENDPOINT,
    private val poseInterval: Int = DEFAULT_POSE_INTERVAL,
    private val faceInterval: Int = DEFAULT_FACE_INTERVAL,
    private val dumpFeatures: Boolean = false,
    private val reportProgress: (String) -> Unit = {},
) : Closeable {
    private val integratedLandmarker = createVariantFrameLandmarker(
        context = context,
        frontEnd = frontEnd,
        handConfidence = handPresenceConfidence,
    )
    private val hands = if (integratedLandmarker != null) {
        null
    } else {
        HandLandmarker.createFromOptions(
            context,
            HandLandmarker.HandLandmarkerOptions.builder()
                .setBaseOptions(baseOptions(HAND_TASK))
                .setRunningMode(RunningMode.VIDEO)
                .setNumHands(2)
                .setMinHandDetectionConfidence(handDetectionConfidence)
                .setMinHandPresenceConfidence(handPresenceConfidence)
                .setMinTrackingConfidence(handTrackingConfidence)
                .build(),
        )
    }
    private val pose = if (integratedLandmarker != null) {
        null
    } else {
        PoseLandmarker.createFromOptions(
            context,
            PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(baseOptions(POSE_TASK))
                .setRunningMode(RunningMode.VIDEO)
                .setNumPoses(1)
                .setMinPoseDetectionConfidence(AUXILIARY_DETECTION_CONFIDENCE)
                .setMinPosePresenceConfidence(AUXILIARY_DETECTION_CONFIDENCE)
                .setMinTrackingConfidence(AUXILIARY_DETECTION_CONFIDENCE)
                .build(),
        )
    }
    private val face = if (integratedLandmarker != null) {
        null
    } else {
        FaceLandmarker.createFromOptions(
            context,
            FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(baseOptions(FACE_TASK))
                .setRunningMode(RunningMode.VIDEO)
                .setNumFaces(1)
                .setMinFaceDetectionConfidence(AUXILIARY_DETECTION_CONFIDENCE)
                .setMinFacePresenceConfidence(AUXILIARY_DETECTION_CONFIDENCE)
                .setMinTrackingConfidence(AUXILIARY_DETECTION_CONFIDENCE)
                .build(),
        )
    }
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
        val schedule = HolisticTaskSchedule(
            poseInterval = poseInterval,
            faceInterval = faceInterval,
        )
        val coordinator = HolisticResultCoordinator(HolisticFrameAssembler())
        val handIdentityTracker = HandIdentityTracker()
        val decoder = SequentialMediaCodecVideoDecoder(
            targetFps = targetFps,
            frameInputPath = frontEnd.frameInputPath,
            materializeBitmapForFingerprint = dumpFeatures,
            reportProgress = reportProgress,
        )
        val landmarkerTimings = LandmarkerTimings()
        val outputs = mutableListOf<FloatArray>()
        val rawFrames = if (dumpFeatures) mutableListOf<FloatArray>() else null
        val canonicalFrames = if (dumpFeatures) {
            mutableListOf<CanonicalFrameFingerprint>()
        } else {
            null
        }
        var handDetectedFrames = 0
        var leftHandDetectedFrames = 0
        var rightHandDetectedFrames = 0
        var twoHandsDetectedFrames = 0
        var handednessConflictFrames = 0
        var recentHandsDetected = false
        var forceAuxiliaryRefresh = false
        val clipTimestampOffsetMs = nextMediaPipeTimestampMs
        reportProgress(
            "video_decode event=start target_fps=$targetFps " +
                "sequence_mode=${sequenceMode.manifestName} file=${video.name}",
        )
        val decodeResult = decoder.decode(video) {
                image,
                fingerprintBitmap,
                localTimestampUs,
                decodedFrames,
                sampledFrames,
                decodeElapsedNs,
                rotationDegrees,
            ->
            val localTimestampMs = localTimestampUs / MICROSECONDS_PER_MILLISECOND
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
            canonicalFrames?.add(
                canonicalFrameFingerprint(
                    requireNotNull(fingerprintBitmap) {
                        "feature dumping requires a materialized fingerprint bitmap"
                    },
                    rotationDegrees,
                    localTimestampUs,
                ),
            )
            val observation = detectFrame(
                image = image,
                options = options,
                taskTimestampMs = taskTimestampMs,
                decision = schedule.next(forceAuxiliaryRefresh),
                recentHandsDetected = recentHandsDetected,
                coordinator = coordinator,
                handIdentityTracker = handIdentityTracker,
                timings = landmarkerTimings,
            )
            if (sampledFrames == 1) {
                reportProgress("video_frame phase=mediapipe event=complete sampled_frames=1")
            }
            if (observation.wrist != null) handDetectedFrames += 1
            if (observation.leftHandDetected) leftHandDetectedFrames += 1
            if (observation.rightHandDetected) rightHandDetectedFrames += 1
            if (observation.leftHandDetected && observation.rightHandDetected) {
                twoHandsDetectedFrames += 1
            }
            if (observation.handednessConflictResolved) handednessConflictFrames += 1
            rawFrames?.add(observation.frame.joints.copyOf())
            forceAuxiliaryRefresh = observation.wrist != null && !recentHandsDetected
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
                        "left_hand_frames=$leftHandDetectedFrames " +
                        "right_hand_frames=$rightHandDetectedFrames " +
                        "two_hands_frames=$twoHandsDetectedFrames " +
                        "handedness_conflict_frames=$handednessConflictFrames " +
                        "resampling_ms=${resamplingNs.toMilliseconds()} " +
                        "endpoint_detection_ms=${endpointNs.toMilliseconds()}",
                )
            }
        }
        outputs += endpointSession?.finish() ?: requireNotNull(alignedSession).finish()
        require(decodeResult.decodedFrames > 0) { "video decoder produced no frames" }
        require(decodeResult.sampledFrames > 0) { "video sampler produced no frames" }
        if (dumpFeatures) {
            require(sequenceMode == VideoSequenceMode.WHOLE_CLIP_ALIGNED) {
                "feature dumping requires whole_clip_aligned sequence mode"
            }
            require(outputs.size == 1) {
                "feature dumping requires exactly one model-ready sequence"
            }
        }
        val rawFeature = rawFrames?.let(HolisticFeatureFile::fromFrameMajor)
        val modelFeature = if (dumpFeatures) {
            val values = outputs.single()
            val frameCount = values.size / (CHANNEL_COUNT * CSL_DAILY_POINT_COUNT)
            require(frameCount * CHANNEL_COUNT * CSL_DAILY_POINT_COUNT == values.size)
            HolisticFeature(frameCount, CSL_DAILY_POINT_COUNT, values.copyOf())
        } else {
            null
        }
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
            videoDurationMs = decodeResult.durationMs,
            handDetectedFrames = handDetectedFrames,
            leftHandDetectedFrames = leftHandDetectedFrames,
            rightHandDetectedFrames = rightHandDetectedFrames,
            twoHandsDetectedFrames = twoHandsDetectedFrames,
            handednessConflictFrames = handednessConflictFrames,
            handLandmarkerFrames = landmarkerTimings.handFrames,
            poseLandmarkerFrames = landmarkerTimings.poseFrames,
            faceLandmarkerFrames = landmarkerTimings.faceFrames,
            droppedShortSegments = endpointSession?.droppedShortSegments ?: 0,
            preprocessingMs = SystemClock.elapsedRealtime() - startedAt,
            videoDecodeMs = decodeResult.decodeElapsedNs.toMilliseconds(),
            codecWaitMs = decodeResult.stageTimings.codecWaitNs.toMilliseconds(),
            planeCopyMs = decodeResult.stageTimings.planeCopyNs.toMilliseconds(),
            yuvConversionMs = decodeResult.stageTimings.yuvConversionNs.toMilliseconds(),
            bitmapAllocationMs = decodeResult.stageTimings.bitmapAllocationNs.toMilliseconds(),
            resizeMs = decodeResult.stageTimings.resizeNs.toMilliseconds(),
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
            rawFeature = rawFeature,
            modelFeature = modelFeature,
            canonicalFrames = canonicalFrames?.toList(),
        )
    }

    private fun canonicalFrameFingerprint(
        bitmap: Bitmap,
        rotationDegrees: Int,
        presentationTimeUs: Long,
    ): CanonicalFrameFingerprint {
        val normalizedRotation = ((rotationDegrees % 360) + 360) % 360
        require(normalizedRotation % 90 == 0)
        val canonical = if (normalizedRotation == 0) {
            bitmap
        } else {
            val matrix = Matrix().apply { postRotate(normalizedRotation.toFloat()) }
            Bitmap.createBitmap(
                bitmap, 0, 0, bitmap.width, bitmap.height, matrix, false,
            )
        }
        try {
            val digest = MessageDigest.getInstance("SHA-256")
            digest.update(
                ByteBuffer.allocate(2 * Int.SIZE_BYTES)
                    .order(ByteOrder.LITTLE_ENDIAN)
                    .putInt(canonical.width)
                    .putInt(canonical.height)
                    .array(),
            )
            val pixels = IntArray(canonical.width)
            val row = ByteArray(canonical.width * 3)
            for (y in 0 until canonical.height) {
                canonical.getPixels(pixels, 0, canonical.width, 0, y, canonical.width, 1)
                pixels.forEachIndexed { index, pixel ->
                    row[index * 3] = Color.red(pixel).toByte()
                    row[index * 3 + 1] = Color.green(pixel).toByte()
                    row[index * 3 + 2] = Color.blue(pixel).toByte()
                }
                digest.update(row)
            }
            return CanonicalFrameFingerprint(
                timestampUs = presentationTimeUs,
                sha256 = digest.digest().joinToString("") { byte -> "%02x".format(byte) },
                width = canonical.width,
                height = canonical.height,
            )
        } finally {
            if (canonical !== bitmap) canonical.recycle()
        }
    }

    private fun detectFrame(
        image: MPImage,
        options: ImageProcessingOptions,
        taskTimestampMs: Long,
        decision: com.example.srt_app.ml.HolisticTaskDecision,
        recentHandsDetected: Boolean,
        coordinator: HolisticResultCoordinator,
        handIdentityTracker: HandIdentityTracker,
        timings: LandmarkerTimings,
    ): FrameObservation {
        integratedLandmarker?.let { landmarker ->
            val result = landmarker.detect(image, options, taskTimestampMs)
            timings.handFrames += 1
            timings.poseFrames += 1
            timings.faceFrames += 1
            timings.handNs += result.elapsedNs
            val frame = HolisticFrameAssembler().assemble(
                pose = result.pose,
                leftHand = result.leftHand,
                rightHand = result.rightHand,
                face = result.face,
            )
            return FrameObservation(
                frame = frame,
                wrist = result.leftHand?.firstOrNull()
                    ?: result.rightHand?.firstOrNull(),
                leftHandDetected = result.leftHand != null,
                rightHandDetected = result.rightHand != null,
                handednessConflictResolved = false,
            )
        }
        run {
            if (decision.runPose) {
                val startedAt = SystemClock.elapsedRealtimeNanos()
                val result = requireNotNull(pose).detectForVideo(
                    image,
                    options,
                    taskTimestampMs,
                )
                timings.poseFrames += 1
                timings.poseNs += SystemClock.elapsedRealtimeNanos() - startedAt
                val posePoints = result.landmarks().firstOrNull()?.toPoints()
                handIdentityTracker.updatePose(taskTimestampMs, posePoints)
                coordinator.updatePose(
                    taskTimestampMs,
                    posePoints,
                )
            }
            if (recentHandsDetected && decision.runFace) {
                val startedAt = SystemClock.elapsedRealtimeNanos()
                val result = requireNotNull(face).detectForVideo(
                    image,
                    options,
                    taskTimestampMs,
                )
                timings.faceFrames += 1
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
            val handResult = requireNotNull(hands).detectForVideo(
                image,
                options,
                taskTimestampMs,
            )
            timings.handFrames += 1
            timings.handNs += SystemClock.elapsedRealtimeNanos() - handStartedAt
            if (taskTimestampMs == 0L) {
                reportProgress("video_frame phase=hand_landmarker event=complete sampled_frames=1")
            }
            val assignedHands = assignHands(
                result = handResult,
                timestampMs = taskTimestampMs,
                handIdentityTracker = handIdentityTracker,
            )
            val leftHand = assignedHands.left
            val rightHand = assignedHands.right
            val coordinated = coordinator.assemble(taskTimestampMs, leftHand, rightHand)
            val trackingWrist = leftHand?.firstOrNull() ?: rightHand?.firstOrNull()
            return FrameObservation(
                frame = coordinated.frame,
                wrist = trackingWrist,
                leftHandDetected = leftHand != null,
                rightHandDetected = rightHand != null,
                handednessConflictResolved = assignedHands.conflictResolved,
            )
        }
    }

    private fun assignHands(
        result: com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult,
        timestampMs: Long,
        handIdentityTracker: HandIdentityTracker,
    ) = handIdentityTracker.assign(
        timestampMs = timestampMs,
        candidates = result.landmarks().mapIndexed { index, landmarks ->
            val handedness = result.handedness().getOrNull(index)?.firstOrNull()
            LabeledHandLandmarks(
                label = handedness?.categoryName().orEmpty(),
                points = landmarks.toPoints(),
                handednessScore = handedness?.score() ?: 0.0f,
            )
        },
        inputMirrored = false,
    )

    private fun List<NormalizedLandmark>.toPoints(): List<NormalizedPoint> {
        return map { NormalizedPoint(it.x(), it.y(), it.z()) }
    }

    override fun close() {
        integratedLandmarker?.close()
        hands?.close()
        pose?.close()
        face?.close()
    }

    private data class FrameObservation(
        val frame: com.example.srt_app.ml.HolisticFrame,
        val wrist: NormalizedPoint?,
        val leftHandDetected: Boolean,
        val rightHandDetected: Boolean,
        val handednessConflictResolved: Boolean,
    )

    private data class LandmarkerTimings(
        var handNs: Long = 0L,
        var poseNs: Long = 0L,
        var faceNs: Long = 0L,
        var handFrames: Int = 0,
        var poseFrames: Int = 0,
        var faceFrames: Int = 0,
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
        const val DEFAULT_POSE_INTERVAL = 3
        const val DEFAULT_FACE_INTERVAL = 5
        const val DEFAULT_HAND_DETECTION_CONFIDENCE = 0.5f
        const val AUXILIARY_DETECTION_CONFIDENCE = 0.5f
        const val PROGRESS_FRAME_INTERVAL = 10
        const val CHANNEL_COUNT = 3
        const val MICROSECONDS_PER_MILLISECOND = 1_000L
    }
}
