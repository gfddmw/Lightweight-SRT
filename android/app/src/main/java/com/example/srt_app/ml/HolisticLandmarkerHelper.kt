package com.example.srt_app.ml

import android.content.Context
import android.os.SystemClock
import android.util.Log
import androidx.camera.core.ImageProxy
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult

class HolisticLandmarkerHelper(
    private val context: Context,
    var handDetectionConfidence: Float = DEFAULT_HAND_DETECTION_CONFIDENCE,
    private val listener: Listener,
) {
    private val taskSchedule = HolisticTaskSchedule()
    private val resultCoordinator = HolisticResultCoordinator()
    private val frameRepairer = CausalHolisticFrameRepairer()
    private val handActivityLatch = HandActivityLatch()
    private var handLandmarker: HandLandmarker? = null
    private var poseLandmarker: PoseLandmarker? = null
    private var faceLandmarker: FaceLandmarker? = null
    @Volatile private var recentHandsDetected = false
    @Volatile private var forceAuxiliaryRefresh = false
    private var lastTimestampMs = 0L
    private val pendingFrames = LinkedHashMap<Long, FrameMetadata>()
    private val poseSubmissionTimes = LinkedHashMap<Long, Long>()
    private val faceSubmissionTimes = LinkedHashMap<Long, Long>()
    @Volatile private var lastPoseInferenceTimeMs = 0L
    @Volatile private var lastFaceInferenceTimeMs = 0L

    init {
        setup()
    }

    fun setup() {
        close()
        taskSchedule.reset()
        try {
            handLandmarker = HandLandmarker.createFromOptions(
                context,
                HandLandmarker.HandLandmarkerOptions.builder()
                    .setBaseOptions(baseOptions(HAND_TASK))
                    .setRunningMode(RunningMode.LIVE_STREAM)
                    .setNumHands(2)
                    .setMinHandDetectionConfidence(handDetectionConfidence)
                    .setMinHandPresenceConfidence(handDetectionConfidence)
                    .setMinTrackingConfidence(handDetectionConfidence)
                    .setResultListener(this::onHandResult)
                    .setErrorListener(this::onTaskError)
                    .build(),
            )
            poseLandmarker = PoseLandmarker.createFromOptions(
                context,
                PoseLandmarker.PoseLandmarkerOptions.builder()
                    .setBaseOptions(baseOptions(POSE_TASK))
                    .setRunningMode(RunningMode.LIVE_STREAM)
                    .setNumPoses(1)
                    .setMinPoseDetectionConfidence(AUXILIARY_DETECTION_CONFIDENCE)
                    .setMinPosePresenceConfidence(AUXILIARY_DETECTION_CONFIDENCE)
                    .setMinTrackingConfidence(AUXILIARY_DETECTION_CONFIDENCE)
                    .setResultListener(this::onPoseResult)
                    .setErrorListener(this::onTaskError)
                    .build(),
            )
            faceLandmarker = FaceLandmarker.createFromOptions(
                context,
                FaceLandmarker.FaceLandmarkerOptions.builder()
                    .setBaseOptions(baseOptions(FACE_TASK))
                    .setRunningMode(RunningMode.LIVE_STREAM)
                    .setNumFaces(1)
                    .setMinFaceDetectionConfidence(AUXILIARY_DETECTION_CONFIDENCE)
                    .setMinFacePresenceConfidence(AUXILIARY_DETECTION_CONFIDENCE)
                    .setMinTrackingConfidence(AUXILIARY_DETECTION_CONFIDENCE)
                    .setResultListener(this::onFaceResult)
                    .setErrorListener(this::onTaskError)
                    .build(),
            )
        } catch (error: Throwable) {
            close()
            Log.e(TAG, "Unable to initialize holistic landmark tasks", error)
            listener.onError(error.message ?: "Holistic landmarker initialization failed")
        }
    }

    fun detectLiveStream(imageProxy: ImageProxy) {
        val hands = handLandmarker
        val pose = poseLandmarker
        val face = faceLandmarker
        if (hands == null || pose == null || face == null) {
            imageProxy.close()
            return
        }
        var proxyClosed = false
        try {
            val rotationDegrees = imageProxy.imageInfo.rotationDegrees
            val cropRect = imageProxy.cropRect
            val cropLeft = cropRect.left
            val cropTop = cropRect.top
            val cropRight = cropRect.right
            val cropBottom = cropRect.bottom
            val bitmap = imageProxy.toBitmap()
            imageProxy.close()
            proxyClosed = true
            val timestamp = synchronized(this) {
                maxOf(SystemClock.uptimeMillis(), lastTimestampMs + 1).also {
                    lastTimestampMs = it
                }
            }
            val started = SystemClock.uptimeMillis()
            val decision = taskSchedule.next(forceAuxiliaryRefresh)
            if (forceAuxiliaryRefresh) forceAuxiliaryRefresh = false
            val options = ImageProcessingOptions.builder()
                .setRotationDegrees(rotationDegrees)
                .build()
            recordFrame(
                timestamp,
                FrameMetadata(
                    submittedAtMs = started,
                    frameIndex = decision.frameIndex,
                    inputWidth = bitmap.width,
                    inputHeight = bitmap.height,
                    rotationDegrees = rotationDegrees,
                    cropLeft = cropLeft,
                    cropTop = cropTop,
                    cropRight = cropRight,
                    cropBottom = cropBottom,
                ),
            )
            if (recentHandsDetected && decision.runPose) {
                recordSubmission(poseSubmissionTimes, timestamp, started)
                pose.detectAsync(BitmapImageBuilder(bitmap).build(), options, timestamp)
            }
            if (recentHandsDetected && decision.runFace) {
                recordSubmission(faceSubmissionTimes, timestamp, started)
                face.detectAsync(BitmapImageBuilder(bitmap).build(), options, timestamp)
            }
            hands.detectAsync(BitmapImageBuilder(bitmap).build(), options, timestamp)
        } catch (error: Throwable) {
            if (!proxyClosed) imageProxy.close()
            Log.e(TAG, "Holistic frame submission failed", error)
            listener.onError(error.message ?: "Holistic frame submission failed")
        }
    }

    private fun onHandResult(result: HandLandmarkerResult, input: MPImage) {
        try {
            val timestamp = result.timestampMs()
            val metadata = takeFrame(timestamp) ?: return
            val handTime = SystemClock.uptimeMillis() - metadata.submittedAtMs
            val assignedHands = assignHands(result)
            val leftHand = assignedHands.left
            val rightHand = assignedHands.right
            val handsDetected = leftHand != null || rightHand != null
            handActivityLatch.observe(timestamp, handsDetected)
            if (handsDetected && !recentHandsDetected) forceAuxiliaryRefresh = true
            if (!handsDetected) forceAuxiliaryRefresh = false
            recentHandsDetected = handsDetected
            val coordinated = resultCoordinator.assemble(timestamp, leftHand, rightHand)
            val repaired = frameRepairer.repair(timestamp, coordinated.frame)
            if (metadata.frameIndex % PERF_LOG_INTERVAL == 0L) {
                Log.d(
                    PERF_TAG,
                    "landmarks frame=${metadata.frameIndex} total_ms=$handTime " +
                        "hand_ms=$handTime pose_ms=$lastPoseInferenceTimeMs " +
                        "face_ms=$lastFaceInferenceTimeMs hands=$recentHandsDetected " +
                        "input=${metadata.inputWidth}x${metadata.inputHeight} " +
                        "crop=${metadata.cropLeft},${metadata.cropTop}-" +
                        "${metadata.cropRight},${metadata.cropBottom} " +
                        "rotation=${metadata.rotationDegrees} " +
                        "pose_age_ms=${age(timestamp, coordinated.poseTimestampMs)} " +
                        "face_age_ms=${age(timestamp, coordinated.faceTimestampMs)}",
                )
            }
            listener.onResults(
                ResultBundle(
                    frame = repaired.frame,
                    handResult = result,
                    trackingWrist = repaired.wrist,
                    observedHands = repaired.observedHands,
                    timestampMs = timestamp,
                    inferenceTimeMs = handTime,
                    handInferenceTimeMs = handTime,
                    poseInferenceTimeMs = lastPoseInferenceTimeMs,
                    faceInferenceTimeMs = lastFaceInferenceTimeMs,
                    inputWidth = metadata.inputWidth,
                    inputHeight = metadata.inputHeight,
                    rotationDegrees = metadata.rotationDegrees,
                    cropLeft = metadata.cropLeft,
                    cropTop = metadata.cropTop,
                    cropRight = metadata.cropRight,
                    cropBottom = metadata.cropBottom,
                )
            )
        } finally {
            input.close()
        }
    }

    private fun onPoseResult(result: PoseLandmarkerResult, input: MPImage) {
        try {
            val timestamp = result.timestampMs()
            lastPoseInferenceTimeMs = elapsedSubmission(poseSubmissionTimes, timestamp)
            resultCoordinator.updatePose(
                timestamp,
                result.landmarks().firstOrNull()?.toPoints(),
            )
        } finally {
            input.close()
        }
    }

    private fun onFaceResult(result: FaceLandmarkerResult, input: MPImage) {
        try {
            val timestamp = result.timestampMs()
            lastFaceInferenceTimeMs = elapsedSubmission(faceSubmissionTimes, timestamp)
            resultCoordinator.updateFace(
                timestamp,
                result.faceLandmarks().firstOrNull()?.toPoints(),
            )
        } finally {
            input.close()
        }
    }

    private fun onTaskError(error: RuntimeException) {
        Log.e(TAG, "MediaPipe live stream task failed", error)
        listener.onError(error.message ?: "MediaPipe live stream task failed")
    }

    fun close() {
        handLandmarker?.close()
        poseLandmarker?.close()
        faceLandmarker?.close()
        handLandmarker = null
        poseLandmarker = null
        faceLandmarker = null
        recentHandsDetected = false
        forceAuxiliaryRefresh = false
        resultCoordinator.reset()
        frameRepairer.reset()
        handActivityLatch.reset()
        synchronized(this) {
            pendingFrames.clear()
            poseSubmissionTimes.clear()
            faceSubmissionTimes.clear()
        }
    }

    fun resetSequenceState() {
        frameRepairer.reset()
        resultCoordinator.reset()
    }

    fun isHandTrackingActive(timestampMs: Long = SystemClock.uptimeMillis()): Boolean {
        return handActivityLatch.isActive(timestampMs)
    }

    private fun baseOptions(asset: String): BaseOptions {
        return BaseOptions.builder()
            .setDelegate(Delegate.CPU)
            .setModelAssetPath(asset)
            .build()
    }

    private fun assignHands(result: HandLandmarkerResult): AssignedSignerHands {
        return assignSignerHands(
            candidates = result.landmarks().mapIndexed { index, landmarks ->
                LabeledHandLandmarks(
                    label = result.handedness().getOrNull(index)
                        ?.firstOrNull()
                        ?.categoryName()
                        .orEmpty(),
                    points = landmarks.toPoints(),
                )
            },
            inputMirrored = false,
        )
    }

    private fun List<NormalizedLandmark>.toPoints(): List<NormalizedPoint> {
        return map { landmark ->
            NormalizedPoint(landmark.x(), landmark.y(), landmark.z())
        }
    }

    @Synchronized
    private fun recordFrame(timestampMs: Long, metadata: FrameMetadata) {
        pendingFrames[timestampMs] = metadata
        while (pendingFrames.size > MAX_PENDING_FRAMES) {
            val oldest = pendingFrames.keys.first()
            pendingFrames.remove(oldest)
            poseSubmissionTimes.remove(oldest)
            faceSubmissionTimes.remove(oldest)
        }
    }

    @Synchronized
    private fun takeFrame(timestampMs: Long): FrameMetadata? {
        return pendingFrames.remove(timestampMs)
    }

    @Synchronized
    private fun recordSubmission(
        submissions: MutableMap<Long, Long>,
        timestampMs: Long,
        startedAtMs: Long,
    ) {
        submissions[timestampMs] = startedAtMs
    }

    @Synchronized
    private fun elapsedSubmission(
        submissions: MutableMap<Long, Long>,
        timestampMs: Long,
    ): Long {
        val startedAt = submissions.remove(timestampMs) ?: return 0L
        return SystemClock.uptimeMillis() - startedAt
    }

    private fun age(timestampMs: Long, sourceTimestampMs: Long?): Long {
        return sourceTimestampMs?.let { timestampMs - it } ?: -1L
    }

    private data class FrameMetadata(
        val submittedAtMs: Long,
        val frameIndex: Long,
        val inputWidth: Int,
        val inputHeight: Int,
        val rotationDegrees: Int,
        val cropLeft: Int,
        val cropTop: Int,
        val cropRight: Int,
        val cropBottom: Int,
    )

    data class ResultBundle(
        val frame: HolisticFrame,
        val handResult: HandLandmarkerResult,
        val trackingWrist: NormalizedPoint?,
        val observedHands: Boolean,
        val timestampMs: Long,
        val inferenceTimeMs: Long,
        val handInferenceTimeMs: Long,
        val poseInferenceTimeMs: Long,
        val faceInferenceTimeMs: Long,
        val inputWidth: Int,
        val inputHeight: Int,
        val rotationDegrees: Int,
        val cropLeft: Int,
        val cropTop: Int,
        val cropRight: Int,
        val cropBottom: Int,
    )

    interface Listener {
        fun onResults(result: ResultBundle)
        fun onError(message: String)
    }

    private companion object {
        const val TAG = "HolisticLandmarker"
        const val PERF_TAG = "SRTPerf"
        const val HAND_TASK = "hand_landmarker.task"
        const val POSE_TASK = "pose_landmarker_lite.task"
        const val FACE_TASK = "face_landmarker.task"
        const val DEFAULT_HAND_DETECTION_CONFIDENCE = 0.5f
        const val AUXILIARY_DETECTION_CONFIDENCE = 0.5f
        const val MAX_PENDING_FRAMES = 12
        const val PERF_LOG_INTERVAL = 15L
    }
}
