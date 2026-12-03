package com.example.srt_app.ml

import android.content.Context
import android.os.SystemClock
import android.util.Log
import androidx.camera.core.ImageProxy
import com.example.srt_app.camera.CameraLandmarkerDelegate
import com.example.srt_app.camera.CameraInputFormat
import com.example.srt_app.camera.LatestFrameSlot
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.ByteBufferImageBuilder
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
import java.io.File
import java.util.concurrent.Executor

class HolisticLandmarkerHelper(
    private val context: Context,
    var handDetectionConfidence: Float = DEFAULT_HAND_DETECTION_CONFIDENCE,
    private val cameraActiveFramesPerSecond: Double = DEFAULT_CAMERA_ACTIVE_FPS,
    private val cameraForceActive: Boolean = false,
    private val cameraDelegate: CameraLandmarkerDelegate = CameraLandmarkerDelegate.GPU,
    private val cameraImageCaptureEnabled: Boolean = true,
    private val cameraForce30Fps: Boolean = false,
    private val cameraInputFormat: CameraInputFormat = CameraInputFormat.RGBA,
    private val cameraOwnerExecutor: Executor = Executor { command -> command.run() },
    private val enableLiveTrace: Boolean = false,
    private val listener: Listener,
) {
    private val taskSchedule = HolisticTaskSchedule()
    private val resultCoordinator = HolisticResultCoordinator()
    private val frameAssembler = HolisticFrameAssembler()
    private val frameRepairer = CausalHolisticFrameRepairer()
    private val handActivityLatch = HandActivityLatch()
    private val handIdentityTracker = HandIdentityTracker()
    private val pendingIntegratedFrames = LatestFrameSlot<PendingCameraFrame>()
    private val cameraLiveTrace = CameraLiveTrace(
        File(context.filesDir, CAMERA_LIVE_TRACE_PATH),
        sessionAttributes = mapOf(
            "active_fps" to cameraActiveFramesPerSecond,
            "force_active" to cameraForceActive,
            "delegate" to cameraDelegate.launchName,
            "image_capture_enabled" to cameraImageCaptureEnabled,
            "force_camera_30fps" to cameraForce30Fps,
            "front_end" to CameraHolisticBackendFactory.frontEndName,
            "input_format" to cameraInputFormat.launchName,
            "hand_detection_confidence" to handDetectionConfidence,
        ),
        enabled = enableLiveTrace,
    )
    private var activeDelegate: CameraLandmarkerDelegate = cameraDelegate
    private var integratedHolisticBackend: CameraHolisticBackend? = null
    private var integratedInFlight = false
    private var integratedInFlightInput: MPImage? = null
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
        setupWithDelegate(cameraDelegate, allowCpuFallback = cameraDelegate == CameraLandmarkerDelegate.GPU)
    }

    private fun setupWithDelegate(
        delegate: CameraLandmarkerDelegate,
        allowCpuFallback: Boolean,
    ) {
        closeBackends()
        taskSchedule.reset()
        activeDelegate = delegate
        try {
            integratedHolisticBackend = CameraHolisticBackendFactory.create(
                context = context,
                handConfidence = handDetectionConfidence,
                delegate = delegate,
                resultListener = { result, input ->
                    cameraOwnerExecutor.execute {
                        onIntegratedHolisticResult(result, input)
                    }
                },
                errorListener = { error ->
                    cameraOwnerExecutor.execute {
                        onIntegratedTaskError(error)
                    }
                },
            )
            if (integratedHolisticBackend != null) return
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
            closeBackends()
            if (allowCpuFallback && delegate == CameraLandmarkerDelegate.GPU) {
                Log.w(TAG, "GPU delegate initialization failed; falling back to CPU", error)
                setupWithDelegate(CameraLandmarkerDelegate.CPU, allowCpuFallback = false)
                return
            }
            cameraLiveTrace.recordError(
                stage = "initialization",
                message = error.message ?: error.javaClass.simpleName,
            )
            Log.e(TAG, "Unable to initialize holistic landmark tasks", error)
            listener.onError(error.message ?: "Holistic landmarker initialization failed")
        }
    }

    fun detectLiveStream(
        imageProxy: ImageProxy,
        analyzerStartedAtNs: Long,
    ) {
        val captureTimestampNs = imageProxy.imageInfo.timestamp
        cameraLiveTrace.recordFrameAdmission(
            captureTimestampNs = captureTimestampNs,
            slotDepth = pendingIntegratedFrames.depth,
        )
        if (integratedHolisticBackend != null && integratedInFlight) {
            val pending = PendingCameraFrame(imageProxy, analyzerStartedAtNs)
            val replaced = pendingIntegratedFrames.offer(pending)
            if (replaced != null) {
                val replacedCaptureTimestampNs = replaced.imageProxy.imageInfo.timestamp
                cameraLiveTrace.recordFrameReplacement(
                    captureTimestampNs = captureTimestampNs,
                    replacedCaptureTimestampNs = replacedCaptureTimestampNs,
                    slotDepth = pendingIntegratedFrames.depth,
                )
                replaced.imageProxy.close()
                cameraLiveTrace.recordFrameClose(
                    captureTimestampNs = replacedCaptureTimestampNs,
                    reason = "replaced",
                    slotDepth = pendingIntegratedFrames.depth,
                )
            }
            return
        }
        submitLiveStream(imageProxy, analyzerStartedAtNs)
    }

    private fun submitLiveStream(
        imageProxy: ImageProxy,
        analyzerStartedAtNs: Long,
    ) {
        val hands = handLandmarker
        val pose = poseLandmarker
        val face = faceLandmarker
        val integrated = integratedHolisticBackend
        val captureTimestampNs = imageProxy.imageInfo.timestamp
        if (integrated == null && (hands == null || pose == null || face == null)) {
            imageProxy.close()
            cameraLiveTrace.recordFrameClose(
                captureTimestampNs = captureTimestampNs,
                reason = "backend_unavailable",
                slotDepth = pendingIntegratedFrames.depth,
            )
            return
        }
        var proxyClosed = false
        var integratedSubmissionFailed = false
        try {
            val cameraDeliveryAgeMs = nanosToMillis(
                (analyzerStartedAtNs - imageProxy.imageInfo.timestamp).coerceAtLeast(0L),
            )
            val materializationStartedAtNs = SystemClock.elapsedRealtimeNanos()
            val rotationDegrees = imageProxy.imageInfo.rotationDegrees
            val cropRect = imageProxy.cropRect
            val cropLeft = cropRect.left
            val cropTop = cropRect.top
            val cropRight = cropRect.right
            val cropBottom = cropRect.bottom
            val frameInput = cameraFrameInput(imageProxy)
            val materializationMs = nanosToMillis(
                SystemClock.elapsedRealtimeNanos() - materializationStartedAtNs,
            )
            val taskSubmissionStartedAtNs = SystemClock.elapsedRealtimeNanos()
            val captureAgeMs = nanosToMillis(
                (taskSubmissionStartedAtNs - imageProxy.imageInfo.timestamp)
                    .coerceAtLeast(0L),
            )
            val analyzerToSubmitMs = nanosToMillis(
                (taskSubmissionStartedAtNs - analyzerStartedAtNs).coerceAtLeast(0L),
            )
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
                    inputWidth = frameInput.width,
                    inputHeight = frameInput.height,
                    rotationDegrees = rotationDegrees,
                    cropLeft = cropLeft,
                    cropTop = cropTop,
                    cropRight = cropRight,
                    cropBottom = cropBottom,
                    inputPath = frameInput.path,
                    materializationMs = materializationMs,
                    captureAgeMs = captureAgeMs,
                    captureTimestampNs = captureTimestampNs,
                ),
            )
            if (integrated != null) {
                integratedInFlight = true
                val input = frameInput.newMpImage()
                integratedInFlightInput = input
                cameraLiveTrace.recordFrameSubmission(
                    captureTimestampNs = captureTimestampNs,
                    frameIndex = decision.frameIndex,
                    slotDepth = pendingIntegratedFrames.depth,
                )
                integrated.detectAsync(input, options, timestamp)
            } else {
                cameraLiveTrace.recordFrameSubmission(
                    captureTimestampNs = captureTimestampNs,
                    frameIndex = decision.frameIndex,
                    slotDepth = pendingIntegratedFrames.depth,
                )
                if (decision.runPose) {
                    recordSubmission(poseSubmissionTimes, timestamp, started)
                    pose!!.detectAsync(frameInput.newMpImage(), options, timestamp)
                }
                if (recentHandsDetected && decision.runFace) {
                    recordSubmission(faceSubmissionTimes, timestamp, started)
                    face!!.detectAsync(frameInput.newMpImage(), options, timestamp)
                }
                hands!!.detectAsync(frameInput.newMpImage(), options, timestamp)
            }
            val taskSubmissionMs = nanosToMillis(
                SystemClock.elapsedRealtimeNanos() - taskSubmissionStartedAtNs,
            )
            if (decision.frameIndex % PERF_LOG_INTERVAL == 0L) {
                cameraLiveTrace.recordSubmission(
                    frameIndex = decision.frameIndex,
                    inputPath = frameInput.path,
                    materializationMs = materializationMs,
                    captureAgeMs = captureAgeMs,
                    cameraDeliveryAgeMs = cameraDeliveryAgeMs,
                    analyzerToSubmitMs = analyzerToSubmitMs,
                    taskSubmissionMs = taskSubmissionMs,
                    width = frameInput.width,
                    height = frameInput.height,
                )
                Log.d(
                    PERF_TAG,
                    "camera_submit frame=${decision.frameIndex} " +
                        "input_path=${frameInput.path} " +
                        "materialization_ms=$materializationMs " +
                        "capture_age_ms=$captureAgeMs " +
                        "camera_delivery_age_ms=$cameraDeliveryAgeMs " +
                        "analyzer_to_submit_ms=$analyzerToSubmitMs " +
                        "task_submission_ms=$taskSubmissionMs " +
                        "input=${frameInput.width}x${frameInput.height}",
                )
            }
        } catch (error: Throwable) {
            if (integrated != null) {
                integratedSubmissionFailed = true
                integratedInFlightInput?.close()
                integratedInFlightInput = null
                integratedInFlight = false
            }
            cameraLiveTrace.recordError(
                stage = "submission",
                message = error.message ?: error.javaClass.simpleName,
            )
            Log.e(TAG, "Holistic frame submission failed", error)
            listener.onError(error.message ?: "Holistic frame submission failed")
        } finally {
            if (!proxyClosed) {
                imageProxy.close()
                proxyClosed = true
                cameraLiveTrace.recordFrameClose(
                    captureTimestampNs = captureTimestampNs,
                    reason = "submitted",
                    slotDepth = pendingIntegratedFrames.depth,
                )
            }
            if (integratedSubmissionFailed) drainIntegratedFrame()
        }
    }

    private fun cameraFrameInput(imageProxy: ImageProxy): CameraFrameInput {
        val planes = imageProxy.planes
        val plane = planes.singleOrNull()
        if (
            plane != null && CameraRgbaInputLayout.isDirectlyConsumable(
                imageFormat = imageProxy.format,
                width = imageProxy.width,
                height = imageProxy.height,
                planeCount = planes.size,
                pixelStride = plane.pixelStride,
                rowStride = plane.rowStride,
                bufferRemaining = plane.buffer.remaining(),
            )
        ) {
            val source = plane.buffer.duplicate()
            return CameraFrameInput(
                path = CAMERA_INPUT_RGBA_BUFFER,
                width = imageProxy.width,
                height = imageProxy.height,
                newMpImage = {
                    val buffer = source.duplicate().apply { rewind() }
                    ByteBufferImageBuilder(
                        buffer,
                        imageProxy.width,
                        imageProxy.height,
                        MPImage.IMAGE_FORMAT_RGBA,
                    ).build()
                },
            )
        }
        val bitmap = imageProxy.toBitmap()
        return CameraFrameInput(
            path = CAMERA_INPUT_BITMAP_FALLBACK,
            width = bitmap.width,
            height = bitmap.height,
            newMpImage = { BitmapImageBuilder(bitmap).build() },
        )
    }

    private fun onHandResult(result: HandLandmarkerResult, input: MPImage) {
        try {
            val timestamp = result.timestampMs()
            val metadata = takeFrame(timestamp) ?: return
            cameraLiveTrace.recordFrameCallback(
                captureTimestampNs = metadata.captureTimestampNs,
                frameIndex = metadata.frameIndex,
                slotDepth = pendingIntegratedFrames.depth,
            )
            val handTime = SystemClock.uptimeMillis() - metadata.submittedAtMs
            val assignedHands = assignHands(result, timestamp)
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
                cameraLiveTrace.recordCompletion(metadata.frameIndex, handTime)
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
                    handLandmarks = listOfNotNull(leftHand, rightHand),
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

    private fun onIntegratedHolisticResult(result: CameraHolisticResult, input: MPImage) {
        try {
            val metadata = takeFrame(result.timestampMs) ?: return
            cameraLiveTrace.recordFrameCallback(
                captureTimestampNs = metadata.captureTimestampNs,
                frameIndex = metadata.frameIndex,
                slotDepth = pendingIntegratedFrames.depth,
            )
            val elapsedMs = SystemClock.uptimeMillis() - metadata.submittedAtMs
            val rawFrame = frameAssembler.assemble(
                pose = result.pose,
                leftHand = result.leftHand,
                rightHand = result.rightHand,
                face = result.face,
            )
            handActivityLatch.observe(result.timestampMs, rawFrame.hasHands)
            recentHandsDetected = rawFrame.hasHands
            val repaired = frameRepairer.repair(result.timestampMs, rawFrame)
            if (metadata.frameIndex % PERF_LOG_INTERVAL == 0L) {
                cameraLiveTrace.recordCompletion(metadata.frameIndex, elapsedMs)
                Log.d(
                    PERF_TAG,
                    "integrated_holistic frame=${metadata.frameIndex} total_ms=$elapsedMs " +
                        "hands=${rawFrame.hasHands} input=${metadata.inputWidth}x${metadata.inputHeight}",
                )
            }
            listener.onResults(
                ResultBundle(
                    frame = repaired.frame,
                    handLandmarks = listOfNotNull(result.leftHand, result.rightHand),
                    trackingWrist = repaired.wrist,
                    observedHands = repaired.observedHands,
                    timestampMs = result.timestampMs,
                    inferenceTimeMs = elapsedMs,
                    handInferenceTimeMs = elapsedMs,
                    poseInferenceTimeMs = 0L,
                    faceInferenceTimeMs = 0L,
                    inputWidth = metadata.inputWidth,
                    inputHeight = metadata.inputHeight,
                    rotationDegrees = metadata.rotationDegrees,
                    cropLeft = metadata.cropLeft,
                    cropTop = metadata.cropTop,
                    cropRight = metadata.cropRight,
                    cropBottom = metadata.cropBottom,
                ),
            )
        } finally {
            input.close()
            integratedInFlightInput = null
            integratedInFlight = false
            drainIntegratedFrame()
        }
    }

    private fun onIntegratedTaskError(error: RuntimeException) {
        integratedInFlightInput?.close()
        integratedInFlightInput = null
        integratedInFlight = false
        onTaskError(error)
        drainIntegratedFrame()
    }

    private fun drainIntegratedFrame() {
        val pending = pendingIntegratedFrames.take() ?: return
        submitLiveStream(pending.imageProxy, pending.analyzerStartedAtNs)
    }

    private fun onPoseResult(result: PoseLandmarkerResult, input: MPImage) {
        try {
            val timestamp = result.timestampMs()
            lastPoseInferenceTimeMs = elapsedSubmission(poseSubmissionTimes, timestamp)
            val posePoints = result.landmarks().firstOrNull()?.toPoints()
            handIdentityTracker.updatePose(timestamp, posePoints)
            resultCoordinator.updatePose(
                timestamp,
                posePoints,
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
        cameraLiveTrace.recordError(
            stage = "callback",
            message = error.message ?: error.javaClass.simpleName,
        )
        Log.e(TAG, "MediaPipe live stream task failed", error)
        listener.onError(error.message ?: "MediaPipe live stream task failed")
    }

    fun close() {
        closeBackends()
        cameraLiveTrace.close()
    }

    private fun closeBackends() {
        pendingIntegratedFrames.clear()?.let { pending ->
            val captureTimestampNs = pending.imageProxy.imageInfo.timestamp
            pending.imageProxy.close()
            cameraLiveTrace.recordFrameClose(
                captureTimestampNs = captureTimestampNs,
                reason = "shutdown",
                slotDepth = pendingIntegratedFrames.depth,
            )
        }
        integratedInFlightInput?.close()
        integratedInFlightInput = null
        integratedInFlight = false
        integratedHolisticBackend?.close()
        integratedHolisticBackend = null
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
        handIdentityTracker.reset()
        synchronized(this) {
            pendingFrames.clear()
            poseSubmissionTimes.clear()
            faceSubmissionTimes.clear()
        }
    }

    fun resetSequenceState() {
        frameRepairer.reset()
        resultCoordinator.reset()
        handIdentityTracker.reset()
    }

    fun isHandTrackingActive(timestampMs: Long = SystemClock.uptimeMillis()): Boolean {
        return handActivityLatch.isActive(timestampMs)
    }

    private fun baseOptions(asset: String): BaseOptions {
        return BaseOptions.builder()
            .setDelegate(
                when (activeDelegate) {
                    CameraLandmarkerDelegate.CPU -> Delegate.CPU
                    CameraLandmarkerDelegate.GPU -> Delegate.GPU
                },
            )
            .setModelAssetPath(asset)
            .build()
    }

    private fun assignHands(
        result: HandLandmarkerResult,
        timestampMs: Long,
    ): AssignedSignerHands {
        return handIdentityTracker.assign(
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
        val inputPath: String,
        val materializationMs: Long,
        val captureAgeMs: Long,
        val captureTimestampNs: Long,
    )

    private data class PendingCameraFrame(
        val imageProxy: ImageProxy,
        val analyzerStartedAtNs: Long,
    )

    private data class CameraFrameInput(
        val path: String,
        val width: Int,
        val height: Int,
        val newMpImage: () -> MPImage,
    )

    data class ResultBundle(
        val frame: HolisticFrame,
        val handLandmarks: List<List<NormalizedPoint>>,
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
        const val CAMERA_INPUT_RGBA_BUFFER = "rgba_byte_buffer"
        const val CAMERA_INPUT_BITMAP_FALLBACK = "bitmap_fallback"
        const val CAMERA_LIVE_TRACE_PATH = "camera_live/latest.jsonl"
        const val DEFAULT_CAMERA_ACTIVE_FPS = 15.0
    }

    private fun nanosToMillis(value: Long): Long = value / 1_000_000L
}
