package com.example.srt_app.evaluation

import android.content.Context
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.srt_app.ml.LightweightTranslator
import com.example.srt_app.ml.evaluation.HolisticFeatureFile
import com.example.srt_app.ml.evaluation.VideoSequenceMode
import com.google.gson.Gson
import com.google.gson.GsonBuilder
import kotlinx.coroutines.runBlocking
import java.io.File
import java.io.FileInputStream
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class CslDailyDeviceEvaluationTest {
    @Test
    fun evaluateConfiguredBatch() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val arguments = InstrumentationRegistry.getArguments()
        val manifestFile = privateFile(
            context,
            arguments.getString(ARG_MANIFEST_PATH)
                ?: error("missing instrumentation argument: $ARG_MANIFEST_PATH"),
        )
        val outputFile = privateFile(
            context,
            arguments.getString(ARG_OUTPUT_PATH)
                ?: error("missing instrumentation argument: $ARG_OUTPUT_PATH"),
        )
        val manifest = Gson().fromJson(
            manifestFile.readText(Charsets.UTF_8),
            EvaluationManifest::class.java,
        )
        require(manifest.schemaVersion == SCHEMA_VERSION) {
            "unsupported evaluation manifest schema: ${manifest.schemaVersion}"
        }
        require(manifest.mode == MODE_FEATURES || manifest.mode == MODE_VIDEO) {
            "unsupported evaluation mode: ${manifest.mode}"
        }
        require(manifest.samples.isNotEmpty()) { "evaluation manifest is empty" }
        require(manifest.targetFps in MIN_VIDEO_TARGET_FPS..MAX_VIDEO_TARGET_FPS) {
            "video target FPS must be between $MIN_VIDEO_TARGET_FPS and $MAX_VIDEO_TARGET_FPS"
        }
        require(manifest.poseInterval in 1..MAX_TASK_INTERVAL) {
            "pose interval must be between 1 and $MAX_TASK_INTERVAL"
        }
        require(manifest.faceInterval in 1..MAX_TASK_INTERVAL) {
            "face interval must be between 1 and $MAX_TASK_INTERVAL"
        }
        require(
            manifest.handDetectionConfidence in
                MIN_HAND_DETECTION_CONFIDENCE..MAX_HAND_DETECTION_CONFIDENCE,
        ) {
            "hand detection confidence must be between " +
                "$MIN_HAND_DETECTION_CONFIDENCE and $MAX_HAND_DETECTION_CONFIDENCE"
        }
        val videoSequenceMode = VideoSequenceMode.fromManifest(manifest.videoSequenceMode)
        reportProgress(
            "batch_start mode=${manifest.mode} samples=${manifest.samples.size} " +
                "target_fps=${manifest.targetFps} " +
                "sequence_mode=${videoSequenceMode.manifestName} " +
                "pose_interval=${manifest.poseInterval} " +
                "face_interval=${manifest.faceInterval} " +
                "hand_detection_confidence=${manifest.handDetectionConfidence}",
        )
        reportProgress("evaluation_keep_alive event=start")
        EvaluationKeepAliveActivity.prepareForLaunch()
        reportProgress("evaluation_keep_alive event=host_start_required")
        val keepAliveDeadline = SystemClock.elapsedRealtime() + KEEP_ALIVE_START_TIMEOUT_MS
        while (!EvaluationKeepAliveActivity.isResumed &&
            SystemClock.elapsedRealtime() < keepAliveDeadline
        ) {
            SystemClock.sleep(KEEP_ALIVE_POLL_INTERVAL_MS)
        }
        require(EvaluationKeepAliveActivity.isResumed) {
            "evaluation keep-alive Activity did not reach the resumed state within " +
                "${KEEP_ALIVE_START_TIMEOUT_MS}ms"
        }
        reportProgress("evaluation_keep_alive event=complete")

        val requestedTorchThreads = arguments.getString(ARG_TORCH_THREADS)?.toIntOrNull()
        val translator = LightweightTranslator(
            context = context,
            initializationObserver = { message -> reportProgress(message) },
            requestedTorchThreads = requestedTorchThreads,
        )
        val records = mutableListOf<DeviceEvaluationRecord>()
        val videoPipeline = if (manifest.mode == MODE_VIDEO) {
            CslDailyVideoPipeline(
                context,
                handDetectionConfidence = manifest.handDetectionConfidence,
                targetFps = manifest.targetFps,
                sequenceMode = videoSequenceMode,
                poseInterval = manifest.poseInterval,
                faceInterval = manifest.faceInterval,
                dumpFeatures = manifest.dumpFeatures,
                reportProgress = { reportProgress(it) },
            )
        } else {
            null
        }
        try {
            reportProgress("model_initializing")
            require(runBlocking { translator.initialize() }) {
                translator.initializationFailure() ?: "model initialization failed"
            }
            reportProgress("model_initialization_returned")
            for ((sampleIndex, sample) in manifest.samples.withIndex()) {
                reportProgress(
                    "sample_start ${sampleIndex + 1}/${manifest.samples.size} " +
                        "id=${sample.sampleId}",
                )
                val record = runCatching {
                    evaluateSample(
                        sample = sample,
                        sampleIndex = sampleIndex,
                        mode = manifest.mode,
                        dumpFeatures = manifest.dumpFeatures,
                        batchRoot = manifestFile.parentFile
                            ?: error("manifest has no parent directory"),
                        translator = translator,
                        videoPipeline = videoPipeline,
                    )
                }.getOrElse { error ->
                    DeviceEvaluationRecord(
                        sampleId = sample.sampleId,
                        reference = sample.reference,
                        prediction = "",
                        error = error.message ?: error.javaClass.simpleName,
                    )
                }
                records += record
                writeResults(outputFile, manifest.mode, records)
                if (record.error == null) {
                    reportProgress(
                        "sample_done ${sampleIndex + 1}/${manifest.samples.size} " +
                            "id=${sample.sampleId} latency_ms=${record.latencyMs} " +
                            "prediction=${record.prediction.take(PROGRESS_TEXT_LIMIT)}",
                    )
                } else {
                    reportProgress(
                        "sample_error ${sampleIndex + 1}/${manifest.samples.size} " +
                            "id=${sample.sampleId} error=${record.error}",
                    )
                }
            }
            reportProgress("batch_complete records=${records.size}")
        } finally {
            videoPipeline?.close()
            translator.close()
            instrumentation.runOnMainSync { EvaluationKeepAliveActivity.finishCurrent() }
        }
    }

    private fun reportProgress(message: String) {
        Log.i(PROGRESS_TAG, message)
        val status = Bundle().apply {
            putString("stream", "[$PROGRESS_TAG] $message\n")
        }
        InstrumentationRegistry.getInstrumentation().sendStatus(
            PROGRESS_STATUS_CODE,
            status,
        )
    }

    private fun evaluateSample(
        sample: EvaluationManifestSample,
        sampleIndex: Int,
        mode: String,
        dumpFeatures: Boolean,
        batchRoot: File,
        translator: LightweightTranslator,
        videoPipeline: CslDailyVideoPipeline?,
    ): DeviceEvaluationRecord {
        val input = resolveBatchInput(batchRoot, sample.input)
        val totalStartedAt = SystemClock.elapsedRealtime()
        var preprocessingMs = 0L
        var decodedFrames: Int? = null
        var sampledFrames: Int? = null
        var handDetectedFrames: Int? = null
        var leftHandDetectedFrames: Int? = null
        var rightHandDetectedFrames: Int? = null
        var twoHandsDetectedFrames: Int? = null
        var handednessConflictFrames: Int? = null
        var videoDurationMs: Long? = null
        var handLandmarkerFrames: Int? = null
        var poseLandmarkerFrames: Int? = null
        var faceLandmarkerFrames: Int? = null
        var droppedShortSegments: Int? = null
        var videoDecodeMs: Long? = null
        var handLandmarkerMs: Long? = null
        var poseLandmarkerMs: Long? = null
        var faceLandmarkerMs: Long? = null
        var resamplingMs: Long? = null
        var endpointDetectionMs: Long? = null
        var rawFeature: com.example.srt_app.ml.evaluation.HolisticFeature? = null
        var modelFeature: com.example.srt_app.ml.evaluation.HolisticFeature? = null
        val modelInputs = when (mode) {
            MODE_FEATURES -> listOf(
                FileInputStream(input).use { HolisticFeatureFile.read(it).channelFirstValues },
            )
            MODE_VIDEO -> {
                val pipelineResult = requireNotNull(videoPipeline).process(input)
                preprocessingMs = pipelineResult.preprocessingMs
                decodedFrames = pipelineResult.decodedFrames
                sampledFrames = pipelineResult.sampledFrames
                videoDurationMs = pipelineResult.videoDurationMs
                handDetectedFrames = pipelineResult.handDetectedFrames
                leftHandDetectedFrames = pipelineResult.leftHandDetectedFrames
                rightHandDetectedFrames = pipelineResult.rightHandDetectedFrames
                twoHandsDetectedFrames = pipelineResult.twoHandsDetectedFrames
                handednessConflictFrames = pipelineResult.handednessConflictFrames
                handLandmarkerFrames = pipelineResult.handLandmarkerFrames
                poseLandmarkerFrames = pipelineResult.poseLandmarkerFrames
                faceLandmarkerFrames = pipelineResult.faceLandmarkerFrames
                droppedShortSegments = pipelineResult.droppedShortSegments
                videoDecodeMs = pipelineResult.videoDecodeMs
                handLandmarkerMs = pipelineResult.handLandmarkerMs
                poseLandmarkerMs = pipelineResult.poseLandmarkerMs
                faceLandmarkerMs = pipelineResult.faceLandmarkerMs
                resamplingMs = pipelineResult.resamplingMs
                endpointDetectionMs = pipelineResult.endpointDetectionMs
                rawFeature = pipelineResult.rawFeature
                modelFeature = pipelineResult.modelFeature
                pipelineResult.modelInputs
            }
            else -> error("unsupported mode: $mode")
        }
        require(modelInputs.isNotEmpty()) {
            "no valid sequence reached the model; check hand detection and minimum frame count"
        }
        var rawFeatureDump: String? = null
        var modelFeatureDump: String? = null
        if (dumpFeatures) {
            require(mode == MODE_VIDEO) { "feature dumping is only available in video mode" }
            val dumpDirectory = File(batchRoot, FEATURE_DUMP_DIRECTORY)
            require(dumpDirectory.mkdirs() || dumpDirectory.isDirectory) {
                "unable to create feature dump directory"
            }
            rawFeatureDump = "$FEATURE_DUMP_DIRECTORY/${sampleIndex.toString().padStart(6, '0')}_raw.srtf"
            modelFeatureDump = "$FEATURE_DUMP_DIRECTORY/${sampleIndex.toString().padStart(6, '0')}_model.srtf"
            File(batchRoot, rawFeatureDump).outputStream().use { output ->
                HolisticFeatureFile.write(output, requireNotNull(rawFeature))
            }
            File(batchRoot, modelFeatureDump).outputStream().use { output ->
                HolisticFeatureFile.write(output, requireNotNull(modelFeature))
            }
        }

        val inferenceStartedAt = SystemClock.elapsedRealtime()
        val translations = modelInputs.map { modelInput ->
            runBlocking { translator.translate(modelInput) }
        }
        val inferenceMs = SystemClock.elapsedRealtime() - inferenceStartedAt
        return DeviceEvaluationRecord(
            sampleId = sample.sampleId,
            reference = sample.reference,
            prediction = translations.map { it.text.trim() }
                .filter(String::isNotEmpty)
                .joinToString(" "),
            tokenIds = translations.flatMap { it.tokenIds },
            confidence = translations.map { it.confidence }.average().toFloat(),
            latencyMs = SystemClock.elapsedRealtime() - totalStartedAt,
            preprocessingMs = preprocessingMs,
            inferenceMs = inferenceMs,
            segmentCount = modelInputs.size,
            decodedFrames = decodedFrames,
            sampledFrames = sampledFrames,
            videoDurationMs = videoDurationMs,
            handDetectedFrames = handDetectedFrames,
            leftHandDetectedFrames = leftHandDetectedFrames,
            rightHandDetectedFrames = rightHandDetectedFrames,
            twoHandsDetectedFrames = twoHandsDetectedFrames,
            handednessConflictFrames = handednessConflictFrames,
            handLandmarkerFrames = handLandmarkerFrames,
            poseLandmarkerFrames = poseLandmarkerFrames,
            faceLandmarkerFrames = faceLandmarkerFrames,
            droppedShortSegments = droppedShortSegments,
            videoDecodeMs = videoDecodeMs,
            handLandmarkerMs = handLandmarkerMs,
            poseLandmarkerMs = poseLandmarkerMs,
            faceLandmarkerMs = faceLandmarkerMs,
            resamplingMs = resamplingMs,
            endpointDetectionMs = endpointDetectionMs,
            rawFeatureDump = rawFeatureDump,
            modelFeatureDump = modelFeatureDump,
        )
    }

    private fun resolveBatchInput(batchRoot: File, relativePath: String): File {
        require(!File(relativePath).isAbsolute) { "sample input must be relative" }
        val root = batchRoot.canonicalFile
        val input = File(root, relativePath).canonicalFile
        require(input.path.startsWith(root.path + File.separator)) {
            "sample input escapes the batch directory: $relativePath"
        }
        require(input.isFile) { "sample input does not exist: $relativePath" }
        return input
    }

    private fun privateFile(context: Context, path: String): File {
        val root = context.filesDir.canonicalFile
        val file = File(path).canonicalFile
        require(file.path.startsWith(root.path + File.separator)) {
            "evaluation path must stay under ${root.path}"
        }
        return file
    }

    private fun writeResults(
        outputFile: File,
        mode: String,
        records: List<DeviceEvaluationRecord>,
    ) {
        outputFile.parentFile?.mkdirs()
        val temporary = File(outputFile.parentFile, outputFile.name + ".tmp")
        temporary.writeText(
            GSON.toJson(DeviceEvaluationBatchResult(SCHEMA_VERSION, mode, records)) + "\n",
            Charsets.UTF_8,
        )
        if (outputFile.exists()) require(outputFile.delete()) {
            "unable to replace result file: $outputFile"
        }
        require(temporary.renameTo(outputFile)) { "unable to publish result file: $outputFile" }
    }

    private data class EvaluationManifest(
        @com.google.gson.annotations.SerializedName("schema_version")
        val schemaVersion: Int = 0,
        val mode: String = "",
        @com.google.gson.annotations.SerializedName("target_fps")
        val targetFps: Double = DEFAULT_VIDEO_TARGET_FPS,
        @com.google.gson.annotations.SerializedName("video_sequence_mode")
        val videoSequenceMode: String = DEFAULT_VIDEO_SEQUENCE_MODE,
        @com.google.gson.annotations.SerializedName("pose_interval")
        val poseInterval: Int = DEFAULT_POSE_INTERVAL,
        @com.google.gson.annotations.SerializedName("face_interval")
        val faceInterval: Int = DEFAULT_FACE_INTERVAL,
        @com.google.gson.annotations.SerializedName("hand_detection_confidence")
        val handDetectionConfidence: Float = DEFAULT_HAND_DETECTION_CONFIDENCE,
        @com.google.gson.annotations.SerializedName("dump_features")
        val dumpFeatures: Boolean = false,
        val samples: List<EvaluationManifestSample> = emptyList(),
    )

    private data class EvaluationManifestSample(
        @com.google.gson.annotations.SerializedName("sample_id")
        val sampleId: String = "",
        val reference: String = "",
        val input: String = "",
    )

    private data class DeviceEvaluationBatchResult(
        @com.google.gson.annotations.SerializedName("schema_version")
        val schemaVersion: Int,
        val mode: String,
        val records: List<DeviceEvaluationRecord>,
    )

    private data class DeviceEvaluationRecord(
        @com.google.gson.annotations.SerializedName("sample_id")
        val sampleId: String,
        val reference: String,
        val prediction: String,
        @com.google.gson.annotations.SerializedName("token_ids")
        val tokenIds: List<Int> = emptyList(),
        val confidence: Float? = null,
        @com.google.gson.annotations.SerializedName("latency_ms")
        val latencyMs: Long? = null,
        @com.google.gson.annotations.SerializedName("preprocessing_ms")
        val preprocessingMs: Long? = null,
        @com.google.gson.annotations.SerializedName("inference_ms")
        val inferenceMs: Long? = null,
        @com.google.gson.annotations.SerializedName("segment_count")
        val segmentCount: Int? = null,
        @com.google.gson.annotations.SerializedName("decoded_frames")
        val decodedFrames: Int? = null,
        @com.google.gson.annotations.SerializedName("sampled_frames")
        val sampledFrames: Int? = null,
        @com.google.gson.annotations.SerializedName("video_duration_ms")
        val videoDurationMs: Long? = null,
        @com.google.gson.annotations.SerializedName("hand_detected_frames")
        val handDetectedFrames: Int? = null,
        @com.google.gson.annotations.SerializedName("left_hand_detected_frames")
        val leftHandDetectedFrames: Int? = null,
        @com.google.gson.annotations.SerializedName("right_hand_detected_frames")
        val rightHandDetectedFrames: Int? = null,
        @com.google.gson.annotations.SerializedName("two_hands_detected_frames")
        val twoHandsDetectedFrames: Int? = null,
        @com.google.gson.annotations.SerializedName("handedness_conflict_frames")
        val handednessConflictFrames: Int? = null,
        @com.google.gson.annotations.SerializedName("hand_landmarker_frames")
        val handLandmarkerFrames: Int? = null,
        @com.google.gson.annotations.SerializedName("pose_landmarker_frames")
        val poseLandmarkerFrames: Int? = null,
        @com.google.gson.annotations.SerializedName("face_landmarker_frames")
        val faceLandmarkerFrames: Int? = null,
        @com.google.gson.annotations.SerializedName("dropped_short_segments")
        val droppedShortSegments: Int? = null,
        @com.google.gson.annotations.SerializedName("video_decode_ms")
        val videoDecodeMs: Long? = null,
        @com.google.gson.annotations.SerializedName("hand_landmarker_ms")
        val handLandmarkerMs: Long? = null,
        @com.google.gson.annotations.SerializedName("pose_landmarker_ms")
        val poseLandmarkerMs: Long? = null,
        @com.google.gson.annotations.SerializedName("face_landmarker_ms")
        val faceLandmarkerMs: Long? = null,
        @com.google.gson.annotations.SerializedName("resampling_ms")
        val resamplingMs: Long? = null,
        @com.google.gson.annotations.SerializedName("endpoint_detection_ms")
        val endpointDetectionMs: Long? = null,
        @com.google.gson.annotations.SerializedName("raw_feature_dump")
        val rawFeatureDump: String? = null,
        @com.google.gson.annotations.SerializedName("model_feature_dump")
        val modelFeatureDump: String? = null,
        val error: String? = null,
    )

    private companion object {
        const val SCHEMA_VERSION = 1
        const val MODE_FEATURES = "features"
        const val MODE_VIDEO = "video"
        const val ARG_MANIFEST_PATH = "manifestPath"
        const val ARG_OUTPUT_PATH = "outputPath"
        const val ARG_TORCH_THREADS = "torchThreads"
        const val PROGRESS_TAG = "SRTEval"
        const val PROGRESS_STATUS_CODE = 2
        const val PROGRESS_TEXT_LIMIT = 80
        const val MIN_VIDEO_TARGET_FPS = 10.0
        const val MAX_VIDEO_TARGET_FPS = 15.0
        const val DEFAULT_VIDEO_TARGET_FPS = 15.0
        const val DEFAULT_VIDEO_SEQUENCE_MODE = "endpoint"
        const val DEFAULT_POSE_INTERVAL = 3
        const val DEFAULT_FACE_INTERVAL = 5
        const val DEFAULT_HAND_DETECTION_CONFIDENCE = 0.5f
        const val MIN_HAND_DETECTION_CONFIDENCE = 0.1f
        const val MAX_HAND_DETECTION_CONFIDENCE = 0.9f
        const val MAX_TASK_INTERVAL = 15
        const val FEATURE_DUMP_DIRECTORY = "feature_dumps"
        const val KEEP_ALIVE_START_TIMEOUT_MS = 20_000L
        const val KEEP_ALIVE_POLL_INTERVAL_MS = 100L
        val GSON: Gson = GsonBuilder().setPrettyPrinting().create()
    }
}
