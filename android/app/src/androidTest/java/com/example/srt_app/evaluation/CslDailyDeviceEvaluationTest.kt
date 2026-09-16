package com.example.srt_app.evaluation

import android.content.Context
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.srt_app.ml.LightweightTranslator
import com.example.srt_app.ml.AndroidFrontEnd
import com.example.srt_app.ml.evaluation.HolisticFeatureFile
import com.example.srt_app.ml.evaluation.VideoSequenceMode
import com.google.gson.Gson
import com.google.gson.GsonBuilder
import com.google.gson.JsonObject
import kotlinx.coroutines.runBlocking
import java.io.File
import java.io.FileInputStream
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.security.MessageDigest
import kotlin.math.roundToLong
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.assertThrows
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class CslDailyDeviceEvaluationTest {
    @Test
    fun timestampedFeatureFileRoundTripsWithoutChangingLegacyPayloadOrder() {
        val frames = listOf(
            FloatArray(77 * 3) { it.toFloat() },
            FloatArray(77 * 3) { (it + 1_000).toFloat() },
        )
        val timestamps = longArrayOf(1_000L, 2_500L)
        val feature = HolisticFeatureFile.fromFrameMajor(frames, timestamps)
        val output = ByteArrayOutputStream()

        HolisticFeatureFile.write(output, feature)
        val decoded = HolisticFeatureFile.read(ByteArrayInputStream(output.toByteArray()))

        assertEquals(2, decoded.frameCount)
        assertArrayEquals(timestamps, requireNotNull(decoded.presentationTimestampsUs))
        assertArrayEquals(feature.channelFirstValues, decoded.channelFirstValues, 0.0f)
    }

    @Test
    fun derivedStreamsExposeJointBoneAndMotionOracleInputs() {
        val frames = listOf(
            FloatArray(77 * 3) { it.toFloat() },
            FloatArray(77 * 3) { (it + 10).toFloat() },
        )
        val feature = HolisticFeatureFile.fromFrameMajor(frames)

        val streams = HolisticFeatureFile.derivedStreams(feature)

        assertArrayEquals(feature.channelFirstValues, streams.joint.channelFirstValues, 0.0f)
        assertEquals(0.0f, streams.bone.channelFirstValues[0], 0.0f)
        assertEquals(0.0f, streams.motion.channelFirstValues[0], 0.0f)
        assertEquals(10.0f, streams.motion.channelFirstValues[77], 0.0f)
    }

    @Test
    fun denseTensorFileRoundTripsLogitsShapeAndValues() {
        val output = ByteArrayOutputStream()
        val values = floatArrayOf(1.0f, 2.0f, 3.0f, 4.0f)

        HolisticFeatureFile.writeTensor(output, intArrayOf(2, 2), values)
        val tensor = HolisticFeatureFile.readTensor(
            ByteArrayInputStream(output.toByteArray()),
        )

        assertArrayEquals(intArrayOf(2, 2), tensor.shape)
        assertArrayEquals(values, tensor.values, 0.0f)
    }

    @Test
    fun legacyManifestRejectsExplicitRealtimeSemantics() {
        val manifest = EvaluationManifest(
            schemaVersion = LEGACY_SCHEMA_VERSION,
            mode = MODE_VIDEO,
            videoSequenceMode = DEFAULT_VIDEO_SEQUENCE_MODE,
            evaluationSemantics = REALTIME_REPLAY,
        )

        assertThrows(IllegalArgumentException::class.java) {
            validateManifestContract(manifest, VideoSequenceMode.ENDPOINT)
        }
    }

    @Test
    fun p0ManifestRejectsFrontEndThatDiffersFromItsRunContract() {
        val manifest = EvaluationManifest(
            schemaVersion = P0_SCHEMA_VERSION,
            mode = MODE_VIDEO,
            frontEnd = "holistic_canary",
            videoSequenceMode = "whole_clip_aligned",
            evaluationSemantics = QUALITY_WHOLE_CLIP,
            runId = "a".repeat(64),
            runContract = JsonObject().apply {
                addProperty("front_end", "three_tasks")
            },
        )

        assertThrows(IllegalArgumentException::class.java) {
            validateManifestContract(manifest, VideoSequenceMode.WHOLE_CLIP_ALIGNED)
        }
    }

    @Test
    fun resultSerializationPreservesNullRunContractMembers() {
        val runContract = JsonObject().apply {
            add(
                "scheduling",
                JsonObject().apply {
                    add("torch_threads", com.google.gson.JsonNull.INSTANCE)
                },
            )
        }
        val encoded = GSON.toJson(
            DeviceEvaluationBatchResult(
                schemaVersion = P0_SCHEMA_VERSION,
                mode = MODE_VIDEO,
                evaluationSemantics = QUALITY_WHOLE_CLIP,
                runId = "a".repeat(64),
                runContract = runContract,
                records = emptyList(),
            ),
        )
        val decoded = Gson().fromJson(encoded, JsonObject::class.java)
        val scheduling = decoded
            .getAsJsonObject("run_contract")
            .getAsJsonObject("scheduling")

        assertTrue(scheduling.has("torch_threads"))
        assertTrue(scheduling.get("torch_threads").isJsonNull)
    }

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
        require(manifest.schemaVersion == LEGACY_SCHEMA_VERSION ||
            manifest.schemaVersion == P0_SCHEMA_VERSION
        ) {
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
        require(
            manifest.handPresenceConfidence in
                MIN_HAND_DETECTION_CONFIDENCE..MAX_HAND_DETECTION_CONFIDENCE,
        ) { "hand presence confidence is outside the supported range" }
        require(
            manifest.handTrackingConfidence in
                MIN_HAND_DETECTION_CONFIDENCE..MAX_HAND_DETECTION_CONFIDENCE,
        ) { "hand tracking confidence is outside the supported range" }
        val videoSequenceMode = VideoSequenceMode.fromManifest(manifest.videoSequenceMode)
        val frontEnd = AndroidFrontEnd.fromManifest(manifest.frontEnd)
        validateManifestContract(manifest, videoSequenceMode)
        reportProgress(
            "batch_start mode=${manifest.mode} samples=${manifest.samples.size} " +
                "target_fps=${manifest.targetFps} " +
                "sequence_mode=${videoSequenceMode.manifestName} " +
                "evaluation_semantics=${manifest.evaluationSemantics ?: "legacy"} " +
                "front_end=${frontEnd.manifestName} " +
                "pose_interval=${manifest.poseInterval} " +
                "face_interval=${manifest.faceInterval} " +
                "hand_detection_confidence=${manifest.handDetectionConfidence} " +
                "hand_presence_confidence=${manifest.handPresenceConfidence} " +
                "hand_tracking_confidence=${manifest.handTrackingConfidence}",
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
                handPresenceConfidence = manifest.handPresenceConfidence,
                handTrackingConfidence = manifest.handTrackingConfidence,
                frontEnd = frontEnd,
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
                val sampleStartedAtMs = SystemClock.elapsedRealtime()
                reportProgress(
                    "sample_start ${sampleIndex + 1}/${manifest.samples.size} " +
                        "id=${sample.sampleId}",
                )
                val record = runCatching {
                    evaluateSample(
                        sample = sample,
                        sampleIndex = sampleIndex,
                        runId = manifest.runId,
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
                        finalizationStartedAtMs = sampleStartedAtMs,
                        finalizationCompletedAtMs = SystemClock.elapsedRealtime(),
                        error = error.message ?: error.javaClass.simpleName,
                    )
                }
                records += record
                writeResults(outputFile, manifest, records)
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

    private fun validateManifestContract(
        manifest: EvaluationManifest,
        videoSequenceMode: VideoSequenceMode,
    ) {
        if (manifest.schemaVersion == LEGACY_SCHEMA_VERSION) {
            require(
                manifest.evaluationSemantics == null &&
                    manifest.runId.isBlank() &&
                    manifest.runContract == null,
            ) {
                "legacy schema v1 cannot carry evaluation_semantics, run_id, or run_contract"
            }
            return
        }
        require(manifest.mode == MODE_VIDEO) { "P0 schema requires video mode" }
        require(manifest.runId.isNotBlank()) { "P0 manifest is missing run_id" }
        require(manifest.runContract != null) { "P0 manifest is missing run_contract" }
        val contractFrontEnd = manifest.runContract.get("front_end")?.asString
            ?: AndroidFrontEnd.THREE_TASKS.manifestName
        require(contractFrontEnd == manifest.frontEnd) {
            "P0 manifest front end does not match its run contract"
        }
        when (manifest.evaluationSemantics) {
            QUALITY_WHOLE_CLIP -> require(
                videoSequenceMode == VideoSequenceMode.WHOLE_CLIP_ALIGNED,
            ) { "$QUALITY_WHOLE_CLIP requires whole_clip_aligned sequence mode" }
            REALTIME_REPLAY -> throw IllegalArgumentException(
                "$REALTIME_REPLAY P0 evidence is not available until wall-clock " +
                    "pacing and a single replaceable pending-frame queue are implemented",
            )
            else -> throw IllegalArgumentException(
                "P0 video evidence requires explicit evaluation_semantics",
            )
        }
    }

    private fun evaluateSample(
        sample: EvaluationManifestSample,
        sampleIndex: Int,
        runId: String,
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
        var codecWaitMs: Long? = null
        var planeCopyMs: Long? = null
        var yuvConversionMs: Long? = null
        var bitmapAllocationMs: Long? = null
        var resizeMs: Long? = null
        var handLandmarkerMs: Long? = null
        var poseLandmarkerMs: Long? = null
        var faceLandmarkerMs: Long? = null
        var resamplingMs: Long? = null
        var endpointDetectionMs: Long? = null
        var rawFeature: com.example.srt_app.ml.evaluation.HolisticFeature? = null
        var modelFeature: com.example.srt_app.ml.evaluation.HolisticFeature? = null
        var canonicalFrames: List<CanonicalFrameFingerprint>? = null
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
                codecWaitMs = pipelineResult.codecWaitMs
                planeCopyMs = pipelineResult.planeCopyMs
                yuvConversionMs = pipelineResult.yuvConversionMs
                bitmapAllocationMs = pipelineResult.bitmapAllocationMs
                resizeMs = pipelineResult.resizeMs
                handLandmarkerMs = pipelineResult.handLandmarkerMs
                poseLandmarkerMs = pipelineResult.poseLandmarkerMs
                faceLandmarkerMs = pipelineResult.faceLandmarkerMs
                resamplingMs = pipelineResult.resamplingMs
                endpointDetectionMs = pipelineResult.endpointDetectionMs
                rawFeature = pipelineResult.rawFeature
                modelFeature = pipelineResult.modelFeature
                canonicalFrames = pipelineResult.canonicalFrames
                pipelineResult.modelInputs
            }
            else -> error("unsupported mode: $mode")
        }
        require(modelInputs.isNotEmpty()) {
            "no valid sequence reached the model; check hand detection and minimum frame count"
        }
        var rawFeatureDump: String? = null
        var modelFeatureDump: String? = null
        var oracleLadderDump: String? = null
        var oracleLadderSha256: String? = null
        if (dumpFeatures) {
            require(mode == MODE_VIDEO) { "feature dumping is only available in video mode" }
            val dumpDirectory = File(batchRoot, FEATURE_DUMP_DIRECTORY)
            require(dumpDirectory.mkdirs() || dumpDirectory.isDirectory) {
                "unable to create feature dump directory"
            }
            rawFeatureDump = "$FEATURE_DUMP_DIRECTORY/${sampleIndex.toString().padStart(6, '0')}_raw.srtf"
            modelFeatureDump = "$FEATURE_DUMP_DIRECTORY/${sampleIndex.toString().padStart(6, '0')}_model.srtf"
        }

        val inferenceStartedAt = SystemClock.elapsedRealtime()
        val translations = modelInputs.map { modelInput ->
            runBlocking { translator.translate(modelInput) }
        }
        val inferenceMs = SystemClock.elapsedRealtime() - inferenceStartedAt
        if (dumpFeatures) {
            oracleLadderDump = persistOracleLadder(
                batchRoot = batchRoot,
                sampleId = sample.sampleId,
                sampleIndex = sampleIndex,
                runId = runId,
                rawFeaturePath = requireNotNull(rawFeatureDump),
                modelFeaturePath = requireNotNull(modelFeatureDump),
                rawFeature = requireNotNull(rawFeature),
                modelFeature = requireNotNull(modelFeature),
                canonicalFrames = requireNotNull(canonicalFrames),
                translation = translations.single(),
            )
            oracleLadderSha256 = fileSha256(File(batchRoot, oracleLadderDump))
        }
        val finalizationCompletedAtMs = SystemClock.elapsedRealtime()
        val lifecycleFrames = sampledFrames ?: 0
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
            codecWaitMs = codecWaitMs,
            planeCopyMs = planeCopyMs,
            yuvConversionMs = yuvConversionMs,
            bitmapAllocationMs = bitmapAllocationMs,
            resizeMs = resizeMs,
            handLandmarkerMs = handLandmarkerMs,
            poseLandmarkerMs = poseLandmarkerMs,
            faceLandmarkerMs = faceLandmarkerMs,
            resamplingMs = resamplingMs,
            endpointDetectionMs = endpointDetectionMs,
            rawFeatureDump = rawFeatureDump,
            modelFeatureDump = modelFeatureDump,
            oracleLadderDump = oracleLadderDump,
            oracleLadderSha256 = oracleLadderSha256,
            cameraOrDecoderFrames = decodedFrames ?: 0,
            gateAccepted = lifecycleFrames,
            taskSubmitted = lifecycleFrames,
            taskCallbacks = lifecycleFrames,
            taskBusyDrops = 0,
            queueReplacements = 0,
            maxQueueDepth = 0,
            retainedFrameAgeMs = 0.0,
            finalizationStartedAtMs = inferenceStartedAt,
            finalizationCompletedAtMs = finalizationCompletedAtMs,
        )
    }

    private fun persistOracleLadder(
        batchRoot: File,
        sampleId: String,
        sampleIndex: Int,
        runId: String,
        rawFeaturePath: String,
        modelFeaturePath: String,
        rawFeature: com.example.srt_app.ml.evaluation.HolisticFeature,
        modelFeature: com.example.srt_app.ml.evaluation.HolisticFeature,
        canonicalFrames: List<CanonicalFrameFingerprint>,
        translation: LightweightTranslator.TranslationResult,
    ): String {
        val prefix = sampleIndex.toString().padStart(6, '0')
        val oracleDirectory = "oracle/$sampleId"
        require(File(batchRoot, oracleDirectory).mkdirs() || File(batchRoot, oracleDirectory).isDirectory)
        val oracleRawFeaturePath = "$oracleDirectory/${prefix}_raw.srtf"
        val oracleModelFeaturePath = "$oracleDirectory/${prefix}_model.srtf"
        val frames = canonicalFrames.map { OracleFrame(it.timestampUs, it.sha256) }
        require(frames.size == rawFeature.frameCount) {
            "L0/L1 frame mismatch: ${frames.size} canonical frames, " +
                "${rawFeature.frameCount} raw feature frames"
        }
        val rawTimestamps = frames.map(OracleFrame::timestampUs).toLongArray()
        val timedRaw = rawFeature.copy(presentationTimestampsUs = rawTimestamps)
        val timedModel = modelFeature.copy(
            presentationTimestampsUs = resampledTimestamps(
                rawTimestamps,
                modelFeature.frameCount,
            ),
        )
        atomicWrite(File(batchRoot, oracleRawFeaturePath)) { output ->
            HolisticFeatureFile.write(output, timedRaw)
        }
        atomicWrite(File(batchRoot, oracleModelFeaturePath)) { output ->
            HolisticFeatureFile.write(output, timedModel)
        }

        val l0Path = "$oracleDirectory/${prefix}_l0_frames.json"
        atomicWriteBytes(File(batchRoot, l0Path), (GSON.toJson(frames) + "\n").toByteArray(Charsets.UTF_8))
        val streams = HolisticFeatureFile.derivedStreams(timedModel)
        val l3Paths = linkedMapOf(
            "joint" to "$oracleDirectory/${prefix}_l3_joint.srtf",
            "bone" to "$oracleDirectory/${prefix}_l3_bone.srtf",
            "motion" to "$oracleDirectory/${prefix}_l3_motion.srtf",
        )
        linkedMapOf(
            "joint" to streams.joint,
            "bone" to streams.bone,
            "motion" to streams.motion,
        ).forEach { (name, feature) ->
            atomicWrite(File(batchRoot, requireNotNull(l3Paths[name]))) { output ->
                HolisticFeatureFile.write(output, feature)
            }
        }

        val logits = requireNotNull(translation.logits) {
            "same-pass L4 logits are unavailable"
        }
        val logitShape = intArrayOf(translation.logitTimeSteps, translation.logitClassCount)
        val l4Path = "$oracleDirectory/${prefix}_l4_logits.srtt"
        atomicWrite(File(batchRoot, l4Path)) { output ->
            HolisticFeatureFile.writeTensor(output, logitShape, logits)
        }
        val l5Path = "$oracleDirectory/${prefix}_l5_tokens.json"
        atomicWriteBytes(File(batchRoot, l5Path), (GSON.toJson(translation.tokenIds) + "\n").toByteArray(Charsets.UTF_8))

        fun artifact(path: String, shape: List<Int>? = null): JsonObject {
            return JsonObject().apply {
                addProperty("path", path)
                addProperty("sha256", fileSha256(File(batchRoot, path)))
                addProperty("size", File(batchRoot, path).length())
                shape?.let { add("shape", GSON.toJsonTree(it)); addProperty("dtype", "float32") }
                if (path.endsWith("l5_tokens.json")) addProperty("token_schema", "int_list")
            }
        }
        val layers = JsonObject().apply {
            add("L0", artifact(l0Path, listOf(frames.size)))
            add("L1", artifact(oracleRawFeaturePath, listOf(timedRaw.frameCount, 77, 3)))
            add("L2", artifact(oracleModelFeaturePath, listOf(timedModel.frameCount, 77, 3)))
            add(
                "L3",
                JsonObject().apply {
                    val streamArtifacts = JsonObject()
                    l3Paths.forEach { (name, path) ->
                        streamArtifacts.add(
                            name,
                            artifact(path, listOf(timedModel.frameCount, 77, 3)),
                        )
                    }
                    add("streams", streamArtifacts)
                },
            )
            add("L4", artifact(l4Path, logitShape.toList()))
            add("L5", artifact(l5Path, listOf(translation.tokenIds.size)))
        }
        val manifest = JsonObject().apply {
            addProperty("schema_version", 1)
            addProperty("sample_id", sampleId)
            addProperty("run_id", runId)
            addProperty("complete", true)
            addProperty("timestamp_unit", "us")
            addProperty("canonical_geometry", "oriented_full_frame")
            if (frames.isNotEmpty()) {
                val first = canonicalFrames.first()
                require(canonicalFrames.all { it.width == first.width && it.height == first.height }) {
                    "canonical frame dimensions changed within one source clip"
                }
                add("l0_protocol", JsonObject().apply {
                    addProperty("orientation", "decoded_rotation_applied")
                    addProperty("crop", "full_frame")
                    addProperty("mirror", false)
                    addProperty("rgb_byte_order", "R,G,B")
                    add("dimensions", JsonObject().apply {
                        addProperty("width", first.width)
                        addProperty("height", first.height)
                    })
                    addProperty("row_major", true)
                })
            }
            add("layers", layers)
        }
        val manifestPath = "$oracleDirectory/oracle_manifest.json"
        atomicWriteBytes(File(batchRoot, manifestPath), (GSON.toJson(manifest) + "\n").toByteArray(Charsets.UTF_8))
        return manifestPath
    }

    private fun atomicWrite(file: File, writer: (java.io.OutputStream) -> Unit) {
        val temporary = File(file.parentFile, ".${file.name}.${System.nanoTime()}.tmp")
        try {
            temporary.outputStream().use(writer)
            require(temporary.renameTo(file)) { "unable to atomically publish ${file.name}" }
        } finally {
            if (temporary.exists()) temporary.delete()
        }
    }

    private fun atomicWriteBytes(file: File, bytes: ByteArray) {
        atomicWrite(file) { output -> output.write(bytes) }
    }

    private fun resampledTimestamps(sourceUs: LongArray, expectedCount: Int): LongArray {
        require(sourceUs.isNotEmpty()) { "cannot derive L2 timestamps from empty L0" }
        val output = mutableListOf<Long>()
        val periodUs = MICROSECONDS_PER_SECOND / MODEL_TARGET_FPS
        var previous = sourceUs.first()
        var nextOutputUs = previous + periodUs
        output += previous
        for (timestamp in sourceUs.drop(1)) {
            require(timestamp > previous) { "source timestamps must be strictly increasing" }
            if (timestamp - previous > MAX_INTERPOLATION_GAP_US) {
                output += timestamp
                nextOutputUs = timestamp + periodUs
            } else {
                while (nextOutputUs <= timestamp + TIMESTAMP_EPSILON_US) {
                    output += nextOutputUs.roundToLong()
                    nextOutputUs += periodUs
                }
            }
            previous = timestamp
        }
        require(output.size == expectedCount) {
            "derived ${output.size} L2 timestamps for $expectedCount model frames"
        }
        return output.toLongArray()
    }

    private fun fileSha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered().use { input ->
            val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { byte -> "%02x".format(byte) }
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
        manifest: EvaluationManifest,
        records: List<DeviceEvaluationRecord>,
    ) {
        outputFile.parentFile?.mkdirs()
        val temporary = File(outputFile.parentFile, outputFile.name + ".tmp")
        temporary.writeText(
            GSON.toJson(
                DeviceEvaluationBatchResult(
                    manifest.schemaVersion,
                    manifest.mode,
                    manifest.evaluationSemantics,
                    manifest.runId.takeIf(String::isNotBlank),
                    manifest.runContract,
                    records,
                ),
            ) + "\n",
            Charsets.UTF_8,
        )
        if (outputFile.exists()) require(outputFile.delete()) {
            "unable to replace result file: $outputFile"
        }
        require(temporary.renameTo(outputFile)) { "unable to publish result file: $outputFile" }
    }

    private data class OracleFrame(
        @com.google.gson.annotations.SerializedName("timestamp_us")
        val timestampUs: Long,
        val sha256: String,
    )

    private data class EvaluationManifest(
        @com.google.gson.annotations.SerializedName("schema_version")
        val schemaVersion: Int = 0,
        val mode: String = "",
        @com.google.gson.annotations.SerializedName("front_end")
        val frontEnd: String = DEFAULT_FRONT_END,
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
        @com.google.gson.annotations.SerializedName("hand_presence_confidence")
        val handPresenceConfidence: Float = handDetectionConfidence,
        @com.google.gson.annotations.SerializedName("hand_tracking_confidence")
        val handTrackingConfidence: Float = handDetectionConfidence,
        @com.google.gson.annotations.SerializedName("dump_features")
        val dumpFeatures: Boolean = false,
        @com.google.gson.annotations.SerializedName("evaluation_semantics")
        val evaluationSemantics: String? = null,
        @com.google.gson.annotations.SerializedName("run_id")
        val runId: String = "",
        @com.google.gson.annotations.SerializedName("run_contract")
        val runContract: JsonObject? = null,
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
        @com.google.gson.annotations.SerializedName("evaluation_semantics")
        val evaluationSemantics: String?,
        @com.google.gson.annotations.SerializedName("run_id")
        val runId: String?,
        @com.google.gson.annotations.SerializedName("run_contract")
        val runContract: JsonObject?,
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
        @com.google.gson.annotations.SerializedName("codec_wait_ms")
        val codecWaitMs: Long? = null,
        @com.google.gson.annotations.SerializedName("plane_copy_ms")
        val planeCopyMs: Long? = null,
        @com.google.gson.annotations.SerializedName("yuv_conversion_ms")
        val yuvConversionMs: Long? = null,
        @com.google.gson.annotations.SerializedName("bitmap_allocation_ms")
        val bitmapAllocationMs: Long? = null,
        @com.google.gson.annotations.SerializedName("resize_ms")
        val resizeMs: Long? = null,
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
        @com.google.gson.annotations.SerializedName("oracle_ladder_dump")
        val oracleLadderDump: String? = null,
        @com.google.gson.annotations.SerializedName("oracle_ladder_sha256")
        val oracleLadderSha256: String? = null,
        @com.google.gson.annotations.SerializedName("camera_or_decoder_frames")
        val cameraOrDecoderFrames: Int = 0,
        @com.google.gson.annotations.SerializedName("gate_accepted")
        val gateAccepted: Int = 0,
        @com.google.gson.annotations.SerializedName("task_submitted")
        val taskSubmitted: Int = 0,
        @com.google.gson.annotations.SerializedName("task_callbacks")
        val taskCallbacks: Int = 0,
        @com.google.gson.annotations.SerializedName("task_busy_drops")
        val taskBusyDrops: Int = 0,
        @com.google.gson.annotations.SerializedName("queue_replacements")
        val queueReplacements: Int = 0,
        @com.google.gson.annotations.SerializedName("max_queue_depth")
        val maxQueueDepth: Int = 0,
        @com.google.gson.annotations.SerializedName("retained_frame_age_ms")
        val retainedFrameAgeMs: Double = 0.0,
        @com.google.gson.annotations.SerializedName("finalization_started_at_ms")
        val finalizationStartedAtMs: Long = 0L,
        @com.google.gson.annotations.SerializedName("finalization_completed_at_ms")
        val finalizationCompletedAtMs: Long = 0L,
        val error: String? = null,
    )

    private companion object {
        const val LEGACY_SCHEMA_VERSION = 1
        const val P0_SCHEMA_VERSION = 2
        const val MODE_FEATURES = "features"
        const val MODE_VIDEO = "video"
        const val ARG_MANIFEST_PATH = "manifestPath"
        const val ARG_OUTPUT_PATH = "outputPath"
        const val ARG_TORCH_THREADS = "torchThreads"
        const val PROGRESS_TAG = "SRTEval"
        const val PROGRESS_STATUS_CODE = 2
        const val PROGRESS_TEXT_LIMIT = 80
        const val MICROSECONDS_PER_SECOND = 1_000_000.0
        const val MODEL_TARGET_FPS = 30.0
        const val MAX_INTERPOLATION_GAP_US = 500_000L
        const val TIMESTAMP_EPSILON_US = 0.1
        const val MIN_VIDEO_TARGET_FPS = 10.0
        const val MAX_VIDEO_TARGET_FPS = 15.0
        const val DEFAULT_VIDEO_TARGET_FPS = 15.0
        const val DEFAULT_VIDEO_SEQUENCE_MODE = "endpoint"
        const val DEFAULT_FRONT_END = "three_tasks"
        const val QUALITY_WHOLE_CLIP = "quality_whole_clip"
        const val REALTIME_REPLAY = "realtime_replay"
        const val DEFAULT_POSE_INTERVAL = 3
        const val DEFAULT_FACE_INTERVAL = 5
        const val DEFAULT_HAND_DETECTION_CONFIDENCE = 0.5f
        const val MIN_HAND_DETECTION_CONFIDENCE = 0.1f
        const val MAX_HAND_DETECTION_CONFIDENCE = 0.9f
        const val MAX_TASK_INTERVAL = 15
        const val FEATURE_DUMP_DIRECTORY = "feature_dumps"
        const val KEEP_ALIVE_START_TIMEOUT_MS = 20_000L
        const val KEEP_ALIVE_POLL_INTERVAL_MS = 100L
        val GSON: Gson = GsonBuilder()
            .serializeNulls()
            .setPrettyPrinting()
            .create()
    }
}
