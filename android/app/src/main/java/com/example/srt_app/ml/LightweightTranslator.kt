package com.example.srt_app.ml

import android.content.Context
import android.os.SystemClock
import android.util.Log
import java.util.concurrent.atomic.AtomicInteger

/** CSL-Daily holistic77 inference (ONNX Runtime Mobile INT8/FP16) and continuous CTC decoding. */
class LightweightTranslator(
    private val context: Context,
    private val initializationObserver: ((String) -> Unit)? = null,
    private val requestedTorchThreads: Int? = null,
    @Suppress("UNUSED_PARAMETER") private val preferOnnxRuntime: Boolean = true,
) {
    @Volatile private var onnxBackend: OnnxCslDailyBackend? = null
    @Volatile private var glossLmBackend: OnnxNeuralGlossLmBackend? = null
    @Volatile private var vocabulary: CslDailyVocabulary? = null
    @Volatile private var closed = false
    @Volatile private var initializationError: String? = null
    @Volatile private var decoder = CtcPrefixBeamDecoder(CSL_DAILY_DECODER_CONFIG)
    private val inferenceExecutor = InferenceExecutor()
    private val priorityWaiters = AtomicInteger(0)

    suspend fun initialize(): Boolean = runCatching {
        inferenceExecutor.execute { initializeOnExecutor() }
    }.getOrElse { error ->
        if (!closed) Log.e(TAG, "Unable to schedule CSL-Daily initialization", error)
        false
    }

    private fun initializeOnExecutor(): Boolean {
        if (onnxBackend != null) return true
        if (closed) return false
        val initializedAt = SystemClock.elapsedRealtime()
        var activePhase = "start"
        var pendingOnnx: OnnxCslDailyBackend? = null
        var pendingGlossLm: OnnxNeuralGlossLmBackend? = null
        try {
            val threadCount = resolveTorchThreads(
                Runtime.getRuntime().availableProcessors(),
                requestedTorchThreads,
            )

            require(OnnxCslDailyBackend.isAvailable(context)) {
                "Bundled ONNX model asset ${OnnxCslDailyBackend.ONNX_MODEL_ASSET} is missing"
            }

            activePhase = "onnx_backend_load"
            reportInitialization(activePhase, "start")
            val loadedOnnx = OnnxCslDailyBackend.load(
                context = context,
                threadCount = threadCount,
                useXnnpack = true,
            )
            pendingOnnx = loadedOnnx
            reportInitialization(activePhase, "complete", initializedAt)

            if (OnnxNeuralGlossLmBackend.isAvailable(context)) {
                activePhase = "gloss_lm_load"
                reportInitialization(activePhase, "start")
                pendingGlossLm = runCatching {
                    OnnxNeuralGlossLmBackend.load(
                        context = context,
                        threadCount = minOf(4, threadCount),
                    )
                }.onFailure { error ->
                    Log.w(TAG, "Pocket ONNX Gloss LM unavailable; using pure acoustic decoding", error)
                }.getOrNull()
                reportInitialization(activePhase, "complete", initializedAt)
            }

            activePhase = "vocabulary_load"
            reportInitialization(activePhase, "start")
            val loadedVocabulary = CslDailyVocabulary.load(context)
            reportInitialization(activePhase, "complete", initializedAt)

            activePhase = "warmup_forward"
            reportInitialization(activePhase, "start")
            val warmupStartedAt = SystemClock.elapsedRealtime()
            val warmupFrames = 32
            loadedOnnx.forward(FloatArray(3 * warmupFrames * CSL_DAILY_POINT_COUNT), warmupFrames)
            pendingGlossLm?.let { lm ->
                runCatching { lm.scoreSequences(listOf(listOf(CSL_DAILY_TOKEN_MIN_ID))) }
                    .onFailure { Log.w(TAG, "Pocket ONNX Gloss LM warmup failed", it) }
            }
            val warmupTimeMs = SystemClock.elapsedRealtime() - warmupStartedAt
            reportInitialization(activePhase, "complete", initializedAt)

            if (closed) {
                loadedOnnx.close()
                pendingGlossLm?.close()
                pendingOnnx = null
                pendingGlossLm = null
                return false
            }
            val activeDecoderConfig = if (pendingGlossLm != null) {
                loadedOnnx.decoderConfig.copy(maxAlternatives = CSL_DAILY_GLOSS_LM_MBR_CONFIG.nbestSize)
            } else {
                loadedOnnx.decoderConfig
            }
            decoder = CtcPrefixBeamDecoder(activeDecoderConfig)
            onnxBackend = loadedOnnx
            glossLmBackend = pendingGlossLm
            pendingOnnx = null
            pendingGlossLm = null
            vocabulary = loadedVocabulary
            initializationError = null
            Log.i(
                PERF_TAG,
                "translator_init runtime=onnx_int8_qdq ep=${loadedOnnx.executionProvider} " +
                    "gloss_lm=${glossLmBackend != null} " +
                    "total_ms=${SystemClock.elapsedRealtime() - initializedAt} " +
                    "warmup_ms=$warmupTimeMs threads=$threadCount",
            )
            return true
        } catch (error: Throwable) {
            pendingOnnx?.close()
            pendingGlossLm?.close()
            onnxBackend = null
            glossLmBackend = null
            vocabulary = null
            initializationError = "phase=$activePhase: ${error.message ?: error.javaClass.simpleName}"
            reportInitialization(activePhase, "failed", initializedAt, initializationError)
            Log.e(TAG, "Unable to initialize CSL-Daily translator: $initializationError", error)
            return false
        }
    }

    fun initializationFailure(): String? = initializationError

    data class TranslationResult(
        val text: String,
        val confidence: Float,
        val tokenIds: List<Int> = emptyList(),
        /** Same-forward logits for evaluation oracles; null on failed inference. */
        val logits: FloatArray? = null,
        val logitTimeSteps: Int = 0,
        val logitClassCount: Int = 0,
        val alternatives: List<RecognitionAlternative> = emptyList(),
    ) {
        fun toSentenceRecognition(): SentenceRecognition =
            SentenceRecognition(text, confidence, alternatives.toList())
    }

    suspend fun translate(
        framesFeature: FloatArray,
        previewMode: Boolean = false,
    ): TranslationResult {
        if (!previewMode) priorityWaiters.incrementAndGet()
        try {
            return inferenceExecutor.execute {
                if (previewMode && priorityWaiters.get() > 0) {
                    return@execute TranslationResult("", 0.0f)
                }
                if (onnxBackend == null && !closed) initializeOnExecutor()
                val activeOnnx = onnxBackend ?: return@execute TranslationResult("", 0.0f)
                val loadedVocabulary = vocabulary ?: return@execute TranslationResult("", 0.0f)
                val valuesPerFrame = 3 * CSL_DAILY_POINT_COUNT
                if (framesFeature.isEmpty() || framesFeature.size % valuesPerFrame != 0) {
                    Log.e(TAG, "Invalid holistic77 tensor size: ${framesFeature.size}")
                    return@execute TranslationResult("", 0.0f)
                }
                val frameCount = framesFeature.size / valuesPerFrame
                try {
                    val startedAt = SystemClock.elapsedRealtime()
                    val forwardStartedAt = SystemClock.elapsedRealtime()
                    val out = activeOnnx.forward(framesFeature, frameCount)
                    val logits = out.logits
                    val timeSteps = out.timeSteps
                    val classCount = out.classCount
                    val runtimeTag = "onnx_${activeOnnx.executionProvider}"

                    val forwardTimeMs = SystemClock.elapsedRealtime() - forwardStartedAt
                    val decodeStartedAt = SystemClock.elapsedRealtime()
                    val rawDecoded = if (previewMode) {
                        decoder.decodeGreedy(
                            logits = logits,
                            timeSteps = timeSteps,
                            classCount = classCount,
                        )
                    } else {
                        decoder.decode(
                            logits = logits,
                            timeSteps = timeSteps,
                            classCount = classCount,
                        )
                    }
                    val decodeTimeMs = SystemClock.elapsedRealtime() - decodeStartedAt
                    val activeGlossLm = if (previewMode) null else glossLmBackend
                    val lmStartedAt = SystemClock.elapsedRealtime()
                    val decoded = if (activeGlossLm != null && rawDecoded.alternatives.size > 1) {
                        runCatching {
                            activeGlossLm.rescore(rawDecoded, CSL_DAILY_GLOSS_LM_MBR_CONFIG)
                        }.onFailure { error ->
                            Log.w(TAG, "Pocket ONNX Gloss LM MBR failed; using acoustic top-1", error)
                        }.getOrDefault(rawDecoded)
                    } else {
                        rawDecoded
                    }
                    val lmTimeMs = if (activeGlossLm != null && rawDecoded.alternatives.size > 1) {
                        SystemClock.elapsedRealtime() - lmStartedAt
                    } else {
                        0L
                    }
                    val text = loadedVocabulary.render(decoded.tokenIds)
                    Log.i(
                        PERF_TAG,
                        "translation runtime=$runtimeTag mode=${if (previewMode) "preview" else "full"} " +
                            "frames=$frameCount output_steps=$timeSteps " +
                            "total_ms=${SystemClock.elapsedRealtime() - startedAt} " +
                            "forward_ms=$forwardTimeMs decode_ms=$decodeTimeMs lm_ms=$lmTimeMs " +
                            "lm_active=${activeGlossLm != null} " +
                            "tokens=${decoded.tokenIds.size} confidence=${decoded.confidence} " +
                            "blank=${text.isBlank()}",
                    )
                    TranslationResult(
                        text = text,
                        confidence = decoded.confidence,
                        tokenIds = decoded.tokenIds,
                        logits = if (previewMode) null else logits,
                        logitTimeSteps = timeSteps,
                        logitClassCount = classCount,
                        alternatives = decoded.alternatives.map {
                            RecognitionAlternative(loadedVocabulary.render(it.tokenIds), it.relativeWeight, it.logScore)
                        },
                    )
                } catch (error: Exception) {
                    Log.e(TAG, "CSL-Daily inference failed", error)
                    TranslationResult("", 0.0f)
                }
            }
        } finally {
            if (!previewMode) priorityWaiters.decrementAndGet()
        }
    }

    fun close() {
        closed = true
        inferenceExecutor.close {
            onnxBackend?.close()
            onnxBackend = null
            glossLmBackend?.close()
            glossLmBackend = null
            vocabulary = null
        }
    }

    private fun reportInitialization(
        phase: String,
        status: String,
        startedAtMs: Long? = null,
        detail: String? = null,
    ) {
        val elapsedSuffix = startedAtMs?.let { " elapsed_ms=${SystemClock.elapsedRealtime() - it}" }.orEmpty()
        val detailSuffix = detail?.let { " detail=$it" }.orEmpty()
        initializationObserver?.invoke("phase=$phase status=$status$elapsedSuffix$detailSuffix")
    }

    private companion object {
        const val TAG = "LightweightTranslator"
        const val PERF_TAG = "SRTPerf"
    }
}
