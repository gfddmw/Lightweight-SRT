package com.example.srt_app.ml

import android.content.Context
import android.os.SystemClock
import android.util.Log
import org.pytorch.IValue
import org.pytorch.LiteModuleLoader
import org.pytorch.Module
import org.pytorch.PyTorchAndroid
import org.pytorch.Tensor
import java.io.File
import java.io.FileOutputStream

/** CSL-Daily holistic77 inference and continuous CTC decoding. */
class LightweightTranslator(
    private val context: Context,
    private val initializationObserver: ((String) -> Unit)? = null,
    private val requestedTorchThreads: Int? = null,
) {
    @Volatile private var module: Module? = null
    @Volatile private var vocabulary: CslDailyVocabulary? = null
    @Volatile private var closed = false
    @Volatile private var initializationError: String? = null
    private val decoder = CtcPrefixBeamDecoder()
    private val inferenceExecutor = InferenceExecutor()

    suspend fun initialize(): Boolean = runCatching {
        inferenceExecutor.execute { initializeOnExecutor() }
    }.getOrElse { error ->
        if (!closed) Log.e(TAG, "Unable to schedule CSL-Daily initialization", error)
        false
    }

    private fun initializeOnExecutor(): Boolean {
        if (module != null) return true
        if (closed) return false
        val initializedAt = SystemClock.elapsedRealtime()
        var activePhase = "start"
        var pendingModule: Module? = null
        try {
            activePhase = "manifest_validation"
            reportInitialization(activePhase, "start")
            val deploymentManifest = CslDailyDeploymentManifest.load(context)
            torchLiteRuntimeCompatibilityError(
                deploymentManifest.androidLiteRuntimeVersion,
            )?.let { error(it) }
            reportInitialization(activePhase, "complete", initializedAt)

            activePhase = "torch_thread_configuration"
            reportInitialization(activePhase, "start")
            val threadCount = resolveTorchThreads(
                Runtime.getRuntime().availableProcessors(),
                requestedTorchThreads,
            )
            PyTorchAndroid.setNumThreads(threadCount)
            reportInitialization(activePhase, "complete", initializedAt)

            activePhase = "model_asset_prepare"
            reportInitialization(activePhase, "start")
            val assetStartedAt = SystemClock.elapsedRealtime()
            val modelPath = assetFilePath(TRANSLATOR_MODEL_ASSET, deploymentManifest.modelSha256)
            val assetTimeMs = SystemClock.elapsedRealtime() - assetStartedAt
            reportInitialization(activePhase, "complete", initializedAt)

            activePhase = "lite_module_load"
            reportInitialization(activePhase, "start")
            val loadStartedAt = SystemClock.elapsedRealtime()
            val loadedModule = LiteModuleLoader.load(modelPath)
            pendingModule = loadedModule
            reportInitialization(activePhase, "complete", initializedAt)

            activePhase = "vocabulary_load"
            reportInitialization(activePhase, "start")
            val loadedVocabulary = CslDailyVocabulary.load(context)
            val loadTimeMs = SystemClock.elapsedRealtime() - loadStartedAt
            reportInitialization(activePhase, "complete", initializedAt)

            activePhase = "warmup_forward"
            reportInitialization(activePhase, "start")
            val warmupStartedAt = SystemClock.elapsedRealtime()
            val warmupFrames = 32
            val warmupInput = Tensor.fromBlob(
                FloatArray(3 * warmupFrames * CSL_DAILY_POINT_COUNT),
                longArrayOf(1, 3, warmupFrames.toLong(), CSL_DAILY_POINT_COUNT.toLong(), 1),
            )
            loadedModule.forward(IValue.from(warmupInput)).toTensor()
            val warmupTimeMs = SystemClock.elapsedRealtime() - warmupStartedAt
            reportInitialization(activePhase, "complete", initializedAt)

            if (closed) {
                destroyModuleSafely(loadedModule, "initialization cancelled")
                pendingModule = null
                return false
            }
            module = loadedModule
            pendingModule = null
            vocabulary = loadedVocabulary
            initializationError = null
            Log.i(
                PERF_TAG,
                "translator_init total_ms=${SystemClock.elapsedRealtime() - initializedAt} " +
                    "asset_ms=$assetTimeMs load_ms=$loadTimeMs warmup_ms=$warmupTimeMs " +
                    "torch_threads=$threadCount",
            )
            return true
        } catch (error: Throwable) {
            pendingModule?.let { destroyModuleSafely(it, "initialization failed") }
            module = null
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
    )

    suspend fun translate(framesFeature: FloatArray): TranslationResult {
        return inferenceExecutor.execute {
            if (module == null && !closed) initializeOnExecutor()
            val loadedModule = module ?: return@execute TranslationResult("", 0.0f)
            val loadedVocabulary = vocabulary
                ?: return@execute TranslationResult("", 0.0f)
            val valuesPerFrame = 3 * CSL_DAILY_POINT_COUNT
            if (framesFeature.isEmpty() || framesFeature.size % valuesPerFrame != 0) {
                Log.e(TAG, "Invalid holistic77 tensor size: ${framesFeature.size}")
                return@execute TranslationResult("", 0.0f)
            }
            val frameCount = framesFeature.size / valuesPerFrame
            try {
                val input = Tensor.fromBlob(
                    framesFeature,
                    longArrayOf(1, 3, frameCount.toLong(), CSL_DAILY_POINT_COUNT.toLong(), 1),
                )
                val startedAt = SystemClock.elapsedRealtime()
                val forwardStartedAt = SystemClock.elapsedRealtime()
                val output = loadedModule.forward(IValue.from(input)).toTensor()
                val forwardTimeMs = SystemClock.elapsedRealtime() - forwardStartedAt
                val shape = output.shape()
                require(shape.size == 3 && shape[0] == 1L && shape[2] == CSL_DAILY_CLASS_COUNT.toLong()) {
                    "Unexpected CSL-Daily logits shape: ${shape.contentToString()}"
                }
                val decodeStartedAt = SystemClock.elapsedRealtime()
                val logits = output.dataAsFloatArray
                val decoded = decoder.decode(
                    logits = logits,
                    timeSteps = shape[1].toInt(),
                    classCount = shape[2].toInt(),
                )
                val text = loadedVocabulary.render(decoded.tokenIds)
                val decodeTimeMs = SystemClock.elapsedRealtime() - decodeStartedAt
                Log.i(
                    PERF_TAG,
                    "translation frames=$frameCount output_steps=${shape[1]} " +
                        "total_ms=${SystemClock.elapsedRealtime() - startedAt} " +
                        "forward_ms=$forwardTimeMs decode_ms=$decodeTimeMs " +
                        "tokens=${decoded.tokenIds.size} confidence=${decoded.confidence} " +
                        "blank=${text.isBlank()}",
                )
                TranslationResult(
                    text = text,
                    confidence = decoded.confidence,
                    tokenIds = decoded.tokenIds,
                    logits = logits,
                    logitTimeSteps = shape[1].toInt(),
                    logitClassCount = shape[2].toInt(),
                )
            } catch (error: Throwable) {
                Log.e(TAG, "CSL-Daily inference failed", error)
                TranslationResult("", 0.0f)
            }
        }
    }

    fun close() {
        closed = true
        vocabulary = null
        inferenceExecutor.close {
            val loadedModule = module
            module = null
            loadedModule?.let { destroyModuleSafely(it, "translator closed") }
        }
    }

    private fun destroyModuleSafely(loadedModule: Module, reason: String) {
        runCatching { loadedModule.destroy() }
            .onFailure { Log.e(TAG, "Unable to release CSL-Daily module after $reason", it) }
    }

    private fun assetFilePath(assetName: String, expectedHash: String?): String {
        val file = File(context.filesDir, assetName)
        val versionFile = File(context.filesDir, "$assetName.sha256")
        if (
            file.isFile && file.length() > 0L && expectedHash != null &&
            versionFile.readTextOrNull() == expectedHash
        ) {
            return file.absolutePath
        }
        context.assets.open(assetName).use { input ->
            FileOutputStream(file, false).use { output -> input.copyTo(output) }
        }
        if (expectedHash != null) versionFile.writeText(expectedHash, Charsets.UTF_8)
        return file.absolutePath
    }

    private fun File.readTextOrNull(): String? = runCatching {
        if (isFile) readText(Charsets.UTF_8).trim() else null
    }.getOrNull()

    private fun reportInitialization(
        phase: String,
        event: String,
        initializedAt: Long? = null,
        detail: String? = null,
    ) {
        val elapsed = initializedAt?.let { " elapsed_ms=${SystemClock.elapsedRealtime() - it}" } ?: ""
        val suffix = detail?.let { " detail=$it" } ?: ""
        val message = "translator_init phase=$phase event=$event$elapsed$suffix"
        Log.i(PERF_TAG, message)
        initializationObserver?.invoke(message)
    }

    private companion object {
        const val TAG = "LightweightTranslator"
        const val PERF_TAG = "SRTPerf"
    }
}
