package com.example.srt_app.ml

import android.content.Context
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.CancellationException

/** Trained gloss-to-Chinese model (Qwen2.5-0.5B ONNX INT4 -> T5 ONNX INT8). Never falls back to a network service. */
class LocalSentenceGenerator(
    context: Context,
    @Suppress("UNUSED_PARAMETER") private val preferOnnxRuntime: Boolean = true,
) : SentenceGenerator, AutoCloseable {
    private val application = context.applicationContext
    private val executor = InferenceExecutor("SRT-Sentence")
    @Volatile private var qwenBackend: OnnxQwenSentenceBackend? = null
    @Volatile private var onnxBackend: OnnxLocalSentenceBackend? = null
    private var chineseTokenizer: ChineseT5Tokenizer? = null
    private var useAlternatives = false
    @Volatile private var closed = false
    private val sentenceCache = object : LinkedHashMap<String, String>(CACHE_CAPACITY, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, String>?): Boolean =
            size > CACHE_CAPACITY
    }

    /** Preload and cache the local sentence model off the UI thread so the first utterance has no cold start. */
    suspend fun warmup(): Boolean = runCatching {
        executor.execute {
            if (!closed) initialize()
            qwenBackend != null || onnxBackend != null
        }
    }.getOrElse { error ->
        if (!closed) Log.w(TAG, "Local sentence model warmup failed", error)
        false
    }

    private fun initialize() {
        check(!closed)
        if (qwenBackend != null || onnxBackend != null) return
        val startedAt = SystemClock.elapsedRealtime()
        try {
            if (OnnxQwenSentenceBackend.isAvailable(application)) {
                val threads = recommendedTorchThreads(Runtime.getRuntime().availableProcessors())
                val loaded = OnnxQwenSentenceBackend.load(application, threads)
                qwenBackend = loaded
                useAlternatives = false
                Log.i(
                    PERF_TAG,
                    "sentence_init runtime=onnx_qwen25_int4 total_ms=${SystemClock.elapsedRealtime() - startedAt} " +
                        "threads=$threads",
                )
                return
            }
            if (OnnxLocalSentenceBackend.isAvailable(application)) {
                val threads = recommendedTorchThreads(Runtime.getRuntime().availableProcessors())
                val loaded = OnnxLocalSentenceBackend.load(application, threads)
                onnxBackend = loaded
                chineseTokenizer = loaded.tokenizer
                useAlternatives = loaded.useAlternatives
                Log.i(
                    PERF_TAG,
                    "sentence_init runtime=onnx_int8 total_ms=${SystemClock.elapsedRealtime() - startedAt} " +
                        "threads=$threads beam=${loaded.defaultBeamWidth}",
                )
                return
            }
            error("No bundled ONNX sentence model found in assets")
        } catch (_: Exception) {
            throw SentenceTranslationException(SentenceFailure.LocalModelUnavailable)
        }
    }

    override suspend fun generate(gloss: String, previousSentences: List<String>): String =
        generate(SentenceRecognition(gloss), previousSentences)

    override suspend fun generate(recognition: SentenceRecognition, previousSentences: List<String>): String =
        generateCancellable(recognition, previousSentences) { false }

    suspend fun generateCancellable(
        recognition: SentenceRecognition,
        @Suppress("UNUSED_PARAMETER") previousSentences: List<String>,
        shouldCancel: () -> Boolean,
    ): String = executor.execute {
        if (shouldCancel()) throw CancellationException("Local sentence generation cancelled before start")
        val startedAt = SystemClock.elapsedRealtime()
        initialize()
        if (shouldCancel()) throw CancellationException("Local sentence generation cancelled after init")
        val cacheKey = if (!useAlternatives) recognition.gloss.trim() else null
        if (cacheKey != null) {
            sentenceCache[cacheKey]?.let { cached ->
                val guardFailure = CriticalSentenceGuard.validate(
                    recognition.gloss,
                    cached,
                    recognition.alternatives.map { it.gloss to it.relativeWeight },
                )
                if (guardFailure == null) {
                    Log.i(PERF_TAG, "sentence_gen mode=offline ms=${SystemClock.elapsedRealtime() - startedAt} cache_hit=true")
                    return@execute cached
                }
            }
        }
        val activeQwen = qwenBackend
        if (activeQwen != null) {
            try {
                val res = activeQwen.generateSentence(recognition.gloss)
                val sentence = res.text
                require(sentence.isNotBlank() && sentence.any { it in '\u3400'..'\u9fff' })
                when (CriticalSentenceGuard.validate(
                    recognition.gloss,
                    sentence,
                    recognition.alternatives.map { it.gloss to it.relativeWeight },
                )) {
                    CriticalGuardFailure.AmbiguousRecognition -> throw SentenceTranslationException(SentenceFailure.AmbiguousRecognition)
                    CriticalGuardFailure.ChangedCriticalMeaning -> throw SentenceTranslationException(SentenceFailure.UnsafeTranslation)
                    null -> {
                        if (cacheKey != null) sentenceCache[cacheKey] = sentence
                        Log.i(
                            PERF_TAG,
                            "sentence_gen mode=offline runtime=onnx_qwen25_int4 total_ms=${SystemClock.elapsedRealtime() - startedAt} " +
                                "prefill_ms=${res.prefillMs} decode_ms=${res.decodeMs} " +
                                "src_tokens=${res.promptTokens} out_tokens=${res.generatedTokens} cache_hit=false",
                        )
                        return@execute sentence
                    }
                }
            } catch (error: CancellationException) {
                throw error
            } catch (error: SentenceTranslationException) {
                throw error
            } catch (_: Exception) {
                throw SentenceTranslationException(SentenceFailure.LocalGenerationError)
            }
        }

        val activeOnnx = onnxBackend ?: throw SentenceTranslationException(SentenceFailure.LocalModelUnavailable)
        val tokenizer = chineseTokenizer ?: throw SentenceTranslationException(SentenceFailure.LocalModelUnavailable)
        val ids = try {
            val modelInput = if (useAlternatives) recognition else recognition.copy(alternatives = emptyList())
            tokenizer.encode(modelInput)
        } catch (_: IllegalArgumentException) {
            throw SentenceTranslationException(SentenceFailure.InputTooLong)
        }
        try {
            val forwardStartedAt = SystemClock.elapsedRealtime()
            val output = activeOnnx.generateIds(ids, shouldCancel = shouldCancel)
            val forwardMs = SystemClock.elapsedRealtime() - forwardStartedAt
            val sentence = tokenizer.decode(output)
            require(sentence.isNotBlank() && sentence.any { it in '\u3400'..'\u9fff' })
            when (CriticalSentenceGuard.validate(
                recognition.gloss,
                sentence,
                recognition.alternatives.map { it.gloss to it.relativeWeight },
            )) {
                CriticalGuardFailure.AmbiguousRecognition -> throw SentenceTranslationException(SentenceFailure.AmbiguousRecognition)
                CriticalGuardFailure.ChangedCriticalMeaning -> throw SentenceTranslationException(SentenceFailure.UnsafeTranslation)
                null -> {
                    if (cacheKey != null) sentenceCache[cacheKey] = sentence
                    Log.i(
                        PERF_TAG,
                        "sentence_gen mode=offline runtime=onnx_int8_b${activeOnnx.defaultBeamWidth} " +
                            "total_ms=${SystemClock.elapsedRealtime() - startedAt} " +
                            "forward_ms=$forwardMs src_tokens=${ids.size} out_tokens=${output.size} cache_hit=false",
                    )
                    sentence
                }
            }
        } catch (error: CancellationException) {
            throw error
        } catch (error: SentenceTranslationException) {
            throw error
        } catch (_: Exception) {
            throw SentenceTranslationException(SentenceFailure.LocalGenerationError)
        }
    }

    override fun close() {
        closed = true
        executor.close {
            qwenBackend?.close()
            qwenBackend = null
            onnxBackend?.close()
            onnxBackend = null
            chineseTokenizer = null
            sentenceCache.clear()
        }
    }

    companion object {
        private const val TAG = "LocalSentenceGenerator"
        private const val PERF_TAG = "SRTPerf"
        private const val CACHE_CAPACITY = 64
        const val MODEL_ASSET = "gloss_sentence_small.ptl"
        const val VOCAB_ASSET = "gloss_sentence_vocab.json"
        const val MANIFEST_ASSET = "gloss_sentence_manifest.json"
    }
}
