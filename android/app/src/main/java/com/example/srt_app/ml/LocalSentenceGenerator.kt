package com.example.srt_app.ml

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.gson.JsonParser
import kotlinx.coroutines.CancellationException
import org.pytorch.IValue
import org.pytorch.LiteModuleLoader
import org.pytorch.Module
import org.pytorch.Tensor
import java.io.File
import java.io.InputStream
import java.security.MessageDigest

/** Trained gloss-to-Chinese model (Qwen2.5-0.5B ONNX INT4 -> T5 ONNX INT8 -> PyTorch Lite). Never falls back to a network service. */
class LocalSentenceGenerator(
    context: Context,
    private val preferOnnxRuntime: Boolean = true,
) : SentenceGenerator, AutoCloseable {
    private val application = context.applicationContext
    private val executor = InferenceExecutor("SRT-Sentence")
    @Volatile private var qwenBackend: OnnxQwenSentenceBackend? = null
    @Volatile private var onnxBackend: OnnxLocalSentenceBackend? = null
    @Volatile private var module: Module? = null
    private var vocabulary: LocalSentenceVocabulary? = null
    private var chineseTokenizer: ChineseT5Tokenizer? = null
    private var useAlternatives = true
    @Volatile private var closed = false
    private val sentenceCache = object : LinkedHashMap<String, String>(CACHE_CAPACITY, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, String>?): Boolean =
            size > CACHE_CAPACITY
    }

    /** Preload and cache the local sentence model off the UI thread so the first utterance has no cold start. */
    suspend fun warmup(): Boolean = runCatching {
        executor.execute {
            if (!closed) initialize()
            qwenBackend != null || onnxBackend != null || module != null
        }
    }.getOrElse { error ->
        if (!closed) Log.w(TAG, "Local sentence model warmup failed", error)
        false
    }

    private fun initialize() {
        check(!closed)
        if (qwenBackend != null || onnxBackend != null || module != null) return
        val startedAt = SystemClock.elapsedRealtime()
        try {
            if (preferOnnxRuntime && OnnxQwenSentenceBackend.isAvailable(application)) {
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
            if (preferOnnxRuntime && OnnxLocalSentenceBackend.isAvailable(application)) {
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

            val manifest = application.assets.open(MANIFEST_ASSET).bufferedReader(Charsets.UTF_8)
                .use { JsonParser.parseReader(it).asJsonObject }
            require(manifest["schema_version"].asInt in 1..2)
            require(manifest["android_lite_runtime_version"].asString == CSL_DAILY_ANDROID_LITE_RUNTIME_VERSION)
            val vocabBytes = application.assets.open(VOCAB_ASSET).use { it.readBytes() }
            require(digest(vocabBytes) == manifest["vocabulary_sha256"].asString)
            val data = JsonParser.parseString(vocabBytes.toString(Charsets.UTF_8)).asJsonObject
            val t5 = data["source_mode"]?.asString == "wordpiece_t5"
            val codec = if (t5) null else LocalSentenceVocabulary(
                data["source_tokens"].asJsonArray.map { it.asString },
                data["target_tokens"].asJsonArray.map { it.asString },
                data["max_source_tokens"].asInt,
                data["source_mode"]?.asString ?: "gloss",
            )
            val tokenizer = if (t5) ChineseT5Tokenizer(
                data["tokens"].asJsonArray.map { it.asString }, data["max_source_tokens"].asInt,
                sourceFormat = data["source_format"]?.asString ?: "boundaries",
            ) else null
            val modelHash = manifest["model_sha256"].asString
            val expectedBytes = manifest["model_bytes"]?.asLong
            require(Regex("[a-f0-9]{64}").matches(modelHash))
            val modelFile = File(application.filesDir, "sentence-$modelHash.ptl")
            val markerFile = File(application.filesDir, "sentence-$modelHash.ptl.sha256")
            val copyStartedAt = SystemClock.elapsedRealtime()
            val markerValid = modelFile.isFile &&
                modelFile.length() > 0L &&
                (expectedBytes == null || modelFile.length() == expectedBytes) &&
                runCatching { markerFile.takeIf { it.isFile }?.readText(Charsets.UTF_8)?.trim() == modelHash }.getOrDefault(false)
            if (!markerValid) {
                val alreadyVerified = modelFile.isFile &&
                    modelFile.length() > 0L &&
                    modelFile.inputStream().use(::digestStream) == modelHash
                if (!alreadyVerified) {
                    val temporary = File(application.filesDir, "sentence-$modelHash.tmp")
                    application.assets.open(MODEL_ASSET).use { source ->
                        temporary.outputStream().use { destination -> source.copyTo(destination) }
                    }
                    require(temporary.inputStream().use(::digestStream) == modelHash)
                    check(temporary.renameTo(modelFile))
                }
                markerFile.writeText(modelHash, Charsets.UTF_8)
            }
            val assetMs = SystemClock.elapsedRealtime() - copyStartedAt
            val loadStartedAt = SystemClock.elapsedRealtime()
            val loaded = LiteModuleLoader.load(modelFile.absolutePath)
            val loadMs = SystemClock.elapsedRealtime() - loadStartedAt
            vocabulary = codec
            chineseTokenizer = tokenizer
            useAlternatives = manifest["use_recognition_alternatives"]?.asBoolean ?: true
            module = loaded
            Log.i(
                PERF_TAG,
                "sentence_init runtime=pytorch_lite total_ms=${SystemClock.elapsedRealtime() - startedAt} " +
                    "asset_ms=$assetMs load_ms=$loadMs marker_hit=$markerValid",
            )
        } catch (_: Exception) {
            throw SentenceTranslationException(SentenceFailure.LocalModelUnavailable)
        }
    }

    override suspend fun generate(gloss: String, previousSentences: List<String>): String =
        generate(SentenceRecognition(gloss), previousSentences)

    override suspend fun generate(recognition: SentenceRecognition, previousSentences: List<String>): String = executor.execute {
        val startedAt = SystemClock.elapsedRealtime()
        initialize()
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
                when (CriticalSentenceGuard.validate(recognition.gloss, sentence,
                    recognition.alternatives.map { it.gloss to it.relativeWeight })) {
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
        val ids = try {
            val modelInput = if (useAlternatives) recognition else recognition.copy(alternatives = emptyList())
            chineseTokenizer?.encode(modelInput) ?: vocabulary!!.encode(recognition.gloss)
        } catch (_: IllegalArgumentException) {
            throw SentenceTranslationException(SentenceFailure.InputTooLong)
        }
        try {
            val forwardStartedAt = SystemClock.elapsedRealtime()
            val activeOnnx = onnxBackend
            val output: LongArray
            val runtimeTag: String
            if (activeOnnx != null) {
                output = activeOnnx.generateIds(ids)
                runtimeTag = "onnx_int8_b${activeOnnx.defaultBeamWidth}"
            } else {
                val input = Tensor.fromBlob(ids, longArrayOf(1, ids.size.toLong()))
                output = module!!.forward(IValue.from(input)).toTensor().dataAsLongArray
                runtimeTag = "pytorch_lite"
            }
            val forwardMs = SystemClock.elapsedRealtime() - forwardStartedAt
            val sentence = chineseTokenizer?.decode(output) ?: vocabulary!!.decode(output)
            require(sentence.isNotBlank() && sentence.any { it in '\u3400'..'\u9fff' })
            when (CriticalSentenceGuard.validate(recognition.gloss, sentence,
                recognition.alternatives.map { it.gloss to it.relativeWeight })) {
                CriticalGuardFailure.AmbiguousRecognition -> throw SentenceTranslationException(SentenceFailure.AmbiguousRecognition)
                CriticalGuardFailure.ChangedCriticalMeaning -> throw SentenceTranslationException(SentenceFailure.UnsafeTranslation)
                null -> {
                    if (cacheKey != null) sentenceCache[cacheKey] = sentence
                    Log.i(
                        PERF_TAG,
                        "sentence_gen mode=offline runtime=$runtimeTag total_ms=${SystemClock.elapsedRealtime() - startedAt} " +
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
            module?.destroy()
            module = null
            vocabulary = null
            chineseTokenizer = null
            sentenceCache.clear()
        }
    }

    private fun digest(bytes: ByteArray): String = MessageDigest.getInstance("SHA-256")
        .digest(bytes).joinToString("") { "%02x".format(it) }

    private fun digestStream(stream: InputStream): String {
        val sha = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(64 * 1024)
        while (true) {
            val count = stream.read(buffer)
            if (count < 0) break
            if (count > 0) sha.update(buffer, 0, count)
        }
        return sha.digest().joinToString("") { "%02x".format(it) }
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
