package com.example.srt_app.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.gson.JsonParser
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * Native ARM64 ONNX Runtime Mobile 4-bit (MatMulNBits) backend for LoRA fine-tuned
 * Qwen2.5-0.5B-Instruct gloss-to-Chinese sentence generation.
 *
 * Uses a single unified KV-cache graph: step 0 prefills the short prompt (`L` tokens)
 * and subsequent steps decode 1 token at a time with GQA KV-cache (`2` KV heads x `64` dim).
 */
internal class OnnxQwenSentenceBackend(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    val tokenizer: Qwen2BpeTokenizer,
    private val numLayers: Int,
    private val numKvHeads: Int,
    private val headDim: Int,
    private val maxNewTokens: Int,
) : AutoCloseable {

    private val pastKNames = Array(numLayers) { "past_k$it" }
    private val pastVNames = Array(numLayers) { "past_v$it" }

    data class GenerationMetrics(
        val text: String,
        val promptTokens: Int,
        val generatedTokens: Int,
        val prefillMs: Long,
        val decodeMs: Long,
        val totalMs: Long,
    )

    fun generateSentence(gloss: String): GenerationMetrics {
        val startedAt = SystemClock.elapsedRealtime()
        val promptIds = tokenizer.encodeGlossPrompt(gloss)
        val outIds = LongArray(maxNewTokens)
        var outLen = 0

        var pastK = Array(numLayers) { FloatArray(0) }
        var pastV = Array(numLayers) { FloatArray(0) }
        var pastLen = 0L
        var curIds = promptIds
        var prefillMs = 0L

        for (step in 0 until maxNewTokens) {
            val stepStart = SystemClock.elapsedRealtime()
            val feeds = HashMap<String, OnnxTensor>(1 + numLayers * 2)
            val owned = ArrayList<OnnxTensor>(1 + numLayers * 2)
            var nextToken = tokenizer.imEndId
            try {
                val idTensor = OnnxTensor.createTensor(
                    env,
                    LongBuffer.wrap(curIds),
                    longArrayOf(1L, curIds.size.toLong()),
                )
                owned.add(idTensor)
                feeds["input_ids"] = idTensor

                val pastShape = longArrayOf(1L, numKvHeads.toLong(), pastLen, headDim.toLong())
                for (layer in 0 until numLayers) {
                    val kt = OnnxTensor.createTensor(env, FloatBuffer.wrap(pastK[layer]), pastShape)
                    val vt = OnnxTensor.createTensor(env, FloatBuffer.wrap(pastV[layer]), pastShape)
                    owned.add(kt)
                    owned.add(vt)
                    feeds[pastKNames[layer]] = kt
                    feeds[pastVNames[layer]] = vt
                }

                session.run(feeds).use { result ->
                    val lb = (result[0] as OnnxTensor).floatBuffer
                    val vocabSize = lb.remaining()
                    val logits = FloatArray(vocabSize)
                    lb.get(logits)

                    // Guard against rare 4-bit greedy token repetition loops (allows valid 2x reduplication like 好好/看看).
                    if (outLen >= 2 && outIds[outLen - 1] == outIds[outLen - 2]) {
                        val repId = outIds[outLen - 1].toInt()
                        if (repId in 0 until vocabSize) logits[repId] = Float.NEGATIVE_INFINITY
                    }
                    if (outLen >= 4 &&
                        outIds[outLen - 1] == outIds[outLen - 3] &&
                        outIds[outLen - 2] == outIds[outLen - 4]
                    ) {
                        val repId = outIds[outLen - 2].toInt()
                        if (repId in 0 until vocabSize) logits[repId] = Float.NEGATIVE_INFINITY
                    }

                    var bestId = 0
                    var bestVal = Float.NEGATIVE_INFINITY
                    for (v in 0 until vocabSize) {
                        val x = logits[v]
                        if (x > bestVal) {
                            bestVal = x
                            bestId = v
                        }
                    }
                    nextToken = bestId
                    if (step == 0) {
                        prefillMs = SystemClock.elapsedRealtime() - stepStart
                    }
                    if (nextToken != tokenizer.imEndId && nextToken != tokenizer.eosId && step + 1 < maxNewTokens) {
                        val nextK = Array(numLayers) { layer ->
                            val fb = (result[1 + 2 * layer] as OnnxTensor).floatBuffer
                            FloatArray(fb.remaining()).also { fb.get(it) }
                        }
                        val nextV = Array(numLayers) { layer ->
                            val fb = (result[2 + 2 * layer] as OnnxTensor).floatBuffer
                            FloatArray(fb.remaining()).also { fb.get(it) }
                        }
                        pastK = nextK
                        pastV = nextV
                        pastLen += curIds.size.toLong()
                    }
                }
            } finally {
                for (t in owned) runCatching { t.close() }
            }

            if (nextToken == tokenizer.imEndId || nextToken == tokenizer.eosId) {
                break
            }
            outIds[outLen++] = nextToken.toLong()
            curIds = longArrayOf(nextToken.toLong())
        }

        val text = tokenizer.decode(outIds.copyOf(outLen), skipSpecialTokens = true)
            .replace("\n", "")
            .replace("\r", "")
            .trim()
        val totalMs = SystemClock.elapsedRealtime() - startedAt
        return GenerationMetrics(
            text = text,
            promptTokens = promptIds.size,
            generatedTokens = outLen,
            prefillMs = prefillMs,
            decodeMs = (totalMs - prefillMs).coerceAtLeast(0L),
            totalMs = totalMs,
        )
    }

    override fun close() {
        runCatching { session.close() }
    }

    companion object {
        private const val PERF_TAG = "SRTPerf"
        const val MANIFEST_ASSET = "gloss_sentence_qwen25_manifest.json"

        fun isAvailable(context: Context): Boolean = runCatching {
            context.assets.list("")?.contains(MANIFEST_ASSET) == true
        }.getOrDefault(false)

        fun load(context: Context, threadCount: Int): OnnxQwenSentenceBackend {
            val startedAt = SystemClock.elapsedRealtime()
            val manifest = context.assets.open(MANIFEST_ASSET).bufferedReader(Charsets.UTF_8)
                .use { JsonParser.parseReader(it).asJsonObject }
            val modelAsset = manifest["model_asset"].asString
            val modelHash = manifest["model_sha256"].asString
            val tokAsset = manifest["tokenizer_asset"].asString

            val tokJson = context.assets.open(tokAsset).bufferedReader(Charsets.UTF_8).use { it.readText() }
            val tokenizer = Qwen2BpeTokenizer.fromJson(tokJson)
            val modelPath = prepareAssetFile(context, modelAsset, modelHash)
            val assetMs = SystemClock.elapsedRealtime() - startedAt

            val loadStart = SystemClock.elapsedRealtime()
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(threadCount)
                setInterOpNumThreads(1)
            }
            val session = env.createSession(modelPath, opts)
            val loadMs = SystemClock.elapsedRealtime() - loadStart
            Log.i(
                PERF_TAG,
                "onnx_qwen25_init threads=$threadCount asset_ms=$assetMs load_ms=$loadMs " +
                    "vocab=${manifest["vocab_size"].asInt}",
            )
            return OnnxQwenSentenceBackend(
                env = env,
                session = session,
                tokenizer = tokenizer,
                numLayers = manifest["num_layers"]?.asInt ?: 24,
                numKvHeads = manifest["num_kv_heads"]?.asInt ?: 2,
                headDim = manifest["head_dim"]?.asInt ?: 64,
                maxNewTokens = manifest["max_new_tokens"]?.asInt ?: 64,
            )
        }

        private fun prepareAssetFile(context: Context, assetName: String, expectedHash: String): String {
            val file = File(context.filesDir, assetName)
            val marker = File(context.filesDir, "$assetName.sha256")
            val cached = runCatching { if (marker.isFile) marker.readText(Charsets.UTF_8).trim() else null }.getOrNull()
            if (file.isFile && file.length() > 0L && cached == expectedHash) {
                return file.absolutePath
            }
            val tmp = File(context.filesDir, "$assetName.tmp")
            context.assets.open(assetName).use { input ->
                FileOutputStream(tmp, false).use { output -> input.copyTo(output) }
            }
            check(tmp.renameTo(file)) { "Unable to stage Qwen2.5 ONNX asset $assetName" }
            marker.writeText(expectedHash, Charsets.UTF_8)
            return file.absolutePath
        }
    }
}
