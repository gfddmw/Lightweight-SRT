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
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow

/**
 * Native ARM64 ONNX Runtime Mobile INT8 backend for local Chinese T5 sentence generation.
 *
 * Splits generation into one-shot Encoder (emitting all 6 layers' cross-attention K/V cache)
 * plus a cached 1-step Decoder supporting runtime beam width 1, 2, or 4 with zero PyTorch
 * qnnpack reduce_range warning spam.
 */
internal class OnnxLocalSentenceBackend(
    private val env: OrtEnvironment,
    private val encoderSession: OrtSession,
    private val decoderSession: OrtSession,
    val tokenizer: ChineseT5Tokenizer,
    val useAlternatives: Boolean,
    val defaultBeamWidth: Int,
    private val maxTargetTokens: Int,
    private val startTokenId: Int,
    private val eosTokenId: Int,
    private val suppressedTokenIds: IntArray,
) : AutoCloseable {

    fun generateIds(sourceIds: LongArray, beamWidth: Int = defaultBeamWidth): LongArray {
        require(beamWidth in 1..4) { "Unsupported beam width: $beamWidth" }
        val srcShape = longArrayOf(1L, sourceIds.size.toLong())
        val crossTensors = ArrayList<OnnxTensor>(NUM_LAYERS * 2)
        val crossBuffers = ArrayList<FloatArray>(NUM_LAYERS * 2)
        val crossShapes = ArrayList<LongArray>(NUM_LAYERS * 2)

        try {
            OnnxTensor.createTensor(env, LongBuffer.wrap(sourceIds), srcShape).use { srcTensor ->
                encoderSession.run(mapOf("source_ids" to srcTensor)).use { encResult ->
                    for (i in 0 until NUM_LAYERS * 2) {
                        val t = encResult[i] as OnnxTensor
                        val sh = t.info.shape
                        val fb = t.floatBuffer
                        val copy = FloatArray(fb.remaining())
                        fb.get(copy)
                        crossBuffers.add(copy)
                        crossShapes.add(sh)
                        crossTensors.add(OnnxTensor.createTensor(env, FloatBuffer.wrap(copy), sh))
                    }
                }
            }
            return if (beamWidth == 1) {
                runGreedy(crossTensors)
            } else {
                runBeam(crossTensors, beamWidth)
            }
        } finally {
            for (t in crossTensors) runCatching { t.close() }
        }
    }

    private fun runGreedy(crossTensors: List<OnnxTensor>): LongArray {
        val outIds = LongArray(maxTargetTokens)
        var outLen = 0
        var prevToken = startTokenId.toLong()
        var pastK = Array(NUM_LAYERS) { FloatArray(0) }
        var pastV = Array(NUM_LAYERS) { FloatArray(0) }

        for (pos in 0 until maxTargetTokens) {
            var allDone = false
            val feeds = HashMap<String, OnnxTensor>(1 + NUM_LAYERS * 4)
            val owned = ArrayList<OnnxTensor>(1 + NUM_LAYERS * 2)
            try {
                val tokTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(prevToken)), longArrayOf(1L, 1L))
                owned.add(tokTensor)
                feeds["input_ids"] = tokTensor
                val pastShape = longArrayOf(1L, NUM_HEADS.toLong(), pos.toLong(), HEAD_DIM.toLong())
                for (layer in 0 until NUM_LAYERS) {
                    val kt = OnnxTensor.createTensor(env, FloatBuffer.wrap(pastK[layer]), pastShape)
                    val vt = OnnxTensor.createTensor(env, FloatBuffer.wrap(pastV[layer]), pastShape)
                    owned.add(kt); owned.add(vt)
                    feeds[PAST_K_NAMES[layer]] = kt
                    feeds[PAST_V_NAMES[layer]] = vt
                    feeds[CROSS_K_NAMES[layer]] = crossTensors[2 * layer]
                    feeds[CROSS_V_NAMES[layer]] = crossTensors[2 * layer + 1]
                }

                decoderSession.run(feeds).use { decResult ->
                    val logitsTensor = decResult[0] as OnnxTensor
                    val lb = logitsTensor.floatBuffer
                    val vocabSize = lb.remaining()
                    val logits = FloatArray(vocabSize)
                    lb.get(logits)
                    for (sup in suppressedTokenIds) {
                        if (sup in 0 until vocabSize) logits[sup] = NEG_INF_SCORE
                    }
                    var bestId = 0
                    var bestVal = Float.NEGATIVE_INFINITY
                    for (v in 0 until vocabSize) {
                        if (logits[v] > bestVal) {
                            bestVal = logits[v]
                            bestId = v
                        }
                    }
                    outIds[outLen++] = bestId.toLong()
                    prevToken = bestId.toLong()
                    if (bestId == eosTokenId) {
                        return outIds.copyOf(outLen)
                    }
                    val nextK = Array(NUM_LAYERS) { layer ->
                        val fb = (decResult[1 + 2 * layer] as OnnxTensor).floatBuffer
                        FloatArray(fb.remaining()).also { fb.get(it) }
                    }
                    val nextV = Array(NUM_LAYERS) { layer ->
                        val fb = (decResult[2 + 2 * layer] as OnnxTensor).floatBuffer
                        FloatArray(fb.remaining()).also { fb.get(it) }
                    }
                    pastK = nextK
                    pastV = nextV
                }
            } finally {
                for (t in owned) runCatching { t.close() }
            }
        }
        return outIds.copyOf(outLen)
    }

    private fun runBeam(crossTensors: List<OnnxTensor>, width: Int): LongArray {
        val prevTokens = LongArray(width) { startTokenId.toLong() }
        val scores = FloatArray(width) { if (it == 0) 0f else NEG_INF_SCORE }
        val finished = BooleanArray(width)
        val lengths = IntArray(width)
        val sequences = Array(width) { LongArray(maxTargetTokens) }

        var pastK = Array(NUM_LAYERS) { FloatArray(0) }
        var pastV = Array(NUM_LAYERS) { FloatArray(0) }

        val topScores = FloatArray(width)
        val topParents = IntArray(width)
        val topTokens = IntArray(width)

        for (pos in 0 until maxTargetTokens) {
            var allDone = false
            val feeds = HashMap<String, OnnxTensor>(1 + NUM_LAYERS * 4)
            val owned = ArrayList<OnnxTensor>(1 + NUM_LAYERS * 2)
            try {
                val tokTensor = OnnxTensor.createTensor(
                    env,
                    LongBuffer.wrap(prevTokens),
                    longArrayOf(width.toLong(), 1L),
                )
                owned.add(tokTensor)
                feeds["input_ids"] = tokTensor
                val pastShape = longArrayOf(width.toLong(), NUM_HEADS.toLong(), pos.toLong(), HEAD_DIM.toLong())
                for (layer in 0 until NUM_LAYERS) {
                    val kt = OnnxTensor.createTensor(env, FloatBuffer.wrap(pastK[layer]), pastShape)
                    val vt = OnnxTensor.createTensor(env, FloatBuffer.wrap(pastV[layer]), pastShape)
                    owned.add(kt); owned.add(vt)
                    feeds[PAST_K_NAMES[layer]] = kt
                    feeds[PAST_V_NAMES[layer]] = vt
                    feeds[CROSS_K_NAMES[layer]] = crossTensors[2 * layer]
                    feeds[CROSS_V_NAMES[layer]] = crossTensors[2 * layer + 1]
                }

                decoderSession.run(feeds).use { decResult ->
                    val logitsTensor = decResult[0] as OnnxTensor
                    val lb = logitsTensor.floatBuffer
                    val totalLogits = lb.remaining()
                    val vocabSize = totalLogits / width
                    val logits = FloatArray(totalLogits)
                    lb.get(logits)

                    topScores.fill(Float.NEGATIVE_INFINITY)
                    topParents.fill(0)
                    topTokens.fill(eosTokenId)

                    for (b in 0 until width) {
                        val rowBase = b * vocabSize
                        val beamScore = scores[b]
                        if (finished[b]) {
                            considerCandidate(beamScore, b, eosTokenId, topScores, topParents, topTokens)
                            continue
                        }
                        for (sup in suppressedTokenIds) {
                            if (sup in 0 until vocabSize) logits[rowBase + sup] = NEG_INF_SCORE
                        }
                        var maxLogit = Float.NEGATIVE_INFINITY
                        for (v in 0 until vocabSize) {
                            val x = logits[rowBase + v]
                            if (x > maxLogit) maxLogit = x
                        }
                        val expFloor = maxLogit - 14.0f
                        var sumExp = 0.0
                        for (v in 0 until vocabSize) {
                            val x = logits[rowBase + v]
                            if (x > expFloor) {
                                sumExp += exp((x - maxLogit).toDouble())
                            }
                        }
                        val logNorm = (maxLogit.toDouble() + ln(sumExp)).toFloat()
                        val minKeep = topScores[width - 1]
                        val minNeededLogit = (minKeep - beamScore) + logNorm
                        for (v in 0 until vocabSize) {
                            val x = logits[rowBase + v]
                            if (x > minNeededLogit) {
                                considerCandidate(beamScore + (x - logNorm), b, v, topScores, topParents, topTokens)
                            }
                        }
                    }

                    val nextSeqs = Array(width) { LongArray(maxTargetTokens) }
                    val nextFinished = BooleanArray(width)
                    val nextLengths = IntArray(width)
                    for (k in 0 until width) {
                        val p = topParents[k]
                        val tok = topTokens[k]
                        scores[k] = topScores[k]
                        prevTokens[k] = tok.toLong()
                        System.arraycopy(sequences[p], 0, nextSeqs[k], 0, pos)
                        nextSeqs[k][pos] = tok.toLong()
                        val wasFin = finished[p]
                        nextLengths[k] = if (wasFin) lengths[p] else pos + 1
                        nextFinished[k] = wasFin || tok == eosTokenId
                    }
                    for (k in 0 until width) {
                        sequences[k] = nextSeqs[k]
                        finished[k] = nextFinished[k]
                        lengths[k] = nextLengths[k]
                    }

                    if (finished.all { it }) {
                        allDone = true
                    } else {
                        val stepLen = pos + 1
                        val perBeamFloats = NUM_HEADS * stepLen * HEAD_DIM
                        val nextK = Array(NUM_LAYERS) { layer ->
                            val fb = (decResult[1 + 2 * layer] as OnnxTensor).floatBuffer
                            val raw = FloatArray(fb.remaining()).also { fb.get(it) }
                            reorderCache(raw, topParents, width, perBeamFloats)
                        }
                        val nextV = Array(NUM_LAYERS) { layer ->
                            val fb = (decResult[2 + 2 * layer] as OnnxTensor).floatBuffer
                            val raw = FloatArray(fb.remaining()).also { fb.get(it) }
                            reorderCache(raw, topParents, width, perBeamFloats)
                        }
                        pastK = nextK
                        pastV = nextV
                    }
                }
            } finally {
                for (t in owned) runCatching { t.close() }
            }
            if (allDone) break
        }

        val anyFinished = finished.any { it }
        var bestIdx = 0
        var bestRanked = Float.NEGATIVE_INFINITY
        for (b in 0 until width) {
            if (anyFinished && !finished[b]) continue
            val penalty = ((5.0 + lengths[b].toDouble()) / 6.0).pow(0.6).toFloat()
            val ranked = scores[b] / penalty
            if (ranked > bestRanked) {
                bestRanked = ranked
                bestIdx = b
            }
        }
        return sequences[bestIdx].copyOf(lengths[bestIdx])
    }

    private fun reorderCache(
        raw: FloatArray,
        parents: IntArray,
        width: Int,
        perBeamFloats: Int,
    ): FloatArray {
        val reordered = FloatArray(width * perBeamFloats)
        for (k in 0 until width) {
            System.arraycopy(raw, parents[k] * perBeamFloats, reordered, k * perBeamFloats, perBeamFloats)
        }
        return reordered
    }

    private fun considerCandidate(
        score: Float,
        parent: Int,
        token: Int,
        topScores: FloatArray,
        topParents: IntArray,
        topTokens: IntArray,
    ) {
        val last = topScores.size - 1
        if (score <= topScores[last]) return
        var idx = last
        while (idx > 0 && score > topScores[idx - 1]) {
            topScores[idx] = topScores[idx - 1]
            topParents[idx] = topParents[idx - 1]
            topTokens[idx] = topTokens[idx - 1]
            idx--
        }
        topScores[idx] = score
        topParents[idx] = parent
        topTokens[idx] = token
    }

    override fun close() {
        runCatching { encoderSession.close() }
        runCatching { decoderSession.close() }
    }

    companion object {
        private const val TAG = "OnnxLocalSentenceBackend"
        private const val PERF_TAG = "SRTPerf"
        private const val NUM_LAYERS = 6
        private const val NUM_HEADS = 8
        private const val HEAD_DIM = 64
        private const val NEG_INF_SCORE = -10000.0f
        const val MANIFEST_ASSET = "gloss_sentence_onnx_manifest.json"

        private val PAST_K_NAMES = Array(NUM_LAYERS) { "past_k$it" }
        private val PAST_V_NAMES = Array(NUM_LAYERS) { "past_v$it" }
        private val CROSS_K_NAMES = Array(NUM_LAYERS) { "cross_k$it" }
        private val CROSS_V_NAMES = Array(NUM_LAYERS) { "cross_v$it" }

        fun isAvailable(context: Context): Boolean = runCatching {
            context.assets.list("")?.contains(MANIFEST_ASSET) == true
        }.getOrDefault(false)

        fun load(context: Context, threadCount: Int): OnnxLocalSentenceBackend {
            val startedAt = SystemClock.elapsedRealtime()
            val manifest = context.assets.open(MANIFEST_ASSET).bufferedReader(Charsets.UTF_8)
                .use { JsonParser.parseReader(it).asJsonObject }
            val vocabBytes = context.assets.open(LocalSentenceGenerator.VOCAB_ASSET).use { it.readBytes() }
            val data = JsonParser.parseString(vocabBytes.toString(Charsets.UTF_8)).asJsonObject
            val tokenizer = ChineseT5Tokenizer(
                data["tokens"].asJsonArray.map { it.asString },
                data["max_source_tokens"].asInt,
                sourceFormat = data["source_format"]?.asString ?: "boundaries",
            )
            val encAsset = manifest["encoder_asset"].asString
            val encHash = manifest["encoder_sha256"].asString
            val decAsset = manifest["decoder_asset"].asString
            val decHash = manifest["decoder_sha256"].asString

            val encPath = prepareAssetFile(context, encAsset, encHash)
            val decPath = prepareAssetFile(context, decAsset, decHash)
            val assetMs = SystemClock.elapsedRealtime() - startedAt

            val loadStart = SystemClock.elapsedRealtime()
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(threadCount)
                setInterOpNumThreads(1)
            }
            val encSession = env.createSession(encPath, opts)
            val decSession = env.createSession(decPath, opts)
            val loadMs = SystemClock.elapsedRealtime() - loadStart

            val suppressed = manifest.getAsJsonArray("suppressed_token_ids")
                .map { it.asInt }
                .toIntArray()
            val beamWidth = manifest["beam_width"]?.asInt ?: 2
            Log.i(
                PERF_TAG,
                "onnx_t5_init threads=$threadCount beam=$beamWidth asset_ms=$assetMs load_ms=$loadMs",
            )
            return OnnxLocalSentenceBackend(
                env = env,
                encoderSession = encSession,
                decoderSession = decSession,
                tokenizer = tokenizer,
                useAlternatives = manifest["use_recognition_alternatives"]?.asBoolean ?: false,
                defaultBeamWidth = beamWidth,
                maxTargetTokens = manifest["max_target_tokens"]?.asInt ?: 96,
                startTokenId = manifest["decoder_start_token_id"]?.asInt ?: 101,
                eosTokenId = manifest["eos_token_id"]?.asInt ?: 102,
                suppressedTokenIds = suppressed,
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
            check(tmp.renameTo(file)) { "Unable to stage ONNX sentence asset $assetName" }
            marker.writeText(expectedHash, Charsets.UTF_8)
            return file.absolutePath
        }
    }
}
