package com.example.srt_app.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.gson.JsonParser
import kotlinx.coroutines.CancellationException
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow

/**
 * Native ARM64 ONNX Runtime Mobile INT8 backend for local Chinese T5 sentence generation.
 *
 * Optimizations:
 * - Zero-copy mmap loading from uncompressed APK assets (avoids duplicating ~101 MB into filesDir).
 * - Zero-copy KV-cache tensor handoff across steps when beam parents remain in identity order
 *   (always zero-copy for greedy decoding).
 * - Cooperative per-step cancellation hook so superseded speculative decodes abort immediately.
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

    fun generateIds(
        sourceIds: LongArray,
        beamWidth: Int = defaultBeamWidth,
        shouldCancel: () -> Boolean = { false },
    ): LongArray {
        require(beamWidth in 1..4) { "Unsupported beam width: $beamWidth" }
        if (shouldCancel()) throw CancellationException("Speculative decode cancelled before encoder")
        val srcShape = longArrayOf(1L, sourceIds.size.toLong())
        OnnxTensor.createTensor(env, LongBuffer.wrap(sourceIds), srcShape).use { srcTensor ->
            encoderSession.run(mapOf("source_ids" to srcTensor)).use { encResult ->
                if (shouldCancel()) throw CancellationException("Speculative decode cancelled after encoder")
                val crossTensors = Array(NUM_LAYERS * 2) { i -> encResult[i] as OnnxTensor }
                return if (beamWidth == 1) {
                    runGreedy(crossTensors, shouldCancel)
                } else {
                    runBeam(crossTensors, beamWidth, shouldCancel)
                }
            }
        }
    }

    private fun runGreedy(
        crossTensors: Array<OnnxTensor>,
        shouldCancel: () -> Boolean,
    ): LongArray {
        val outIds = LongArray(maxTargetTokens)
        var outLen = 0
        val tokenBuf = LongArray(1) { startTokenId.toLong() }
        val tokenShape = longArrayOf(1L, 1L)
        val feeds = HashMap<String, OnnxTensor>(1 + NUM_LAYERS * 4)
        for (layer in 0 until NUM_LAYERS) {
            feeds[CROSS_K_NAMES[layer]] = crossTensors[2 * layer]
            feeds[CROSS_V_NAMES[layer]] = crossTensors[2 * layer + 1]
        }

        val emptyPastShape = longArrayOf(1L, NUM_HEADS.toLong(), 0L, HEAD_DIM.toLong())
        val emptyPastBuf = FloatArray(0)
        var prevResult: OrtSession.Result? = null
        var logitsBuf: FloatArray? = null

        try {
            for (pos in 0 until maxTargetTokens) {
                if (shouldCancel()) throw CancellationException("Speculative greedy decode cancelled at step $pos")
                val stepOwned = ArrayList<OnnxTensor>(1 + if (prevResult == null) NUM_LAYERS * 2 else 0)
                var currentResult: OrtSession.Result? = null
                try {
                    val tokTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(tokenBuf), tokenShape)
                    stepOwned.add(tokTensor)
                    feeds["input_ids"] = tokTensor

                    val cachedPrev = prevResult
                    if (cachedPrev == null) {
                        for (layer in 0 until NUM_LAYERS) {
                            val kt = OnnxTensor.createTensor(env, FloatBuffer.wrap(emptyPastBuf), emptyPastShape)
                            val vt = OnnxTensor.createTensor(env, FloatBuffer.wrap(emptyPastBuf), emptyPastShape)
                            stepOwned.add(kt)
                            stepOwned.add(vt)
                            feeds[PAST_K_NAMES[layer]] = kt
                            feeds[PAST_V_NAMES[layer]] = vt
                        }
                    } else {
                        // Zero-copy handoff: reuse previous step's native present_k/v tensors directly.
                        for (layer in 0 until NUM_LAYERS) {
                            feeds[PAST_K_NAMES[layer]] = cachedPrev[1 + 2 * layer] as OnnxTensor
                            feeds[PAST_V_NAMES[layer]] = cachedPrev[2 + 2 * layer] as OnnxTensor
                        }
                    }

                    currentResult = decoderSession.run(feeds)
                    val lb = (currentResult[0] as OnnxTensor).floatBuffer
                    val vocabSize = lb.remaining()
                    val logits = logitsBuf?.takeIf { it.size == vocabSize } ?: FloatArray(vocabSize).also { logitsBuf = it }
                    lb.get(logits)
                    for (sup in suppressedTokenIds) {
                        if (sup in 0 until vocabSize) logits[sup] = NEG_INF_SCORE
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
                    outIds[outLen++] = bestId.toLong()
                    tokenBuf[0] = bestId.toLong()
                    if (bestId == eosTokenId) {
                        currentResult.close()
                        currentResult = null
                        return outIds.copyOf(outLen)
                    }

                    // Release previous step's native result and promote currentResult for next step.
                    prevResult?.close()
                    prevResult = currentResult
                    currentResult = null
                } finally {
                    currentResult?.let { runCatching { it.close() } }
                    for (t in stepOwned) runCatching { t.close() }
                }
            }
            return outIds.copyOf(outLen)
        } finally {
            prevResult?.let { runCatching { it.close() } }
        }
    }

    private fun runBeam(
        crossTensors: Array<OnnxTensor>,
        width: Int,
        shouldCancel: () -> Boolean,
    ): LongArray {
        val prevTokens = LongArray(width) { startTokenId.toLong() }
        val tokenShape = longArrayOf(width.toLong(), 1L)
        val scores = FloatArray(width) { if (it == 0) 0f else NEG_INF_SCORE }
        val finished = BooleanArray(width)
        val lengths = IntArray(width)
        val sequences = Array(width) { LongArray(maxTargetTokens) }

        val topScores = FloatArray(width)
        val topParents = IntArray(width)
        val topTokens = IntArray(width)

        val feeds = HashMap<String, OnnxTensor>(1 + NUM_LAYERS * 4)
        for (layer in 0 until NUM_LAYERS) {
            feeds[CROSS_K_NAMES[layer]] = crossTensors[2 * layer]
            feeds[CROSS_V_NAMES[layer]] = crossTensors[2 * layer + 1]
        }

        // Either hold direct native Result from previous step (zero-copy when parents == [0..width-1])
        // or reordered FloatArrays when beam parents were permuted.
        var prevZeroCopyResult: OrtSession.Result? = null
        var pastK: Array<FloatArray>? = Array(NUM_LAYERS) { FloatArray(0) }
        var pastV: Array<FloatArray>? = Array(NUM_LAYERS) { FloatArray(0) }
        var logitsBuf: FloatArray? = null

        try {
            for (pos in 0 until maxTargetTokens) {
                if (shouldCancel()) throw CancellationException("Speculative beam decode cancelled at step $pos")
                var allDone = false
                val stepOwned = ArrayList<OnnxTensor>(1 + NUM_LAYERS * 2)
                var currentResult: OrtSession.Result? = null
                try {
                    val tokTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(prevTokens), tokenShape)
                    stepOwned.add(tokTensor)
                    feeds["input_ids"] = tokTensor

                    val cachedPrev = prevZeroCopyResult
                    if (cachedPrev != null) {
                        for (layer in 0 until NUM_LAYERS) {
                            feeds[PAST_K_NAMES[layer]] = cachedPrev[1 + 2 * layer] as OnnxTensor
                            feeds[PAST_V_NAMES[layer]] = cachedPrev[2 + 2 * layer] as OnnxTensor
                        }
                    } else {
                        val pk = pastK!!
                        val pv = pastV!!
                        val pastShape = longArrayOf(width.toLong(), NUM_HEADS.toLong(), pos.toLong(), HEAD_DIM.toLong())
                        for (layer in 0 until NUM_LAYERS) {
                            val kt = OnnxTensor.createTensor(env, FloatBuffer.wrap(pk[layer]), pastShape)
                            val vt = OnnxTensor.createTensor(env, FloatBuffer.wrap(pv[layer]), pastShape)
                            stepOwned.add(kt)
                            stepOwned.add(vt)
                            feeds[PAST_K_NAMES[layer]] = kt
                            feeds[PAST_V_NAMES[layer]] = vt
                        }
                    }

                    currentResult = decoderSession.run(feeds)
                    val lb = (currentResult[0] as OnnxTensor).floatBuffer
                    val totalLogits = lb.remaining()
                    val vocabSize = totalLogits / width
                    val logits = logitsBuf?.takeIf { it.size == totalLogits }
                        ?: FloatArray(totalLogits).also { logitsBuf = it }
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
                    var identityParents = true
                    for (k in 0 until width) {
                        val p = topParents[k]
                        if (p != k) identityParents = false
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
                    } else if (identityParents) {
                        // Zero-copy fast path: beams stayed in-place, hand off native tensors directly.
                        prevZeroCopyResult?.close()
                        prevZeroCopyResult = currentResult
                        currentResult = null
                        pastK = null
                        pastV = null
                    } else {
                        val stepLen = pos + 1
                        val perBeamFloats = NUM_HEADS * stepLen * HEAD_DIM
                        val nextK = Array(NUM_LAYERS) { layer ->
                            val fb = (currentResult[1 + 2 * layer] as OnnxTensor).floatBuffer
                            val raw = FloatArray(fb.remaining()).also { fb.get(it) }
                            reorderCache(raw, topParents, width, perBeamFloats)
                        }
                        val nextV = Array(NUM_LAYERS) { layer ->
                            val fb = (currentResult[2 + 2 * layer] as OnnxTensor).floatBuffer
                            val raw = FloatArray(fb.remaining()).also { fb.get(it) }
                            reorderCache(raw, topParents, width, perBeamFloats)
                        }
                        prevZeroCopyResult?.close()
                        prevZeroCopyResult = null
                        pastK = nextK
                        pastV = nextV
                    }
                } finally {
                    currentResult?.let { runCatching { it.close() } }
                    for (t in stepOwned) runCatching { t.close() }
                }
                if (allDone) break
            }
        } finally {
            prevZeroCopyResult?.let { runCatching { it.close() } }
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
            val encBytes = manifest["encoder_bytes"]?.asLong
            val decAsset = manifest["decoder_asset"].asString
            val decHash = manifest["decoder_sha256"].asString
            val decBytes = manifest["decoder_bytes"]?.asLong

            val encMapped = OnnxAssetLoader.tryMapUncompressedAsset(context, encAsset, encBytes)
            val decMapped = OnnxAssetLoader.tryMapUncompressedAsset(context, decAsset, decBytes)
            val encPath = if (encMapped == null) OnnxAssetLoader.prepareAssetFile(context, encAsset, encHash, encBytes) else null
            val decPath = if (decMapped == null) OnnxAssetLoader.prepareAssetFile(context, decAsset, decHash, decBytes) else null
            val assetMs = SystemClock.elapsedRealtime() - startedAt

            val loadStart = SystemClock.elapsedRealtime()
            val env = OrtEnvironment.getEnvironment()
            val (encSession, decSession) = OrtSession.SessionOptions().use { opts ->
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                opts.setIntraOpNumThreads(threadCount)
                opts.setInterOpNumThreads(1)
                val enc = if (encMapped != null) env.createSession(encMapped, opts) else env.createSession(encPath!!, opts)
                val dec = try {
                    if (decMapped != null) env.createSession(decMapped, opts) else env.createSession(decPath!!, opts)
                } catch (error: Throwable) {
                    runCatching { enc.close() }
                    throw error
                }
                enc to dec
            }
            val loadMs = SystemClock.elapsedRealtime() - loadStart
            val loadMode = if (encMapped != null && decMapped != null) "mmap" else "staged_file"

            val suppressed = manifest.getAsJsonArray("suppressed_token_ids")
                .map { it.asInt }
                .toIntArray()
            val beamWidth = manifest["beam_width"]?.asInt ?: 2
            Log.i(
                PERF_TAG,
                "onnx_t5_init mode=$loadMode threads=$threadCount beam=$beamWidth asset_ms=$assetMs load_ms=$loadMs",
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
    }
}
