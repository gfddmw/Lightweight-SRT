package com.example.srt_app.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.gson.JsonParser
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.LongBuffer
import java.nio.channels.FileChannel
import java.security.MessageDigest
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max

/**
 * Pure-Kotlin deterministic sequence packing, token-level Levenshtein distance,
 * MAP N-best rescoring, and Minimum Bayes Risk (MBR) N-best decoding matching
 * Python `src/student_model/evaluation/neural_gloss_lm.py` bit-for-bit.
 */
internal object GlossLmMbrRescorer {
    const val DEFAULT_BOS_ID = 2005
    const val DEFAULT_EOS_ID = 2006
    const val DEFAULT_PAD_ID = 0
    const val DEFAULT_MAX_LEN = 128
    const val DEFAULT_TOTAL_VOCAB = 2007

    internal class PackedLmBatch(
        val inputIds: LongArray,
        val targetIds: LongArray,
        val lengths: IntArray,
        val batchSize: Int,
        val seqLen: Int,
    )

    fun packBatchInputs(
        sequences: List<List<Int>>,
        bosId: Int = DEFAULT_BOS_ID,
        eosId: Int = DEFAULT_EOS_ID,
        padId: Int = DEFAULT_PAD_ID,
        maxLen: Int = DEFAULT_MAX_LEN,
    ): PackedLmBatch {
        require(maxLen >= 1) { "maxLen must be at least 1" }
        if (sequences.isEmpty()) {
            return PackedLmBatch(LongArray(0), LongArray(0), IntArray(0), 0, 0)
        }
        var maxBody = 0
        for (seq in sequences) {
            if (seq.size > maxBody) maxBody = seq.size
        }
        val seqLen = minOf(maxBody + 1, maxLen)
        val batchSize = sequences.size
        val inputIds = LongArray(batchSize * seqLen) { padId.toLong() }
        val targetIds = LongArray(batchSize * seqLen) { padId.toLong() }
        val lengths = IntArray(batchSize)

        for (i in 0 until batchSize) {
            val seq = sequences[i]
            val clippedLen = minOf(seq.size, seqLen - 1)
            val rowOffset = i * seqLen
            inputIds[rowOffset] = bosId.toLong()
            for (j in 0 until clippedLen) {
                val tok = seq[j].toLong()
                inputIds[rowOffset + j + 1] = tok
                targetIds[rowOffset + j] = tok
            }
            targetIds[rowOffset + clippedLen] = eosId.toLong()
            lengths[i] = clippedLen + 1
        }
        return PackedLmBatch(
            inputIds = inputIds,
            targetIds = targetIds,
            lengths = lengths,
            batchSize = batchSize,
            seqLen = seqLen,
        )
    }

    fun sumSequenceLogProbs(
        logProbs: FloatArray,
        vocabSizeWithSentinels: Int,
        packed: PackedLmBatch,
    ): DoubleArray {
        if (packed.batchSize == 0) return DoubleArray(0)
        val expected = packed.batchSize * packed.seqLen * vocabSizeWithSentinels
        require(logProbs.size == expected) {
            "Expected $expected LM logProbs, got ${logProbs.size}"
        }
        val scores = DoubleArray(packed.batchSize)
        for (i in 0 until packed.batchSize) {
            var total = 0.0
            val lLen = packed.lengths[i]
            val rowBase = i * packed.seqLen
            for (j in 0 until lLen) {
                val posIdx = rowBase + j
                val tgtId = packed.targetIds[posIdx].toInt()
                total += logProbs[posIdx * vocabSizeWithSentinels + tgtId].toDouble()
            }
            scores[i] = total
        }
        return scores
    }

    fun levenshteinDistance(seqA: List<Int>, seqB: List<Int>): Int {
        var a = seqA
        var b = seqB
        var la = a.size
        var lb = b.size
        if (la == 0) return lb
        if (lb == 0) return la
        if (la < lb) {
            a = seqB
            b = seqA
            la = a.size
            lb = b.size
        }
        var prev = IntArray(lb + 1) { it }
        var curr = IntArray(lb + 1)
        for (i in 1..la) {
            val ai = a[i - 1]
            curr[0] = i
            for (j in 1..lb) {
                val cost = if (ai == b[j - 1]) 0 else 1
                val del = prev[j] + 1
                val ins = curr[j - 1] + 1
                val sub = prev[j - 1] + cost
                curr[j] = minOf(del, ins, sub)
            }
            val tmp = prev
            prev = curr
            curr = tmp
        }
        return prev[lb]
    }

    fun precomputeNbestEditDistances(alternatives: List<CtcDecodeAlternative>): Array<IntArray> {
        val n = alternatives.size
        val mat = Array(n) { IntArray(n) }
        for (i in 0 until n) {
            val si = alternatives[i].tokenIds
            for (j in i + 1 until n) {
                val d = levenshteinDistance(si, alternatives[j].tokenIds)
                mat[i][j] = d
                mat[j][i] = d
            }
        }
        return mat
    }

    fun rescoreNbestMap(
        alternatives: List<CtcDecodeAlternative>,
        lmScores: DoubleArray,
        lmWeight: Double = 0.15,
        wordBonus: Double = 0.0,
    ): List<Int> {
        require(alternatives.size == lmScores.size) {
            "alternatives (${alternatives.size}) and lmScores (${lmScores.size}) length mismatch"
        }
        if (alternatives.isEmpty()) return emptyList()
        var bestIdx = 0
        var bestScore = Double.NEGATIVE_INFINITY
        for (idx in alternatives.indices) {
            val cand = alternatives[idx]
            val total = cand.logScore + lmWeight * lmScores[idx] + wordBonus * cand.tokenIds.size
            if (total > bestScore) {
                bestScore = total
                bestIdx = idx
            }
        }
        return alternatives[bestIdx].tokenIds
    }

    fun rescoreNbestMbr(
        alternatives: List<CtcDecodeAlternative>,
        lmScores: DoubleArray,
        editDistMatrix: Array<IntArray>? = null,
        lmWeight: Double = 0.15,
        wordBonus: Double = 0.0,
        posteriorScale: Double = 1.0,
    ): List<Int> {
        val n = alternatives.size
        require(n == lmScores.size) {
            "alternatives ($n) and lmScores (${lmScores.size}) length mismatch"
        }
        if (n == 0) return emptyList()
        if (n == 1 || posteriorScale <= 0.0) {
            return rescoreNbestMap(
                alternatives = alternatives,
                lmScores = lmScores,
                lmWeight = lmWeight,
                wordBonus = wordBonus,
            )
        }

        val scores = DoubleArray(n) { idx ->
            val cand = alternatives[idx]
            cand.logScore + lmWeight * lmScores[idx] + wordBonus * cand.tokenIds.size
        }
        val scaled = DoubleArray(n) { idx -> posteriorScale * scores[idx] }
        var maxS = Double.NEGATIVE_INFINITY
        for (s in scaled) {
            if (s > maxS) maxS = s
        }
        val exps = DoubleArray(n)
        var z = 0.0
        for (idx in 0 until n) {
            val e = exp(max(scaled[idx] - maxS, -700.0))
            exps[idx] = e
            z += e
        }
        val probs = DoubleArray(n) { idx -> exps[idx] / z }
        val dist = editDistMatrix ?: precomputeNbestEditDistances(alternatives)

        var bestIdx = 0
        var bestRisk = Double.POSITIVE_INFINITY
        for (i in 0 until n) {
            val row = dist[i]
            var risk = 0.0
            for (j in 0 until n) {
                risk += probs[j] * row[j]
            }
            if (risk < bestRisk - 1e-12 || (abs(risk - bestRisk) <= 1e-12 && scores[i] > scores[bestIdx])) {
                bestRisk = risk
                bestIdx = i
            }
        }
        return alternatives[bestIdx].tokenIds
    }

    fun rescoreDecodeResult(
        decodeResult: CtcDecodeResult,
        lmScores: DoubleArray,
        lmWeight: Double = 0.15,
        wordBonus: Double = 0.0,
        posteriorScale: Double = 0.5,
    ): CtcDecodeResult {
        val alternatives = decodeResult.alternatives
        if (alternatives.isEmpty()) return decodeResult
        val winnerTokens = rescoreNbestMbr(
            alternatives = alternatives,
            lmScores = lmScores,
            lmWeight = lmWeight,
            wordBonus = wordBonus,
            posteriorScale = posteriorScale,
        )
        return decodeResult.copy(tokenIds = winnerTokens)
    }
}

/**
 * ONNX Runtime Mobile backend for compact Causal Transformer `NeuralGlossLM` (`gloss_lm_fp16.onnx`).
 *
 * Uses zero-copy mmap from uncompressed APK assets when available and falls back to verified staging.
 */
internal class OnnxNeuralGlossLmBackend(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    val executionProvider: String,
    val assetName: String,
    val bosId: Int = GlossLmMbrRescorer.DEFAULT_BOS_ID,
    val eosId: Int = GlossLmMbrRescorer.DEFAULT_EOS_ID,
    val padId: Int = GlossLmMbrRescorer.DEFAULT_PAD_ID,
    val maxLen: Int = GlossLmMbrRescorer.DEFAULT_MAX_LEN,
    val totalVocab: Int = GlossLmMbrRescorer.DEFAULT_TOTAL_VOCAB,
) : AutoCloseable {

    fun scoreSequences(sequences: List<List<Int>>): DoubleArray {
        if (sequences.isEmpty()) return DoubleArray(0)
        val packed = GlossLmMbrRescorer.packBatchInputs(
            sequences = sequences,
            bosId = bosId,
            eosId = eosId,
            padId = padId,
            maxLen = maxLen,
        )
        val shape = longArrayOf(packed.batchSize.toLong(), packed.seqLen.toLong())
        OnnxTensor.createTensor(env, LongBuffer.wrap(packed.inputIds), shape).use { inputTensor ->
            session.run(mapOf(INPUT_NAME to inputTensor)).use { result ->
                val outTensor = result[0] as OnnxTensor
                val outShape = outTensor.info.shape
                require(
                    outShape.size == 3 &&
                        outShape[0] == packed.batchSize.toLong() &&
                        outShape[1] == packed.seqLen.toLong() &&
                        outShape[2] == totalVocab.toLong()
                ) {
                    "Unexpected ONNX Gloss LM log_probs shape: ${outShape.contentToString()}"
                }
                val fb = outTensor.floatBuffer
                val logProbs = FloatArray(fb.remaining())
                fb.get(logProbs)
                return GlossLmMbrRescorer.sumSequenceLogProbs(logProbs, totalVocab, packed)
            }
        }
    }

    fun rescore(
        decodeResult: CtcDecodeResult,
        config: GlossLmMbrConfig = CSL_DAILY_GLOSS_LM_MBR_CONFIG,
    ): CtcDecodeResult = rescore(
        decodeResult = decodeResult,
        lmWeight = config.lmWeight,
        wordBonus = config.wordBonus,
        posteriorScale = config.posteriorScale,
    )

    fun rescore(
        decodeResult: CtcDecodeResult,
        lmWeight: Double = 0.15,
        wordBonus: Double = 0.0,
        posteriorScale: Double = 0.5,
    ): CtcDecodeResult {
        val alternatives = decodeResult.alternatives
        if (alternatives.size <= 1) return decodeResult
        val lmScores = scoreSequences(alternatives.map { it.tokenIds })
        return GlossLmMbrRescorer.rescoreDecodeResult(
            decodeResult = decodeResult,
            lmScores = lmScores,
            lmWeight = lmWeight,
            wordBonus = wordBonus,
            posteriorScale = posteriorScale,
        )
    }

    override fun close() {
        runCatching { session.close() }
            .onFailure { Log.e(TAG, "Unable to close ONNX Gloss LM session", it) }
    }

    companion object {
        private const val TAG = "OnnxNeuralGlossLm"
        private const val PERF_TAG = "SRTPerf"
        private const val INPUT_NAME = "input_ids"
        const val ONNX_GLOSS_LM_ASSET = "gloss_lm_int8.onnx"
        const val ONNX_GLOSS_LM_MANIFEST_ASSET = "gloss_lm_onnx_manifest.json"

        fun isAvailable(context: Context): Boolean = runCatching {
            context.assets.list("")?.contains(ONNX_GLOSS_LM_ASSET) == true
        }.getOrDefault(false)

        fun load(
            context: Context,
            threadCount: Int = 2,
            assetName: String = ONNX_GLOSS_LM_ASSET,
        ): OnnxNeuralGlossLmBackend {
            val startedAt = SystemClock.elapsedRealtime()
            val manifestObj = runCatching {
                context.assets.open(ONNX_GLOSS_LM_MANIFEST_ASSET).bufferedReader(Charsets.UTF_8).use {
                    JsonParser.parseReader(it).asJsonObject
                }
            }.getOrNull()

            val expectedSha = if (assetName.endsWith("int8.onnx")) {
                manifestObj?.get("int8_sha256")?.asString
            } else {
                manifestObj?.get("fp16_sha256")?.asString
            }
            val expectedBytes = if (assetName.endsWith("int8.onnx")) {
                manifestObj?.get("int8_bytes")?.asLong
            } else {
                manifestObj?.get("fp16_bytes")?.asLong
            }
            val bosId = manifestObj?.get("bos_id")?.asInt ?: GlossLmMbrRescorer.DEFAULT_BOS_ID
            val eosId = manifestObj?.get("eos_id")?.asInt ?: GlossLmMbrRescorer.DEFAULT_EOS_ID
            val padId = manifestObj?.get("pad_id")?.asInt ?: GlossLmMbrRescorer.DEFAULT_PAD_ID
            val maxLen = manifestObj?.get("max_len")?.asInt ?: GlossLmMbrRescorer.DEFAULT_MAX_LEN
            val totalVocab = manifestObj?.get("total_vocab")?.asInt ?: GlossLmMbrRescorer.DEFAULT_TOTAL_VOCAB

            val env = OrtEnvironment.getEnvironment()
            var loadMode = "mmap"
            val mappedBuffer: ByteBuffer? = tryMapUncompressedAsset(context, assetName)
            val assetMs = SystemClock.elapsedRealtime() - startedAt

            val loadStart = SystemClock.elapsedRealtime()
            val session = OrtSession.SessionOptions().use { opts ->
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                opts.setIntraOpNumThreads(threadCount.coerceAtLeast(1))
                opts.setInterOpNumThreads(1)
                if (mappedBuffer != null) {
                    env.createSession(mappedBuffer, opts)
                } else {
                    loadMode = "staged_file"
                    val modelPath = prepareAssetFile(
                        context = context,
                        assetName = assetName,
                        expectedHash = expectedSha,
                        expectedBytes = expectedBytes,
                    )
                    env.createSession(modelPath, opts)
                }
            }
            val loadMs = SystemClock.elapsedRealtime() - loadStart
            Log.i(
                PERF_TAG,
                "onnx_gloss_lm_init asset=$assetName ep=cpu mode=$loadMode threads=$threadCount " +
                    "asset_ms=$assetMs load_ms=$loadMs",
            )
            return OnnxNeuralGlossLmBackend(
                env = env,
                session = session,
                executionProvider = "cpu",
                assetName = assetName,
                bosId = bosId,
                eosId = eosId,
                padId = padId,
                maxLen = maxLen,
                totalVocab = totalVocab,
            )
        }

        private fun tryMapUncompressedAsset(context: Context, assetName: String): ByteBuffer? = runCatching {
            context.assets.openFd(assetName).use { afd ->
                FileInputStream(afd.fileDescriptor).use { fis ->
                    fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                }
            }
        }.getOrNull()

        private fun prepareAssetFile(
            context: Context,
            assetName: String,
            expectedHash: String?,
            expectedBytes: Long? = null,
        ): String {
            val file = File(context.filesDir, assetName)
            val versionFile = File(context.filesDir, "$assetName.sha256")
            val cachedHash = runCatching {
                if (versionFile.isFile) versionFile.readText(Charsets.UTF_8).trim() else null
            }.getOrNull()
            val sizeValid = file.isFile && file.length() > 0L && (expectedBytes == null || file.length() == expectedBytes)
            if (sizeValid && expectedHash != null && cachedHash == expectedHash) {
                return file.absolutePath
            }
            val tmp = File(context.filesDir, "$assetName.tmp")
            val digest = MessageDigest.getInstance("SHA-256")
            var writtenBytes = 0L
            context.assets.open(assetName).use { input ->
                FileOutputStream(tmp, false).use { output ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val read = input.read(buf)
                        if (read < 0) break
                        if (read > 0) {
                            digest.update(buf, 0, read)
                            output.write(buf, 0, read)
                            writtenBytes += read
                        }
                    }
                }
            }
            if (expectedBytes != null && writtenBytes != expectedBytes) {
                tmp.delete()
                error("ONNX asset $assetName size mismatch: expected=$expectedBytes actual=$writtenBytes")
            }
            val actualHash = digest.digest().joinToString("") { "%02x".format(it) }
            if (expectedHash != null && actualHash != expectedHash) {
                tmp.delete()
                error("ONNX asset $assetName SHA-256 mismatch")
            }
            if (file.exists() && !file.delete()) {
                tmp.delete()
                error("Unable to replace staged ONNX asset $assetName")
            }
            check(tmp.renameTo(file)) { "Unable to stage ONNX asset $assetName" }
            if (expectedHash != null) versionFile.writeText(expectedHash, Charsets.UTF_8)
            return file.absolutePath
        }
    }
}
