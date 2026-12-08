package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.random.Random

class CtcPrefixBeamDecoderTest {
    private val decoder = CtcPrefixBeamDecoder(
        CtcDecoderConfig(
            blankId = 5,
            tokenMinId = 1,
            tokenMaxId = 4,
            temperature = 1.0f,
            blankBias = 0.0f,
            beamWidth = 4,
            tokenTopK = 4,
        )
    )

    @Test
    fun `repeated tokens separated by blank decode twice`() {
        val result = decoder.decode(dominantLogits(6, 2, 5, 2), timeSteps = 3, classCount = 6)

        assertEquals(listOf(2, 2), result.tokenIds)
        assertTrue(result.confidence in 0.0f..1.0f)
    }

    @Test
    fun `repeated tokens without blank collapse once`() {
        val result = decoder.decode(dominantLogits(6, 3, 3, 3), timeSteps = 3, classCount = 6)

        assertEquals(listOf(3), result.tokenIds)
    }

    @Test
    fun `ids outside the configured gloss range are ignored`() {
        val result = decoder.decode(dominantLogits(6, 0, 4, 5), timeSteps = 3, classCount = 6)

        assertEquals(listOf(4), result.tokenIds)
    }

    @Test
    fun `runner up prefixes retain ordered scores with weights normalized over returned three`() {
        val result = decoder.decode(floatArrayOf(-9f, 3f, 2f, 1f, 0f, -2f), 1, 6)

        assertEquals(listOf(listOf(1), listOf(2), listOf(3)), result.alternatives.map { it.tokenIds })
        assertEquals(result.tokenIds, result.alternatives.first().tokenIds)
        assertEquals(1f, result.alternatives.sumOf { it.relativeWeight.toDouble() }.toFloat(), 0.000001f)
        assertTrue(result.alternatives.zipWithNext().all { (a, b) ->
            a.logScore > b.logScore && a.relativeWeight > b.relativeWeight
        })
        val expectedWeight = (1.0 / (1.0 + exp(-1.0) + exp(-2.0))).toFloat()
        assertEquals(expectedWeight, result.alternatives.first().relativeWeight, 0.000001f)
        val normalizer = ln(listOf(-9.0, 3.0, 2.0, 1.0, 0.0, -2.0).sumOf { exp(it) })
        assertEquals(3.0 - normalizer, result.alternatives.first().logScore, 0.000001)
        // Preserve the original geometric confidence rather than substituting top-three weight.
        assertEquals(exp(3.0 - normalizer).toFloat(), result.confidence, 0.000001f)
    }

    @Test
    fun `optimized full-vocabulary decoder matches exact full-softmax reference`() {
        val cslDecoder = CtcPrefixBeamDecoder(CSL_DAILY_DECODER_CONFIG)
        val rng = Random(42)
        val steps = 24
        val classes = CSL_DAILY_CLASS_COUNT
        val logits = FloatArray(steps * classes) { (rng.nextFloat() - 0.5f) * 6.0f }
        // Inject realistic gloss peaks and blanks
        val peaks = intArrayOf(2004, 12, 12, 2004, 48, 2004, 48, 2004, 305, 305, 2004, 99)
        for (t in 0 until steps) {
            val id = peaks[t % peaks.size]
            logits[t * classes + id] = 9.5f
            if (t % 3 == 0) logits[t * classes + 77] = 7.2f + 0.01f * (t / 3)
        }

        val fast = cslDecoder.decode(logits, steps, classes)
        val ref = referenceDecode(logits, steps, classes, CSL_DAILY_DECODER_CONFIG)

        assertEquals(ref.tokenIds, fast.tokenIds)
        assertEquals(ref.confidence, fast.confidence, 1e-5f)
        assertEquals(ref.alternatives.map { it.tokenIds }, fast.alternatives.map { it.tokenIds })
        for (i in ref.alternatives.indices) {
            assertEquals(ref.alternatives[i].logScore, fast.alternatives[i].logScore, 1e-6)
            assertEquals(ref.alternatives[i].relativeWeight, fast.alternatives[i].relativeWeight, 1e-5f)
        }
    }

    @Test
    fun `greedy preview decoder collapses duplicates respects blank bias and ignores out of range ids`() {
        val result = decoder.decodeGreedy(dominantLogits(6, 0, 2, 2, 5, 2, 3, 5), timeSteps = 7, classCount = 6)
        assertEquals(listOf(2, 2, 3), result.tokenIds)
        assertEquals(1, result.alternatives.size)
        assertEquals(listOf(2, 2, 3), result.alternatives.first().tokenIds)
    }

    @Test
    fun `high-confidence blank-frame fast path preserves repeated tokens and matches reference`() {
        val cslDecoder = CtcPrefixBeamDecoder(CSL_DAILY_DECODER_CONFIG)
        val steps = 30
        val classes = CSL_DAILY_CLASS_COUNT
        // Background logits strongly suppressed so blank frames exceed P(blank) >= 0.995.
        val logits = FloatArray(steps * classes) { -12.0f }
        for (t in 0 until steps) {
            logits[t * classes + CSL_DAILY_BLANK_ID] = 10.0f
        }
        // Inject two identical tokens (42) separated by high-confidence blank frames, plus a competing peak (99).
        val activeSteps = mapOf(
            4 to (42 to 12.0f),
            5 to (42 to 11.5f),
            15 to (42 to 12.5f),
            22 to (99 to 12.0f),
        )
        for ((t, pair) in activeSteps) {
            logits[t * classes + CSL_DAILY_BLANK_ID] = 1.0f
            logits[t * classes + pair.first] = pair.second
            logits[t * classes + 77] = pair.second - 2.0f
        }

        val fast = cslDecoder.decode(logits, steps, classes)
        val ref = referenceDecode(logits, steps, classes, CSL_DAILY_DECODER_CONFIG)

        assertEquals(listOf(42, 42, 99), fast.tokenIds)
        assertEquals(ref.tokenIds, fast.tokenIds)
        assertEquals(ref.confidence, fast.confidence, 1e-3f)
        assertEquals(ref.alternatives.map { it.tokenIds }, fast.alternatives.map { it.tokenIds })
        for (i in ref.alternatives.indices) {
            assertEquals(ref.alternatives[i].logScore, fast.alternatives[i].logScore, 1e-2)
            assertEquals(ref.alternatives[i].relativeWeight, fast.alternatives[i].relativeWeight, 1e-2f)
        }
    }

    private fun referenceDecode(
        logits: FloatArray,
        timeSteps: Int,
        classCount: Int,
        cfg: CtcDecoderConfig,
    ): CtcDecodeResult {
        data class S(var blank: Double = Double.NEGATIVE_INFINITY, var nonBlank: Double = Double.NEGATIVE_INFINITY) {
            fun total(): Double = logAdd(blank, nonBlank)
        }
        var beams = mapOf(emptyList<Int>() to S(blank = 0.0))
        for (t in 0 until timeSteps) {
            val off = t * classCount
            val scores = DoubleArray(classCount) { c ->
                logits[off + c].toDouble() / cfg.temperature + if (c == cfg.blankId) cfg.blankBias.toDouble() else 0.0
            }
            var m = Double.NEGATIVE_INFINITY
            for (v in scores) m = max(m, v)
            var sum = 0.0
            for (v in scores) sum += exp(v - m)
            val norm = m + ln(sum)
            for (c in scores.indices) scores[c] -= norm
            val cands = (cfg.tokenMinId..minOf(cfg.tokenMaxId, classCount - 1))
                .sortedByDescending { scores[it] }
                .take(cfg.tokenTopK)
            val next = mutableMapOf<List<Int>, S>()
            for ((p, s) in beams) {
                val b = scores[cfg.blankId]
                val cur = next.getOrPut(p) { S() }
                cur.blank = logAdd(cur.blank, s.blank + b, s.nonBlank + b)
                for (tok in cands) {
                    if (tok == cfg.blankId) continue
                    val a = scores[tok]
                    val ext = p + tok
                    if (tok == p.lastOrNull()) {
                        cur.nonBlank = logAdd(cur.nonBlank, s.nonBlank + a)
                        val e = next.getOrPut(ext) { S() }
                        e.nonBlank = logAdd(e.nonBlank, s.blank + a)
                    } else {
                        val e = next.getOrPut(ext) { S() }
                        e.nonBlank = logAdd(e.nonBlank, s.blank + a, s.nonBlank + a)
                    }
                }
            }
            beams = next.entries.sortedByDescending { it.value.total() }.take(cfg.beamWidth).associate { it.key to it.value }
        }
        val ranked = beams.entries.sortedByDescending { it.value.total() }.take(3)
        val best = ranked.first()
        val conf = exp(best.value.total() / timeSteps.toDouble()).coerceIn(0.0, 1.0).toFloat()
        val m = best.value.total()
        val wSum = ranked.sumOf { exp(it.value.total() - m) }
        val alts = ranked.map { CtcDecodeAlternative(it.key, it.value.total(), (exp(it.value.total() - m) / wSum).toFloat()) }
        return CtcDecodeResult(best.key, conf, alts)
    }

    private fun logAdd(vararg vals: Double): Double {
        val m = vals.maxOrNull() ?: Double.NEGATIVE_INFINITY
        if (m == Double.NEGATIVE_INFINITY) return m
        var s = 0.0
        for (v in vals) s += exp(v - m)
        return m + ln(s)
    }

    private fun dominantLogits(classCount: Int, vararg ids: Int): FloatArray {
        return FloatArray(ids.size * classCount) { index ->
            val time = index / classCount
            val token = index % classCount
            if (token == ids[time]) 8.0f else -8.0f
        }
    }
}
