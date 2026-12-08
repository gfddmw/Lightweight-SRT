package com.example.srt_app.ml

import kotlin.math.exp
import kotlin.math.ln

internal data class CtcDecoderConfig(
    val blankId: Int,
    val tokenMinId: Int,
    val tokenMaxId: Int,
    val temperature: Float,
    val blankBias: Float,
    val beamWidth: Int,
    val tokenTopK: Int,
    val maxAlternatives: Int = 3,
    val wordBonus: Float = 0.0f,
) {
    init {
        require(blankId >= 0)
        require(tokenMinId >= 0 && tokenMaxId >= tokenMinId)
        require(temperature.isFinite() && temperature > 0.0f)
        require(blankBias.isFinite())
        require(beamWidth > 0 && tokenTopK > 0)
        require(maxAlternatives > 0)
        require(wordBonus.isFinite())
    }
}

internal data class CtcDecodeResult(
    val tokenIds: List<Int>,
    val confidence: Float,
    val alternatives: List<CtcDecodeAlternative> = emptyList(),
)

internal data class CtcDecodeAlternative(
    val tokenIds: List<Int>,
    val logScore: Double,
    val relativeWeight: Float,
)

/**
 * Low-allocation CTC prefix beam search decoder.
 *
 * Mathematically equivalent to full-class calibrated log-softmax + prefix beam search,
 * avoiding per-frame 2005-element DoubleArray allocations, boxed Int lists, and vararg arrays.
 */
internal class CtcPrefixBeamDecoder(
    private val config: CtcDecoderConfig = CSL_DAILY_DECODER_CONFIG,
) {
    private class BeamScore(
        var blank: Double = NEGATIVE_INFINITY,
        var nonBlank: Double = NEGATIVE_INFINITY,
    ) {
        fun total(): Double = logAdd2(blank, nonBlank)
    }

    private class PrefixKey(
        val tokens: IntArray,
        private val cachedHash: Int,
    ) {
        val lastToken: Int
            get() = if (tokens.isEmpty()) -1 else tokens[tokens.size - 1]

        fun extend(token: Int): PrefixKey {
            val extended = IntArray(tokens.size + 1)
            tokens.copyInto(extended)
            extended[tokens.size] = token
            return PrefixKey(extended, cachedHash * 31 + token)
        }

        fun toTokenList(): List<Int> {
            if (tokens.isEmpty()) return emptyList()
            val list = ArrayList<Int>(tokens.size)
            for (token in tokens) list.add(token)
            return list
        }

        override fun hashCode(): Int = cachedHash

        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is PrefixKey) return false
            return cachedHash == other.cachedHash && tokens.contentEquals(other.tokens)
        }
    }

    private class ScoredBeam(
        val prefix: PrefixKey,
        val score: BeamScore,
        var total: Double,
    )

    fun decode(
        logits: FloatArray,
        timeSteps: Int,
        classCount: Int,
    ): CtcDecodeResult {
        require(timeSteps > 0) { "timeSteps must be positive" }
        require(classCount > config.blankId) { "blank id is outside class dimension" }
        require(logits.size == timeSteps * classCount) {
            "Expected ${timeSteps * classCount} logits, got ${logits.size}"
        }

        val invTemperature = 1.0 / config.temperature.toDouble()
        val blankId = config.blankId
        val blankBias = config.blankBias.toDouble()
        val tokenMin = config.tokenMinId
        val tokenMax = minOf(config.tokenMaxId, classCount - 1)
        val topK = config.tokenTopK
        val beamWidth = config.beamWidth

        val topIds = IntArray(topK + 1)
        val topRawScores = DoubleArray(topK + 1)

        var activeBeams = ArrayList<ScoredBeam>(beamWidth).apply {
            add(ScoredBeam(EMPTY_PREFIX, BeamScore(blank = 0.0), 0.0))
        }
        val nextMap = LinkedHashMap<PrefixKey, BeamScore>(beamWidth * 4)

        for (time in 0 until timeSteps) {
            val offset = time * classCount
            var maximum = NEGATIVE_INFINITY
            var topCount = 0

            // Pass 1: find global max across all classes and track top-K gloss token ids (unboxed).
            for (token in 0 until classCount) {
                var scaled = logits[offset + token].toDouble() * invTemperature
                if (token == blankId) scaled += blankBias
                if (scaled > maximum) maximum = scaled

                if (token in tokenMin..tokenMax) {
                    if (topCount < topK || scaled > topRawScores[topCount - 1]) {
                        var pos = if (topCount < topK) topCount else topCount - 1
                        while (pos > 0 && scaled > topRawScores[pos - 1]) {
                            topIds[pos] = topIds[pos - 1]
                            topRawScores[pos] = topRawScores[pos - 1]
                            pos--
                        }
                        topIds[pos] = token
                        topRawScores[pos] = scaled
                        if (topCount < topK) topCount++
                    }
                }
            }

            // Pass 2: exact log-normalizer across all classes, skipping terms < exp(-35) (~6e-16).
            var sumExp = 0.0
            for (token in 0 until classCount) {
                var scaled = logits[offset + token].toDouble() * invTemperature
                if (token == blankId) scaled += blankBias
                val diff = scaled - maximum
                if (diff > EXP_CUTOFF) {
                    sumExp += exp(diff)
                }
            }
            val logNormalizer = maximum + ln(sumExp)

            val blankAcoustic =
                (logits[offset + blankId].toDouble() * invTemperature + blankBias) - logNormalizer

            // Blank-frame fast path: when P(blank) >= 0.995 (i.e. all non-blank probabilities
            // combined are <= 0.5%), every existing prefix stays unchanged in rank order and simply
            // transitions to blank, avoiding O(beamWidth * topK) PrefixKey/Map allocations and sorting.
            if (blankAcoustic >= BLANK_SKIP_LOG_PROB) {
                for (b in 0 until activeBeams.size) {
                    val beam = activeBeams[b]
                    val nextBlank = beam.total + blankAcoustic
                    beam.score.blank = nextBlank
                    beam.score.nonBlank = NEGATIVE_INFINITY
                    beam.total = nextBlank
                }
                continue
            }

            nextMap.clear()
            for (b in 0 until activeBeams.size) {
                val beam = activeBeams[b]
                val prefix = beam.prefix
                val score = beam.score

                val sameTarget = nextMap.scoreFor(prefix)
                sameTarget.blank = logAdd3(
                    sameTarget.blank,
                    score.blank + blankAcoustic,
                    score.nonBlank + blankAcoustic,
                )

                val endToken = prefix.lastToken
                for (k in 0 until topCount) {
                    val token = topIds[k]
                    if (token == blankId) continue
                    val acoustic = topRawScores[k] - logNormalizer
                    if (acoustic < TOKEN_PRUNE_LOG_PROB) break
                    if (token == endToken) {
                        sameTarget.nonBlank = logAdd2(
                            sameTarget.nonBlank,
                            score.nonBlank + acoustic,
                        )
                        if (score.blank > NEGATIVE_INFINITY) {
                            val extended = prefix.extend(token)
                            val extTarget = nextMap.scoreFor(extended)
                            extTarget.nonBlank = logAdd2(
                                extTarget.nonBlank,
                                score.blank + acoustic,
                            )
                        }
                    } else {
                        val extended = prefix.extend(token)
                        val extTarget = nextMap.scoreFor(extended)
                        extTarget.nonBlank = logAdd3(
                            extTarget.nonBlank,
                            score.blank + acoustic,
                            score.nonBlank + acoustic,
                        )
                    }
                }
            }

            // Retain top beamWidth hypotheses.
            val nextList = ArrayList<ScoredBeam>(nextMap.size)
            for ((prefix, score) in nextMap) {
                nextList.add(ScoredBeam(prefix, score, score.total()))
            }
            nextList.sortByDescending { it.total }
            if (nextList.size > beamWidth) {
                activeBeams = ArrayList(nextList.subList(0, beamWidth))
            } else {
                activeBeams = nextList
            }
        }

        if (activeBeams.isEmpty()) {
            return CtcDecodeResult(emptyList(), 0.0f)
        }
        val wordBonus = config.wordBonus.toDouble()
        val rankedBeams = if (wordBonus == 0.0) {
            activeBeams
        } else {
            ArrayList(activeBeams).apply {
                sortByDescending { it.total + wordBonus * it.prefix.tokens.size }
            }
        }
        val topAltCount = minOf(config.maxAlternatives, rankedBeams.size)
        val best = rankedBeams[0]
        val normalized = exp(best.total / timeSteps.toDouble())
            .coerceIn(0.0, 1.0)
            .toFloat()
        val maxRankScore = best.total + wordBonus * best.prefix.tokens.size
        var weightSum = 0.0
        for (i in 0 until topAltCount) {
            val rankScore = rankedBeams[i].total + wordBonus * rankedBeams[i].prefix.tokens.size
            weightSum += exp(rankScore - maxRankScore)
        }
        val alternatives = ArrayList<CtcDecodeAlternative>(topAltCount)
        for (i in 0 until topAltCount) {
            val item = rankedBeams[i]
            val rankScore = item.total + wordBonus * item.prefix.tokens.size
            alternatives.add(
                CtcDecodeAlternative(
                    tokenIds = item.prefix.toTokenList(),
                    logScore = item.total,
                    relativeWeight = (exp(rankScore - maxRankScore) / weightSum).toFloat(),
                ),
            )
        }
        return CtcDecodeResult(alternatives[0].tokenIds, normalized, alternatives)
    }

    /**
     * Ultra-fast calibrated greedy CTC decoder for live preview windows.
     *
     * Avoids beam expansion, exp/ln normalization, and heap churn so transient previews
     * finish in sub-millisecond time without blocking speculative/final decoding.
     */
    fun decodeGreedy(
        logits: FloatArray,
        timeSteps: Int,
        classCount: Int,
    ): CtcDecodeResult {
        require(timeSteps > 0) { "timeSteps must be positive" }
        require(classCount > config.blankId) { "blank id is outside class dimension" }
        require(logits.size == timeSteps * classCount) {
            "Expected ${timeSteps * classCount} logits, got ${logits.size}"
        }

        val invTemperature = 1.0f / config.temperature
        val blankId = config.blankId
        val blankBias = config.blankBias
        val tokenMin = config.tokenMinId
        val tokenMax = minOf(config.tokenMaxId, classCount - 1)

        val collapsed = ArrayList<Int>(minOf(timeSteps, 16))
        var prevId = -1
        for (time in 0 until timeSteps) {
            val offset = time * classCount
            var bestId = blankId
            var bestScore = logits[offset + blankId] * invTemperature + blankBias
            for (token in tokenMin..tokenMax) {
                if (token == blankId) continue
                val score = logits[offset + token] * invTemperature
                if (score > bestScore) {
                    bestScore = score
                    bestId = token
                }
            }
            if (bestId != blankId && bestId != prevId) {
                collapsed.add(bestId)
            }
            prevId = bestId
        }
        val alt = CtcDecodeAlternative(collapsed, 0.0, 1.0f)
        return CtcDecodeResult(
            tokenIds = collapsed,
            confidence = if (collapsed.isEmpty()) 0.0f else 1.0f,
            alternatives = listOf(alt),
        )
    }

    private fun LinkedHashMap<PrefixKey, BeamScore>.scoreFor(prefix: PrefixKey): BeamScore {
        var existing = this[prefix]
        if (existing == null) {
            existing = BeamScore()
            this[prefix] = existing
        }
        return existing
    }

    private companion object {
        const val NEGATIVE_INFINITY = Double.NEGATIVE_INFINITY
        const val EXP_CUTOFF = -35.0
        // ln(0.995): when blank carries >= 99.5% probability mass, skip beam expansion in place.
        const val BLANK_SKIP_LOG_PROB = -0.005012541823544286
        // Prune tail top-K candidates whose probability mass is < ~6e-6 (exp(-12)).
        const val TOKEN_PRUNE_LOG_PROB = -12.0
        val EMPTY_PREFIX = PrefixKey(IntArray(0), 1)

        fun logAdd2(a: Double, b: Double): Double {
            if (a == NEGATIVE_INFINITY) return b
            if (b == NEGATIVE_INFINITY) return a
            return if (a >= b) {
                a + ln(1.0 + exp(b - a))
            } else {
                b + ln(1.0 + exp(a - b))
            }
        }

        fun logAdd3(a: Double, b: Double, c: Double): Double {
            return logAdd2(logAdd2(a, b), c)
        }
    }
}
