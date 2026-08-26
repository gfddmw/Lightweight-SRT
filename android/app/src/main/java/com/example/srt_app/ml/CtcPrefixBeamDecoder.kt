package com.example.srt_app.ml

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max

internal data class CtcDecoderConfig(
    val blankId: Int,
    val tokenMinId: Int,
    val tokenMaxId: Int,
    val temperature: Float,
    val blankBias: Float,
    val beamWidth: Int,
    val tokenTopK: Int,
) {
    init {
        require(blankId >= 0)
        require(tokenMinId >= 0 && tokenMaxId >= tokenMinId)
        require(temperature.isFinite() && temperature > 0.0f)
        require(blankBias.isFinite())
        require(beamWidth > 0 && tokenTopK > 0)
    }
}

internal data class CtcDecodeResult(
    val tokenIds: List<Int>,
    val confidence: Float,
)

internal class CtcPrefixBeamDecoder(
    private val config: CtcDecoderConfig = CSL_DAILY_DECODER_CONFIG,
) {
    private data class BeamScore(
        var blank: Double = NEGATIVE_INFINITY,
        var nonBlank: Double = NEGATIVE_INFINITY,
    ) {
        fun total(): Double = logAdd(blank, nonBlank)
    }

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

        var beams = mapOf(emptyList<Int>() to BeamScore(blank = 0.0))
        for (time in 0 until timeSteps) {
            val frame = calibratedLogProbabilities(logits, time, classCount)
            val candidateIds = topTokenIds(frame, classCount)
            val next = mutableMapOf<List<Int>, BeamScore>()

            for ((prefix, score) in beams) {
                val blankAcoustic = frame[config.blankId]
                next.scoreFor(prefix).blank = logAdd(
                    next.scoreFor(prefix).blank,
                    score.blank + blankAcoustic,
                    score.nonBlank + blankAcoustic,
                )

                for (token in candidateIds) {
                    if (token == config.blankId) continue
                    val acoustic = frame[token]
                    val endToken = prefix.lastOrNull()
                    val extended = prefix + token
                    if (token == endToken) {
                        next.scoreFor(prefix).nonBlank = logAdd(
                            next.scoreFor(prefix).nonBlank,
                            score.nonBlank + acoustic,
                        )
                        next.scoreFor(extended).nonBlank = logAdd(
                            next.scoreFor(extended).nonBlank,
                            score.blank + acoustic,
                        )
                    } else {
                        next.scoreFor(extended).nonBlank = logAdd(
                            next.scoreFor(extended).nonBlank,
                            score.blank + acoustic,
                            score.nonBlank + acoustic,
                        )
                    }
                }
            }
            beams = next.entries
                .sortedByDescending { it.value.total() }
                .take(config.beamWidth)
                .associate { it.key to it.value }
        }

        val best = beams.maxByOrNull { it.value.total() }
            ?: return CtcDecodeResult(emptyList(), 0.0f)
        val normalized = exp(best.value.total() / timeSteps.toDouble())
            .coerceIn(0.0, 1.0)
            .toFloat()
        return CtcDecodeResult(best.key, normalized)
    }

    private fun calibratedLogProbabilities(
        logits: FloatArray,
        time: Int,
        classCount: Int,
    ): DoubleArray {
        val offset = time * classCount
        val scores = DoubleArray(classCount)
        var maximum = NEGATIVE_INFINITY
        for (token in 0 until classCount) {
            var value = logits[offset + token].toDouble() / config.temperature
            if (token == config.blankId) value += config.blankBias
            scores[token] = value
            maximum = max(maximum, value)
        }
        var sum = 0.0
        for (value in scores) sum += exp(value - maximum)
        val logNormalizer = maximum + ln(sum)
        for (token in scores.indices) scores[token] -= logNormalizer
        return scores
    }

    private fun topTokenIds(frame: DoubleArray, classCount: Int): IntArray {
        val candidates = ArrayList<Int>(config.tokenTopK + 1)
        val upper = minOf(config.tokenMaxId, classCount - 1)
        fun consider(token: Int) {
            val insertAt = candidates.indexOfFirst { frame[token] > frame[it] }
            if (insertAt < 0) {
                if (candidates.size < config.tokenTopK) candidates.add(token)
            } else {
                candidates.add(insertAt, token)
                if (candidates.size > config.tokenTopK) candidates.removeAt(candidates.lastIndex)
            }
        }
        for (token in config.tokenMinId..upper) consider(token)
        consider(config.blankId)
        if (config.blankId !in candidates) candidates.add(config.blankId)
        return candidates.toIntArray()
    }

    private fun MutableMap<List<Int>, BeamScore>.scoreFor(prefix: List<Int>): BeamScore {
        return getOrPut(prefix) { BeamScore() }
    }

    private companion object {
        const val NEGATIVE_INFINITY = Double.NEGATIVE_INFINITY

        fun logAdd(vararg values: Double): Double {
            val maximum = values.maxOrNull() ?: NEGATIVE_INFINITY
            if (maximum == NEGATIVE_INFINITY) return maximum
            var sum = 0.0
            for (value in values) sum += exp(value - maximum)
            return maximum + ln(sum)
        }
    }
}
