package com.example.srt_app.ml

internal const val CSL_DAILY_VOCABULARY_ASSET = "csl_daily_gloss_vocab.txt"
internal const val CSL_DAILY_POINT_COUNT = 77
internal const val CSL_DAILY_CLASS_COUNT = 2005
internal const val CSL_DAILY_BLANK_ID = 2004
internal const val CSL_DAILY_TOKEN_MIN_ID = 4
internal const val CSL_DAILY_TOKEN_MAX_ID = 2003

internal fun recommendedTorchThreads(availableProcessors: Int): Int {
    val available = availableProcessors.coerceAtLeast(1)
    return when {
        available >= 8 -> 5
        available >= 5 -> 4
        else -> available
    }
}

internal fun resolveTorchThreads(
    availableProcessors: Int,
    requestedThreads: Int?,
): Int {
    val available = availableProcessors.coerceAtLeast(1)
    return requestedThreads
        ?.coerceIn(1, minOf(6, available))
        ?: recommendedTorchThreads(available)
}

internal val CSL_DAILY_DECODER_CONFIG = CtcDecoderConfig(
    blankId = CSL_DAILY_BLANK_ID,
    tokenMinId = CSL_DAILY_TOKEN_MIN_ID,
    tokenMaxId = CSL_DAILY_TOKEN_MAX_ID,
    temperature = 1.75f,
    blankBias = -0.40f,
    beamWidth = 16,
    tokenTopK = 12,
)

internal data class GlossLmMbrConfig(
    val nbestSize: Int,
    val lmWeight: Double,
    val wordBonus: Double,
    val posteriorScale: Double,
) {
    init {
        require(nbestSize > 0) { "nbestSize must be positive" }
        require(lmWeight.isFinite()) { "lmWeight must be finite" }
        require(wordBonus.isFinite()) { "wordBonus must be finite" }
        require(posteriorScale.isFinite() && posteriorScale >= 0.0) {
            "posteriorScale must be finite and non-negative"
        }
    }
}

internal val CSL_DAILY_GLOSS_LM_MBR_CONFIG = GlossLmMbrConfig(
    nbestSize = 16,
    lmWeight = 0.025,
    wordBonus = 0.10,
    posteriorScale = 0.50,
)
