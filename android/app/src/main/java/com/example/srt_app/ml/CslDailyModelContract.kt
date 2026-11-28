package com.example.srt_app.ml

internal const val TRANSLATOR_MODEL_ASSET = "csl_daily_holistic77_conformer3_v2.ptl"
internal const val CSL_DAILY_VOCABULARY_ASSET = "csl_daily_gloss_vocab.txt"
internal const val CSL_DAILY_POINT_COUNT = 77
internal const val CSL_DAILY_CLASS_COUNT = 2005
internal const val CSL_DAILY_BLANK_ID = 2004
internal const val CSL_DAILY_TOKEN_MIN_ID = 4
internal const val CSL_DAILY_TOKEN_MAX_ID = 2003
internal const val CSL_DAILY_ANDROID_LITE_RUNTIME_VERSION = "1.13.1"
internal const val CSL_DAILY_MODEL_MANIFEST_ASSET = "$TRANSLATOR_MODEL_ASSET.manifest.json"

internal fun torchLiteRuntimeCompatibilityError(exportedRuntimeVersion: String?): String? {
    if (exportedRuntimeVersion == CSL_DAILY_ANDROID_LITE_RUNTIME_VERSION) return null
    return "CSL-Daily model requires PyTorch Android Lite $exportedRuntimeVersion, " +
        "but the app bundles $CSL_DAILY_ANDROID_LITE_RUNTIME_VERSION. " +
        "Re-export the model with PyTorch $CSL_DAILY_ANDROID_LITE_RUNTIME_VERSION.x."
}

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
    temperature = 1.8f,
    blankBias = -0.30f,
    beamWidth = 10,
    tokenTopK = 12,
)
