package com.example.srt_app.ml

internal class TranslationPresentationPolicy(
    private val provisionalConfidenceThreshold: Float = 0.60f,
) {
    init {
        require(provisionalConfidenceThreshold in 0.0f..1.0f)
    }

    fun shouldPresent(text: String, confidence: Float, isFinal: Boolean): Boolean {
        if (text.isBlank()) return false
        return isFinal || confidence >= provisionalConfidenceThreshold
    }

    fun shouldAnnounce(isFinal: Boolean): Boolean = isFinal
}
