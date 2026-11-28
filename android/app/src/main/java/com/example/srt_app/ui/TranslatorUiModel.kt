package com.example.srt_app.ui

enum class RecognitionPhase {
    WaitingForHand,
    Recognizing,
    Translated,
    NoMatch,
    Generating,
    TranslationError,
}

data class TranslatorUiModel(
    val phase: RecognitionPhase,
    val translation: String,
    val candidate: String,
    val notice: String,
) {
    val hasResult: Boolean = translation.isNotEmpty() || candidate.isNotEmpty()
}

fun translatorUiModel(
    hasHand: Boolean,
    translation: String,
    candidate: String = "",
    notice: String = "",
    isGenerating: Boolean = false,
    hasFailure: Boolean = false,
): TranslatorUiModel {
    val normalizedTranslation = translation.trim()
    val normalizedCandidate = candidate.trim().replace(Regex("\\s+"), " ")
    val normalizedNotice = notice.trim()
    val phase = when {
        isGenerating -> RecognitionPhase.Generating
        hasFailure -> RecognitionPhase.TranslationError
        normalizedNotice.isNotEmpty() -> RecognitionPhase.NoMatch
        normalizedTranslation.isNotEmpty() || normalizedCandidate.isNotEmpty() -> {
            RecognitionPhase.Translated
        }
        hasHand -> RecognitionPhase.Recognizing
        else -> RecognitionPhase.WaitingForHand
    }

    return TranslatorUiModel(
        phase = phase,
        translation = normalizedTranslation,
        candidate = normalizedCandidate,
        notice = normalizedNotice,
    )
}
