package com.example.srt_app.ui

enum class RecognitionPhase {
    WaitingForHand,
    Recognizing,
    Translated,
    NoMatch,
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
): TranslatorUiModel {
    val normalizedTranslation = translation.trim()
    val normalizedCandidate = candidate.trim().replace(Regex("\\s+"), " ")
    val normalizedNotice = notice.trim()
    val phase = when {
        normalizedTranslation.isNotEmpty() || normalizedCandidate.isNotEmpty() -> {
            RecognitionPhase.Translated
        }
        normalizedNotice.isNotEmpty() -> RecognitionPhase.NoMatch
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
