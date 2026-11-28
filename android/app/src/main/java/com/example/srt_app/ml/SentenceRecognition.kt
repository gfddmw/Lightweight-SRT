package com.example.srt_app.ml

/** Relative weight is normalized over the returned candidates, not a calibrated probability. */
data class RecognitionAlternative(
    val gloss: String,
    val relativeWeight: Float,
    val logScore: Double? = null,
)

/** Compact sentence evidence: no frame tensors or raw logits enter the transcript controller. */
data class SentenceRecognition(
    val gloss: String,
    /** Existing geometric CTC score; not a calibrated probability of correctness. */
    val confidence: Float? = null,
    /** Includes the primary candidate first when scored alternatives are available. */
    val alternatives: List<RecognitionAlternative> = emptyList(),
)
