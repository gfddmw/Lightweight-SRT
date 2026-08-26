package com.example.srt_app.ml

internal enum class SignerHand { LEFT, RIGHT }

internal fun signerHand(label: String, inputMirrored: Boolean): SignerHand {
    val detectedRight = label == "Right"
    val signerRight = if (inputMirrored) !detectedRight else detectedRight
    return if (signerRight) SignerHand.RIGHT else SignerHand.LEFT
}
