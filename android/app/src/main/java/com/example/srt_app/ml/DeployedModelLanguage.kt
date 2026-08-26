package com.example.srt_app.ml

internal const val DEPLOYED_SIGN_LANGUAGE = "CSL"
internal const val DEPLOYED_OUTPUT_LANGUAGE = "zh"

/** The bundled model has one fixed sign-language and vocabulary contract. */
internal fun deployedSignLanguage(@Suppress("UNUSED_PARAMETER") saved: String?): String =
    DEPLOYED_SIGN_LANGUAGE

internal fun deployedOutputLanguage(@Suppress("UNUSED_PARAMETER") saved: String?): String =
    DEPLOYED_OUTPUT_LANGUAGE
