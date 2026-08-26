package com.example.srt_app.ml

import android.content.Context

internal class CslDailyVocabulary(private val tokens: List<String>) {
    init {
        require(tokens.size <= CSL_DAILY_BLANK_ID) {
            "Vocabulary must not contain the CTC blank class"
        }
    }

    fun render(tokenIds: List<Int>): String {
        return tokenIds.asSequence()
            .filter { it in CSL_DAILY_TOKEN_MIN_ID until tokens.size }
            .map { tokens[it].trim() }
            .filter { it.isNotEmpty() && !it.startsWith("<") }
            .joinToString(" ")
    }

    companion object {
        fun load(context: Context): CslDailyVocabulary {
            val tokens = context.assets.open(CSL_DAILY_VOCABULARY_ASSET)
                .bufferedReader(Charsets.UTF_8)
                .useLines { lines -> lines.toList() }
            require(tokens.size == CSL_DAILY_TOKEN_MAX_ID + 1) {
                "Expected ${CSL_DAILY_TOKEN_MAX_ID + 1} CSL-Daily tokens, got ${tokens.size}"
            }
            return CslDailyVocabulary(tokens)
        }
    }
}
