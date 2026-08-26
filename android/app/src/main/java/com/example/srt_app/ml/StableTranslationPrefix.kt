package com.example.srt_app.ml

internal data class StableTranslationState(
    val committedText: String,
    val candidateText: String,
)

internal class StableTranslationPrefix {
    private var committedTokens = emptyList<String>()
    private var previousTokens: List<String>? = null

    fun observe(text: String): StableTranslationState {
        val currentTokens = text.trim()
            .split(Regex("\\s+"))
            .filter(String::isNotEmpty)
        val previous = previousTokens
        if (previous != null) {
            val common = previous.commonPrefixWith(currentTokens)
            if (
                common.size > committedTokens.size &&
                common.take(committedTokens.size) == committedTokens
            ) {
                committedTokens = common
            }
        }
        previousTokens = currentTokens

        val candidateTokens = if (currentTokens.startsWith(committedTokens)) {
            currentTokens.drop(committedTokens.size)
        } else {
            emptyList()
        }
        return StableTranslationState(
            committedText = committedTokens.joinToString(" "),
            candidateText = candidateTokens.joinToString(" "),
        )
    }

    fun reset() {
        committedTokens = emptyList()
        previousTokens = null
    }

    private fun List<String>.commonPrefixWith(other: List<String>): List<String> {
        val length = indices.takeWhile { index ->
            index < other.size && this[index] == other[index]
        }.count()
        return take(length)
    }

    private fun List<String>.startsWith(prefix: List<String>): Boolean {
        return size >= prefix.size && prefix.indices.all { index ->
            this[index] == prefix[index]
        }
    }
}
