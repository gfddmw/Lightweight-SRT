package com.example.srt_app.ml

/** Training-compatible token IDs; no API or remote tokenizer dependency. */
class LocalSentenceVocabulary(
    sourceTokens: List<String>,
    private val targetTokens: List<String>,
    private val maxSourceTokens: Int = 64,
    private val sourceMode: String = "gloss",
) {
    private val sourceIds = sourceTokens.withIndex().associate { it.value to it.index.toLong() }

    init {
        val specials = listOf("<pad>", "<bos>", "<eos>", "<unk>")
        require(sourceTokens.take(4) == specials && targetTokens.take(4) == specials)
        require(maxSourceTokens >= 2)
        require(sourceMode in listOf("gloss", "characters"))
        if (sourceMode == "characters") require(sourceTokens.getOrNull(4) == "<sep>" && sourceTokens == targetTokens)
    }

    fun encode(gloss: String): LongArray {
        val words = gloss.trim().split(Regex("\\s+")).filter { it.isNotBlank() }
        val tokens = if (sourceMode == "characters") words.flatMapIndexed { index, word ->
            (if (index == 0) emptyList() else listOf("<sep>")) + word.codePoints().toArray().map { String(Character.toChars(it)) }
        } else words
        require(tokens.isNotEmpty() && tokens.size < maxSourceTokens) { "Utterance is empty or exceeds the local model limit" }
        return (tokens.map { sourceIds[it] ?: 3L } + 2L).toLongArray()
    }

    fun decode(ids: LongArray): String {
        require(ids.contains(2L)) { "Incomplete local sentence" }
        val text = buildString {
            for (id in ids) {
                if (id == 2L) break
                require(id != 3L && id < targetTokens.size && id >= 0 && !(sourceMode == "characters" && id == 4L)) { "Invalid generated token" }
                if (id >= 4) append(targetTokens[id.toInt()])
            }
        }.trim()
        require(text.isNotEmpty()) { "Empty local sentence" }
        return text
    }
}

enum class SentenceGenerationMode { Offline, Online }
