package com.example.srt_app.ml

/** Case-sensitive BERT WordPiece codec shared with sentence_training_data.py (HF 4.26). */
class ChineseT5Tokenizer(tokens: List<String>, private val maxSourceTokens: Int = 256,
    private val sourceFormat: String = "boundaries") {
    private val tokens = tokens.toList()
    private val vocabulary = this.tokens.withIndex().associate { it.value to it.index.toLong() }
    private val specialTokens = listOf("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]") +
        (1..5).map { "[unused$it]" }

    init {
        require(sourceFormat in listOf("boundaries", "plain")) { "Unsupported source format" }
        require(maxSourceTokens >= 2) { "Invalid source token limit" }
        for ((token, id) in listOf("[PAD]" to 0, "[UNK]" to 100, "[CLS]" to 101, "[SEP]" to 102, "[MASK]" to 103) +
            (1..5).map { "[unused$it]" to it }) {
            require(this.tokens.getOrNull(id) == token) { "Unexpected Chinese BERT vocabulary: $token" }
        }
    }

    fun encode(recognition: SentenceRecognition): LongArray {
        val primary = normalizeWords(recognition.gloss)
        require(primary.isNotEmpty()) { "Empty primary recognition" }
        val primaryIds = encodeText(formatSource(primary, emptyList()))
        require(primaryIds.size <= maxSourceTokens) { "Primary utterance exceeds model input length" }
        val choices = recognition.alternatives.toMutableList()
        while (choices.isNotEmpty()) {
            val encoded = encodeText(formatSource(primary, choices))
            if (encoded.size <= maxSourceTokens) return encoded
            // Match Python's tail dropping, including duplicates and empty candidates.
            val alternative = choices.lastOrNull { normalizeWords(it.gloss) != primary }
            if (alternative != null) choices.remove(alternative) else choices.clear()
        }
        return primaryIds
    }

    fun decode(ids: LongArray): String {
        val eos = ids.indexOf(102L)
        require(eos >= 0) { "Generated sentence has no EOS" }
        return buildString {
            for (index in 0 until eos) {
                val id = ids[index]
                require(id >= 0 && id < tokens.size.toLong()) { "Generated token is outside vocabulary" }
                val token = tokens[id.toInt()]
                require(id !in 0L..103L && !RESERVED.matches(token)) { "Generated sentence contains a reserved or unknown token" }
                append(token.removePrefix("##"))
            }
        }.codePoints().toArray().filterNot(::isPythonWhitespace).let(::fromCodePoints)
    }

    private fun formatSource(primary: String, candidates: List<RecognitionAlternative>): String = buildString {
        append("手语译文：")
        val separator = if (sourceFormat == "boundaries") " [unused1] " else " "
        append(primary.replace(" ", separator))
        if (candidates.isNotEmpty()) {
            candidates.asSequence().map { normalizeWords(it.gloss) }
                .filter { it.isNotEmpty() && it != primary }.distinct().take(2).forEach {
                    append(" [unused2] ")
                    append(it.replace(" ", separator))
                }
            val weight = candidates.firstOrNull { normalizeWords(it.gloss) == primary }?.relativeWeight ?: 0f
            append(when {
                weight >= .7f -> " [unused3]"
                weight >= .45f -> " [unused4]"
                else -> " [unused5]"
            })
        }
    }

    private fun encodeText(text: String): LongArray {
        val ids = mutableListOf(101L)
        var start = 0
        var position = 0
        // Added tokens are recognized before BasicTokenizer, including when adjacent to text.
        while (position < text.length) {
            val special = specialTokens.firstOrNull { text.startsWith(it, position) }
            if (special == null) {
                position += Character.charCount(text.codePointAt(position))
            } else {
                basicTokenize(text.substring(start, position)).forEach { ids.addAll(wordPiece(it)) }
                ids.add(vocabulary.getValue(special))
                position += special.length
                start = position
            }
        }
        basicTokenize(text.substring(start)).forEach { ids.addAll(wordPiece(it)) }
        ids.add(102L)
        return ids.toLongArray()
    }

    private fun basicTokenize(text: String): List<String> {
        val cleaned = buildString {
            for (cp in text.codePoints().toArray()) {
                if (cp == 0 || cp == 0xFFFD || isControl(cp)) continue
                when {
                    isBertWhitespace(cp) -> append(' ')
                    isChinese(cp) -> { append(' '); appendCodePoint(cp); append(' ') }
                    else -> appendCodePoint(cp)
                }
            }
        }
        val result = mutableListOf<String>()
        for (word in splitWords(cleaned)) {
            if (word in specialTokens) {
                result.add(word)
                continue
            }
            val piece = StringBuilder()
            fun flush() { if (piece.isNotEmpty()) { result.add(piece.toString()); piece.setLength(0) } }
            for (cp in word.codePoints().toArray()) {
                if (isPunctuation(cp)) { flush(); result.add(String(Character.toChars(cp))) }
                else piece.appendCodePoint(cp)
            }
            flush()
        }
        return result
    }

    private fun wordPiece(word: String): List<Long> {
        if (word in specialTokens) return listOf(vocabulary.getValue(word))
        val points = word.codePoints().toArray()
        if (points.size > 100) return listOf(100L)
        val pieces = mutableListOf<Long>()
        var start = 0
        while (start < points.size) {
            var end = points.size
            var found: Long? = null
            while (end > start) {
                val piece = (if (start > 0) "##" else "") + String(points, start, end - start)
                found = vocabulary[piece]
                if (found != null) break
                end--
            }
            if (found == null) return listOf(100L)
            pieces.add(found)
            start = end
        }
        return pieces
    }

    private fun normalizeWords(value: String): String = splitWords(value).joinToString(" ")

    private fun splitWords(value: String): List<String> {
        val words = mutableListOf<String>()
        val word = StringBuilder()
        for (cp in value.codePoints().toArray()) {
            if (isPythonWhitespace(cp)) {
                if (word.isNotEmpty()) { words.add(word.toString()); word.setLength(0) }
            } else word.appendCodePoint(cp)
        }
        if (word.isNotEmpty()) words.add(word.toString())
        return words
    }

    private fun fromCodePoints(points: List<Int>): String = buildString { points.forEach { appendCodePoint(it) } }

    private fun isPythonWhitespace(cp: Int): Boolean = cp in 9..13 || cp in 0x1C..0x20 || cp == 0x85 ||
        Character.getType(cp) in listOf(Character.SPACE_SEPARATOR.toInt(), Character.LINE_SEPARATOR.toInt(), Character.PARAGRAPH_SEPARATOR.toInt())

    private fun isBertWhitespace(cp: Int): Boolean = cp == 0x20 || cp == 9 || cp == 10 || cp == 13 ||
        Character.getType(cp) == Character.SPACE_SEPARATOR.toInt()

    private fun isControl(cp: Int): Boolean = cp != 9 && cp != 10 && cp != 13 && Character.getType(cp) in listOf(
        Character.CONTROL.toInt(), Character.FORMAT.toInt(), Character.PRIVATE_USE.toInt(), Character.SURROGATE.toInt(), Character.UNASSIGNED.toInt(),
    )

    private fun isPunctuation(cp: Int): Boolean = cp in 33..47 || cp in 58..64 || cp in 91..96 || cp in 123..126 ||
        Character.getType(cp) in listOf(Character.CONNECTOR_PUNCTUATION.toInt(), Character.DASH_PUNCTUATION.toInt(),
            Character.START_PUNCTUATION.toInt(), Character.END_PUNCTUATION.toInt(), Character.INITIAL_QUOTE_PUNCTUATION.toInt(),
            Character.FINAL_QUOTE_PUNCTUATION.toInt(), Character.OTHER_PUNCTUATION.toInt())

    private fun isChinese(cp: Int): Boolean = cp in 0x4E00..0x9FFF || cp in 0x3400..0x4DBF ||
        cp in 0x20000..0x2A6DF || cp in 0x2A700..0x2B73F || cp in 0x2B740..0x2B81F ||
        cp in 0x2B820..0x2CEAF || cp in 0xF900..0xFAFF || cp in 0x2F800..0x2FA1F

    private companion object {
        val RESERVED = Regex("\\[unused[0-9]+]|extra[0-9]+|\\[(?:PAD|UNK|CLS|SEP|MASK)]")
    }
}
