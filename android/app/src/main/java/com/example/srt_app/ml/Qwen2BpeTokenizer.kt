package com.example.srt_app.ml

import com.google.gson.JsonParser
import java.io.ByteArrayOutputStream
import java.text.Normalizer
import java.util.regex.Pattern

/**
 * Pure-Kotlin byte-level BPE tokenizer for pruned Qwen2.5-0.5B-Instruct ONNX assets.
 *
 * Matches HuggingFace Qwen2TokenizerFast (NFC normalization + Qwen2 split regex + GPT-2
 * byte-to-unicode mapping + iterative rank-ordered BPE merges + special tokens).
 */
class Qwen2BpeTokenizer(
    private val idToToken: List<String>,
    merges: List<String>,
    val imStartId: Int,
    val imEndId: Int,
    val eosId: Int,
) {
    private val tokenToId: HashMap<String, Int> = HashMap<String, Int>(idToToken.size * 2).apply {
        for (i in idToToken.indices) {
            put(idToToken[i], i)
        }
    }

    private val bpeRanks: HashMap<Long, Int> = HashMap<Long, Int>(merges.size * 2).apply {
        for (rank in merges.indices) {
            val line = merges[rank]
            val space = line.indexOf(' ')
            if (space > 0) {
                val a = tokenToId[line.substring(0, space)] ?: continue
                val b = tokenToId[line.substring(space + 1)] ?: continue
                put(pairKey(a, b), rank)
            }
        }
    }

    private val mergedIdCache: HashMap<Long, Int> = HashMap<Long, Int>(merges.size * 2).apply {
        for (line in merges) {
            val space = line.indexOf(' ')
            if (space > 0) {
                val left = line.substring(0, space)
                val right = line.substring(space + 1)
                val a = tokenToId[left] ?: continue
                val b = tokenToId[right] ?: continue
                val ab = tokenToId[left + right] ?: continue
                put(pairKey(a, b), ab)
            }
        }
    }

    private val byteTokenIds: IntArray = IntArray(256) { b ->
        tokenToId[BYTE_TO_UNICODE[b].toString()]
            ?: error("Pruned Qwen2 tokenizer missing base byte token for byte=$b")
    }

    private val specialTokens: Map<String, Int> = linkedMapOf(
        SPECIAL_IM_START to imStartId,
        SPECIAL_IM_END to imEndId,
        SPECIAL_EOS to eosId,
    )

    private val specialIds: Set<Int> = setOf(imStartId, imEndId, eosId)

    /** Encodes a gloss into the exact chat prompt used during LoRA fine-tuning. */
    fun encodeGlossPrompt(gloss: String): LongArray {
        val cleaned = gloss.trim()
        val prompt = "$SPECIAL_IM_START" + "user\n将手语词忠实译成中文：$cleaned$SPECIAL_IM_END\n$SPECIAL_IM_START" + "assistant\n"
        return encode(prompt)
    }

    fun encode(text: String): LongArray {
        val normalized = Normalizer.normalize(text, Normalizer.Form.NFC)
        val out = ArrayList<Int>(normalized.length + 16)
        var cursor = 0
        val matcher = SPECIAL_PATTERN.matcher(normalized)
        while (matcher.find()) {
            if (matcher.start() > cursor) {
                encodePlain(normalized.substring(cursor, matcher.start()), out)
            }
            val special = matcher.group()
            out.add(specialTokens.getValue(special))
            cursor = matcher.end()
        }
        if (cursor < normalized.length) {
            encodePlain(normalized.substring(cursor), out)
        }
        return LongArray(out.size) { out[it].toLong() }
    }

    fun decode(ids: LongArray, skipSpecialTokens: Boolean = true): String {
        val bytes = ByteArrayOutputStream(ids.size * 4)
        for (rawId in ids) {
            val id = rawId.toInt()
            if (skipSpecialTokens && id in specialIds) continue
            if (id !in idToToken.indices) continue
            val tok = idToToken[id]
            for (i in tok.indices) {
                val b = UNICODE_TO_BYTE[tok[i]]
                if (b != null) bytes.write(b)
            }
        }
        return String(bytes.toByteArray(), Charsets.UTF_8)
    }

    private fun encodePlain(segment: String, out: MutableList<Int>) {
        val matcher = SPLIT_PATTERN.matcher(segment)
        while (matcher.find()) {
            val piece = matcher.group()
            val utf8 = piece.toByteArray(Charsets.UTF_8)
            if (utf8.isEmpty()) continue
            var len = utf8.size
            val word = IntArray(len) { byteTokenIds[utf8[it].toInt() and 0xFF] }
            while (len > 1) {
                var bestRank = Int.MAX_VALUE
                var bestA = -1
                var bestB = -1
                for (i in 0 until len - 1) {
                    val rank = bpeRanks[pairKey(word[i], word[i + 1])]
                    if (rank != null && rank < bestRank) {
                        bestRank = rank
                        bestA = word[i]
                        bestB = word[i + 1]
                    }
                }
                if (bestRank == Int.MAX_VALUE) break
                val mergedId = mergedIdCache[pairKey(bestA, bestB)] ?: break
                var write = 0
                var read = 0
                while (read < len) {
                    if (read < len - 1 && word[read] == bestA && word[read + 1] == bestB) {
                        word[write++] = mergedId
                        read += 2
                    } else {
                        word[write++] = word[read++]
                    }
                }
                len = write
            }
            for (i in 0 until len) {
                out.add(word[i])
            }
        }
    }

    companion object {
        const val SPECIAL_EOS = "<|endoftext|>"
        const val SPECIAL_IM_START = "<|im_start|>"
        const val SPECIAL_IM_END = "<|im_end|>"

        private val SPECIAL_PATTERN: Pattern = Pattern.compile(
            Pattern.quote(SPECIAL_IM_START) + "|" +
                Pattern.quote(SPECIAL_IM_END) + "|" +
                Pattern.quote(SPECIAL_EOS),
        )

        // Exact Qwen2 pre-tokenization split regex from tokenizer.json
        private val SPLIT_PATTERN: Pattern = Pattern.compile(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        )

        private val BYTE_TO_UNICODE: CharArray = CharArray(256)
        private val UNICODE_TO_BYTE: HashMap<Char, Int> = HashMap(512)

        init {
            val direct = BooleanArray(256)
            for (b in '!'.code..'~'.code) direct[b] = true
            for (b in 0xA1..0xAC) direct[b] = true
            for (b in 0xAE..0xFF) direct[b] = true
            var extra = 0
            for (b in 0..255) {
                val ch = if (direct[b]) b.toChar() else (256 + extra++).toChar()
                BYTE_TO_UNICODE[b] = ch
                UNICODE_TO_BYTE[ch] = b
            }
        }

        private fun pairKey(a: Int, b: Int): Long = (a.toLong() shl 32) or (b.toLong() and 0xFFFFFFFFL)

        fun fromJson(jsonText: String): Qwen2BpeTokenizer {
            val root = JsonParser.parseString(jsonText).asJsonObject
            val tokensArr = root.getAsJsonArray("tokens")
            val tokens = ArrayList<String>(tokensArr.size())
            for (el in tokensArr) tokens.add(el.asString)
            val mergesArr = root.getAsJsonArray("merges")
            val merges = ArrayList<String>(mergesArr.size())
            for (el in mergesArr) merges.add(el.asString)
            return Qwen2BpeTokenizer(
                idToToken = tokens,
                merges = merges,
                imStartId = root["im_start_id"].asInt,
                imEndId = root["im_end_id"].asInt,
                eosId = root["eos_id"].asInt,
            )
        }
    }
}
