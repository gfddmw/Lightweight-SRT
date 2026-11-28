package com.example.srt_app.ml

import com.google.gson.JsonParser
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

class Qwen2BpeTokenizerTest {

    private fun buildByteOnlyTokenizer(extraTokens: List<String> = emptyList(), merges: List<String> = emptyList()): Qwen2BpeTokenizer {
        val direct = BooleanArray(256)
        for (b in '!'.code..'~'.code) direct[b] = true
        for (b in 0xA1..0xAC) direct[b] = true
        for (b in 0xAE..0xFF) direct[b] = true
        val tokens = ArrayList<String>(256 + extraTokens.size + 3)
        var extra = 0
        for (b in 0..255) {
            tokens.add((if (direct[b]) b.toChar() else (256 + extra++).toChar()).toString())
        }
        tokens.addAll(extraTokens)
        val eosId = tokens.size
        tokens.add(Qwen2BpeTokenizer.SPECIAL_EOS)
        val imStartId = tokens.size
        tokens.add(Qwen2BpeTokenizer.SPECIAL_IM_START)
        val imEndId = tokens.size
        tokens.add(Qwen2BpeTokenizer.SPECIAL_IM_END)
        return Qwen2BpeTokenizer(
            idToToken = tokens,
            merges = merges,
            imStartId = imStartId,
            imEndId = imEndId,
            eosId = eosId,
        )
    }

    @Test
    fun roundTripsChineseUtf8AndSpecialTokensLosslessly() {
        val tok = buildByteOnlyTokenizer()
        val prompt = "<|im_start|>user\n手语词：今天 天气 很 好<|im_end|>\n<|im_start|>assistant\n"
        val ids = tok.encode(prompt)
        assertEquals(tok.imStartId.toLong(), ids.first())
        assertEquals("user\n手语词：今天 天气 很 好\nassistant\n", tok.decode(ids, skipSpecialTokens = true))
    }

    @Test
    fun appliesRankOrderedBpeMergesDeterministically() {
        // UTF-8 of "a" is 97, "b" is 98, "c" is 99 -> direct chars 'a', 'b', 'c'
        val tok = buildByteOnlyTokenizer(
            extraTokens = listOf("ab", "bc", "abc"),
            merges = listOf("b c", "a b", "a bc"),
        )
        // Because "b c" has rank 0 (< "a b" rank 1), "abc" merges b+c -> bc, then a+bc -> abc!
        val ids = tok.encode("abc")
        val abcId = 256 + 2
        assertArrayEquals(longArrayOf(abcId.toLong()), ids)
        assertEquals("abc", tok.decode(ids))
    }

    @Test
    fun encodeGlossPromptWrapsWithExactChatTemplate() {
        val tok = buildByteOnlyTokenizer()
        val ids = tok.encodeGlossPrompt("  我 喜欢 你  ")
        assertEquals(tok.imStartId.toLong(), ids[0])
        assertEquals("user\n将手语词忠实译成中文：我 喜欢 你\nassistant\n", tok.decode(ids, skipSpecialTokens = true))
    }

    @Test
    fun matchesPythonPrunedTokenizerExactIdsOnExportedAssets() {
        val tokFile = File("src/main/assets/gloss_sentence_qwen25_tokenizer.json")
        val parityFile = File("../../output/qwen25-onnx-int4-20261128/tokenizer_parity_cases.json")
        if (!tokFile.isFile || !parityFile.isFile) return
        val tok = Qwen2BpeTokenizer.fromJson(tokFile.readText(Charsets.UTF_8))
        val cases = JsonParser.parseString(parityFile.readText(Charsets.UTF_8)).asJsonArray
        for (i in 0 until cases.size()) {
            val c = cases[i].asJsonObject
            val text = c["text"].asString
            val expectedIds = c["ids"].asJsonArray.map { it.asLong }.toLongArray()
            val expectedDecoded = c["decoded"].asString
            val actualIds = tok.encode(text)
            assertArrayEquals("Token ID mismatch on case $i", expectedIds, actualIds)
            assertEquals("Decode mismatch on case $i", expectedDecoded, tok.decode(actualIds, skipSpecialTokens = true))
        }
    }
}
