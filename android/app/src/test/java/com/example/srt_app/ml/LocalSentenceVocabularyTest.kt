package com.example.srt_app.ml

import org.junit.Assert.*
import org.junit.Test

class LocalSentenceVocabularyTest {
    @Test fun `character model inserts gloss boundaries exactly as training`() {
        val tokens = listOf("<pad>", "<bos>", "<eos>", "<unk>", "<sep>", "我", "学", "校", "去", "。")
        val codec = LocalSentenceVocabulary(tokens, tokens, 128, "characters")
        assertArrayEquals(longArrayOf(5, 4, 6, 7, 4, 8, 2), codec.encode("我 学校 去"))
        assertArrayEquals(longArrayOf(3, 3, 2), codec.encode("未知"))
        assertEquals("我去学校。", codec.decode(longArrayOf(5, 8, 6, 7, 9, 2)))
    }

    private fun codec() = LocalSentenceVocabulary(
        listOf("<pad>", "<bos>", "<eos>", "<unk>", "我", "学校", "去"),
        listOf("<pad>", "<bos>", "<eos>", "<unk>", "我", "去", "学", "校", "。"),
        maxSourceTokens = 8,
    )

    @Test fun `gloss tokenization matches training and preserves unknown tokens`() {
        assertArrayEquals(longArrayOf(4, 5, 6, 2), codec().encode(" 我  学校 去 "))
        assertArrayEquals(longArrayOf(3, 2), codec().encode("未知"))
    }

    @Test fun `character decoding stops at EOS and rejects unfinished output`() {
        assertEquals("我去学校。", codec().decode(longArrayOf(4, 5, 6, 7, 8, 2, 5)))
        assertEquals("我。", codec().decode(longArrayOf(1, 4, 8, 2, 0)))
        assertThrows(IllegalArgumentException::class.java) { codec().decode(longArrayOf(4, 5)) }
        assertThrows(IllegalArgumentException::class.java) { codec().decode(longArrayOf(3, 2)) }
    }

    @Test fun `overlong utterances are rejected instead of silently losing words`() {
        assertThrows(IllegalArgumentException::class.java) { codec().encode("我 我 我 我 我 我 我 我") }
    }
}
