package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Test

class CslDailyVocabularyTest {
    private val vocabulary = CslDailyVocabulary(
        listOf("<PAD>", "<BOS>", "<EOS>", "<UNK>", "我", "他", "你")
    )

    @Test
    fun `special and blank ids are never rendered`() {
        assertEquals("我 你", vocabulary.render(listOf(0, 4, 2004, 6)))
    }

    @Test
    fun `unknown ids do not leak placeholders into Chinese output`() {
        assertEquals("他", vocabulary.render(listOf(999, 5)))
    }
}
