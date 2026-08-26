package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Test

class StableTranslationPrefixTest {
    @Test
    fun `first provisional result remains tentative`() {
        val tracker = StableTranslationPrefix()

        val state = tracker.observe("  他   今天 去  ")

        assertEquals("", state.committedText)
        assertEquals("他 今天 去", state.candidateText)
    }

    @Test
    fun `two consecutive results commit only their longest common prefix`() {
        val tracker = StableTranslationPrefix()
        tracker.observe("他 今天 去")

        val state = tracker.observe("他 今天 学校")

        assertEquals("他 今天", state.committedText)
        assertEquals("学校", state.candidateText)
    }

    @Test
    fun `conflicting result cannot retract an already committed prefix`() {
        val tracker = StableTranslationPrefix()
        tracker.observe("他 今天 去")
        tracker.observe("他 今天 学校")

        val state = tracker.observe("我 明天 回家")

        assertEquals("他 今天", state.committedText)
        assertEquals("", state.candidateText)
    }

    @Test
    fun `reset starts a new independent provisional sequence`() {
        val tracker = StableTranslationPrefix()
        tracker.observe("他 今天 去")
        tracker.observe("他 今天 学校")

        tracker.reset()
        val state = tracker.observe("我 明天 回家")

        assertEquals("", state.committedText)
        assertEquals("我 明天 回家", state.candidateText)
    }
}
