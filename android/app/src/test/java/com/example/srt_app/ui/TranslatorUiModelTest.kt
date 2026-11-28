package com.example.srt_app.ui

import org.junit.Assert.assertEquals
import org.junit.Test

class TranslatorUiModelTest {
    @Test
    fun `new recognition failure is visible while earlier translations are retained`() {
        val model = translatorUiModel(false, "你好。", notice = "请重新表达这句")
        assertEquals(RecognitionPhase.NoMatch, model.phase)
        assertEquals("你好。", model.translation)
        assertEquals(true, model.hasResult)
    }

    @Test
    fun `generating a later sentence keeps earlier text and shows processing`() {
        val model = translatorUiModel(false, "你好。", isGenerating = true)
        assertEquals(RecognitionPhase.Generating, model.phase)
        assertEquals("你好。", model.translation)
    }

    @Test
    fun `failed sentence is visible even when earlier sentences succeeded`() {
        val model = translatorUiModel(false, "你好。", hasFailure = true)
        assertEquals(RecognitionPhase.TranslationError, model.phase)
        assertEquals(true, model.hasResult)
    }
    @Test
    fun `shows waiting guidance when no hand is visible`() {
        val model = translatorUiModel(hasHand = false, translation = "")

        assertEquals(RecognitionPhase.WaitingForHand, model.phase)
        assertEquals(false, model.hasResult)
    }

    @Test
    fun `shows recognizing state while a hand is visible without a result`() {
        val model = translatorUiModel(hasHand = true, translation = "")

        assertEquals(RecognitionPhase.Recognizing, model.phase)
        assertEquals(false, model.hasResult)
    }

    @Test
    fun `keeps a stable translated state after a result is produced`() {
        val model = translatorUiModel(hasHand = false, translation = "Good morning")

        assertEquals(RecognitionPhase.Translated, model.phase)
        assertEquals(true, model.hasResult)
        assertEquals("Good morning", model.translation)
    }

    @Test
    fun `blank translation content is normalized`() {
        val model = translatorUiModel(
            hasHand = true,
            translation = "   ",
            candidate = "   ",
        )

        assertEquals(RecognitionPhase.Recognizing, model.phase)
        assertEquals("", model.translation)
        assertEquals("", model.candidate)
    }

    @Test
    fun `candidate-only provisional text is rendered as a result`() {
        val model = translatorUiModel(
            hasHand = true,
            translation = "",
            candidate = "  他   今天 去  ",
        )

        assertEquals(RecognitionPhase.Translated, model.phase)
        assertEquals(true, model.hasResult)
        assertEquals("", model.translation)
        assertEquals("他 今天 去", model.candidate)
    }

    @Test
    fun `empty final decode is shown as a no-match notice rather than translated text`() {
        val model = translatorUiModel(
            hasHand = true,
            translation = "",
            notice = "未识别到有效的连续手语，请移动双手后重试",
        )

        assertEquals(RecognitionPhase.NoMatch, model.phase)
        assertEquals(false, model.hasResult)
        assertEquals("未识别到有效的连续手语，请移动双手后重试", model.notice)
    }
}
