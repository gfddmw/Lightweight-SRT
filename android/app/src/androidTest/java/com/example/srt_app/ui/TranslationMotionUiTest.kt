package com.example.srt_app.ui

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.Density
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.foundation.background
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.test.*
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.srt_app.R
import com.example.srt_app.ml.*
import com.example.srt_app.ui.theme.SRTAppTheme
import com.airbnb.lottie.LottieCompositionFactory
import java.io.File
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class TranslationMotionUiTest {
    @get:Rule val compose = createComposeRule()
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private fun label(id: Int) = context.getString(id)

    private fun panel(entries: List<SentenceEntry>, canFinish: Boolean = false, onRetry: () -> Unit = {}) {
        compose.setContent {
            SRTAppTheme {
                SRTScreen(translationResult = entries.filter { it.status == SentenceStatus.Complete }.joinToString("\n") { it.text },
                    onStartCamera = {}, onNavigateToProfile = {}, sentenceEntries = entries,
                    sentenceConfigured = true, canFinishSentence = canFinish, onRetrySentences = onRetry)
            }
        }
    }

    private fun snapshot(name: String) {
        compose.mainClock.advanceTimeBy(2400)
        compose.waitForIdle()
        val directory = File(context.getExternalFilesDir(null), "ui-motion").apply { mkdirs() }
        compose.onRoot().captureToImage().asAndroidBitmap().let { bitmap ->
            File(directory, "$name.png").outputStream().use { bitmap.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, it) }
        }
    }

    @Test fun emptyConversationHasGuidanceAndDisabledActions() {
        panel(emptyList())
        compose.onNodeWithText(label(R.string.sentence_placeholder)).assertIsDisplayed()
        compose.onNodeWithText(label(R.string.sentence_finish)).assertIsNotEnabled()
        compose.onNodeWithContentDescription(label(R.string.sentence_copy)).assertIsNotEnabled()
        compose.onNodeWithContentDescription(label(R.string.sentence_clear)).assertIsNotEnabled()
        snapshot("empty")
    }

    @Test fun bundledArtworkParsesWithoutUnsupportedFeatures() {
        for (resource in listOf(R.raw.motion_conversation, R.raw.motion_waveform, R.raw.motion_complete)) {
            val result = LottieCompositionFactory.fromRawResSync(context, resource)
            assertNull("Artwork must parse: $resource", result.exception)
            assertNotNull(result.value)
            assertTrue("Artwork must have visible duration", result.value!!.duration > 0)
            assertTrue("Artwork must use supported features", result.value!!.warnings.isEmpty())
        }
    }

    @Test fun earlierTranslationRemainsWhenNextSentenceGenerates() {
        panel(listOf(SentenceEntry(1, "你好", SentenceStatus.Complete, "你好，很高兴认识你。"),
            SentenceEntry(2, "学习 手语", SentenceStatus.Translating)))
        compose.onNodeWithText("你好，很高兴认识你。").assertIsDisplayed()
        compose.onNodeWithText(context.getString(R.string.sentence_generating, 2)).assertIsDisplayed()
        compose.onNodeWithContentDescription(label(R.string.sentence_copy)).assertIsEnabled()
        snapshot("generating")
    }

    @Test fun failedSentenceShowsReminderWithoutRemovingEarlierTranslation() {
        panel(listOf(SentenceEntry(1, "天气 好", SentenceStatus.Complete, "今天天气很好，我们一起出去走走吧。"),
            SentenceEntry(2, "学习", SentenceStatus.Failed, failure = SentenceFailure.Timeout)))
        compose.onNodeWithText(label(R.string.sentence_retry)).assertDoesNotExist()
        compose.onNodeWithText(context.getString(R.string.sentence_failed_number, 2, label(R.string.sentence_timeout)))
            .assertIsDisplayed()
        compose.onNodeWithText("今天天气很好，我们一起出去走走吧。").assertIsDisplayed()
        snapshot("failure-notice")
    }

    @Test fun modeSwitchPreservesUnsavedProviderConfiguration() {
        var saved: SentenceTranslationConfig? = null
        var savedMode: SentenceGenerationMode? = null
        compose.setContent { SRTAppTheme {
            SentenceSettingsScreen(SentenceTranslationConfig("https://example.com/v1/chat/completions", "demo", "test-only"),
                SentenceGenerationMode.Online, {}, { config, mode -> saved = config; savedMode = mode })
        } }
        compose.onNodeWithText(label(R.string.sentence_model)).performScrollTo().performTextReplacement("edited-model")
        compose.onNodeWithText(label(R.string.sentence_mode_offline)).performScrollTo()
        compose.onNodeWithText(label(R.string.sentence_mode_offline)).performClick()
        compose.mainClock.advanceTimeBy(500)
        compose.waitForIdle()
        snapshot("settings-offline")
        compose.onNodeWithText(label(R.string.sentence_mode_online)).performScrollTo().performClick()
        compose.mainClock.advanceTimeBy(500)
        compose.onNodeWithText("edited-model").assertExists()
        compose.onNodeWithText(label(R.string.save)).performScrollTo().performClick()
        compose.runOnIdle {
            assertEquals("edited-model", saved?.model)
            assertEquals("test-only", saved?.apiKey)
            assertEquals(SentenceGenerationMode.Online, savedMode)
        }
        snapshot("settings-online")
    }

    @Test fun shortViewportKeepsFinishAndRetryVisible() {
        compose.setContent { CompositionLocalProvider(LocalDensity provides Density(LocalDensity.current.density, 2f)) { SRTAppTheme {
            Box(Modifier.fillMaxWidth().height(400.dp)) {
                SRTScreen(translationResult = "", onStartCamera = {}, onNavigateToProfile = {},
                    sentenceEntries = listOf(SentenceEntry(1, "学习", SentenceStatus.Failed, failure = SentenceFailure.Timeout)),
                    sentenceConfigured = true, canFinishSentence = true)
            }
        } } }
        compose.mainClock.advanceTimeBy(500)
        compose.onNodeWithText(label(R.string.sentence_finish)).assertIsDisplayed().assertIsEnabled()
        compose.onNodeWithText(label(R.string.sentence_retry)).assertDoesNotExist()
        compose.onNodeWithText(context.getString(R.string.sentence_failed_number, 1, label(R.string.sentence_timeout)))
            .performScrollTo().assertIsDisplayed()
        snapshot("short-viewport")
    }

    @Test fun longConversationCanScrollAndClear() {
        var cleared = false
        val entries = mutableStateOf((1..6).map { SentenceEntry(it.toLong(), "学习", SentenceStatus.Complete,
            "第${it}句话：今天我们一起学习手语，让沟通变得更加自然。") })
        compose.setContent { SRTAppTheme {
            SRTScreen(translationResult = "", onStartCamera = {}, onNavigateToProfile = {},
                sentenceEntries = entries.value, sentenceConfigured = true, textSize = "AAA",
                onClearConversation = { cleared = true; entries.value = emptyList() })
        } }
        compose.mainClock.advanceTimeBy(1000)
        compose.onNodeWithText("第6句话：今天我们一起学习手语，让沟通变得更加自然。").assertIsDisplayed()
        snapshot("large-text")
        compose.onNodeWithContentDescription(label(R.string.sentence_clear)).performClick()
        compose.mainClock.advanceTimeBy(500)
        compose.runOnIdle { assertTrue(cleared) }
        compose.onNodeWithText(label(R.string.sentence_placeholder)).assertIsDisplayed()
    }

    @Test fun newRecognitionNoticeIsRevealedAfterLongConversation() {
        val notice = mutableStateOf("")
        val entries = (1..6).map { SentenceEntry(it.toLong(), "学习", SentenceStatus.Complete,
            "第${it}句话：今天我们一起学习手语，让沟通变得更加自然。") }
        compose.setContent { SRTAppTheme {
            SRTScreen(translationResult = entries.joinToString("\n") { it.text },
                translationNotice = notice.value, onStartCamera = {}, onNavigateToProfile = {},
                sentenceEntries = entries, sentenceConfigured = true)
        } }
        compose.waitForIdle()
        compose.runOnIdle { notice.value = label(R.string.no_translation_result) }
        compose.onNodeWithText(label(R.string.no_translation_result)).assertIsDisplayed()
        compose.onNodeWithText(label(R.string.recognition_no_match)).assertIsDisplayed()
        compose.onNodeWithContentDescription(label(R.string.sentence_copy)).assertIsEnabled()
        snapshot("recognition-notice")
    }
}
