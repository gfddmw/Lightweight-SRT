package com.example.srt_app.ui

import android.content.pm.ActivityInfo
import android.graphics.Bitmap
import android.os.Build
import android.view.Surface
import androidx.activity.ComponentActivity
import androidx.activity.enableEdgeToEdge
import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsFocused
import androidx.compose.ui.test.getUnclippedBoundsInRoot
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextInput
import androidx.core.view.WindowInsetsCompat
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.srt_app.R
import com.example.srt_app.ui.theme.SRTAppTheme
import com.example.srt_app.utils.CommunicationCardData
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class FaceToFaceImeUiTest {
    @get:Rule
    val compose = createAndroidComposeRule<ComponentActivity>()

    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private fun label(id: Int) = context.getString(id)

    private val sampleCard = CommunicationCardData(
        name = "听障沟通者",
        habit = "手语 + 文字交流",
        bio = "你好，我是听障人士，正在使用手语翻译器与你交流，请放慢语速或直接打字回复，谢谢！",
    )

    private fun saveFullWindowScreenshot(name: String) {
        compose.waitForIdle()
        Thread.sleep(500)
        val bitmap = InstrumentationRegistry.getInstrumentation().uiAutomation.takeScreenshot() ?: return
        val dir = File(context.getExternalFilesDir(null), "f2f-ime-verify").apply { mkdirs() }
        File(dir, "$name.png").outputStream().use {
            bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)
        }
    }

    private fun isImeVisible(): Boolean {
        var visible = false
        compose.activityRule.scenario.onActivity { activity ->
            val insets = activity.window.decorView.rootWindowInsets ?: return@onActivity
            visible = WindowInsetsCompat.toWindowInsetsCompat(insets)
                .isVisible(WindowInsetsCompat.Type.ime())
        }
        return visible
    }

    private fun waitForIme(expectedVisible: Boolean, timeoutMs: Long = 3500L): Boolean {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (System.currentTimeMillis() < deadline) {
            if (isImeVisible() == expectedVisible) return true
            Thread.sleep(100)
        }
        return isImeVisible() == expectedVisible
    }

    private fun decorTopOnScreen(): Int {
        var top = 0
        compose.activityRule.scenario.onActivity { activity ->
            val loc = IntArray(2)
            activity.window.decorView.getLocationOnScreen(loc)
            top = loc[1]
        }
        return top
    }

    private fun currentRotation(): Int {
        var rotation = Surface.ROTATION_0
        compose.activityRule.scenario.onActivity { activity ->
            val display = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                activity.display
            } else {
                @Suppress("DEPRECATION")
                activity.windowManager.defaultDisplay
            }
            rotation = display?.rotation ?: Surface.ROTATION_0
        }
        return rotation
    }

    @Test
    fun translationChatRendersMessagesInPlaceWithoutCardTabOrPartnerLabel() {
        val sent = mutableListOf<String>()
        compose.activityRule.scenario.onActivity { it.enableEdgeToEdge() }
        compose.setContent {
            SRTAppTheme {
                FaceToFaceSheet(
                    translationText = "请问挂号窗口在一楼还是二楼？",
                    communicationCard = sampleCard,
                    initialTab = FaceToFaceTab.Translation,
                    onDismiss = {},
                    onSpeak = {},
                    onPartnerReply = { sent += it },
                )
            }
        }
        compose.waitForIdle()

        // Main translation mode: no Card tab, no "对方回复", uses "快捷回复"
        compose.onNodeWithText(label(R.string.f2f_tab_translation)).assertIsDisplayed()
        compose.onAllNodesWithText(label(R.string.f2f_tab_card)).assertCountEquals(0)
        compose.onAllNodesWithText("对方回复").assertCountEquals(0)
        compose.onNodeWithText(label(R.string.f2f_partner_reply_heading)).assertIsDisplayed()

        // Tap a quick reply -> renders directly inside the current screen
        compose.onNodeWithText(label(R.string.f2f_quick_reply_3)).performClick()
        compose.waitForIdle()
        compose.onAllNodesWithText(label(R.string.f2f_quick_reply_3)).assertCountEquals(2) // chip + rendered chat bubble

        // Type a message with IME -> no window pan, renders directly on screen
        val inputNode = compose.onNode(hasSetTextAction())
        inputNode.performClick()
        assertTrue("IME must open on Translation chat sheet", waitForIme(true))
        inputNode.assertIsFocused()
        assertEquals("Window must not pan upward under adjustResize", 0, decorTopOnScreen())
        val inputBounds = inputNode.getUnclippedBoundsInRoot()
        assertTrue(
            "Input field must maintain full usable height",
            (inputBounds.bottom - inputBounds.top).value >= 48f,
        )

        inputNode.performTextInput("好的，请跟我来")
        compose.onNodeWithContentDescription(label(R.string.send_reply)).performClick()
        compose.waitForIdle()
        compose.onNodeWithText("好的，请跟我来").assertIsDisplayed()
        assertEquals(listOf(label(R.string.f2f_quick_reply_3), "好的，请跟我来"), sent)
    }

    @Test
    fun cardShowcaseDisplaysOnlyCardWithoutAnyReplyControls() {
        compose.activityRule.scenario.onActivity { it.enableEdgeToEdge() }
        compose.setContent {
            SRTAppTheme {
                FaceToFaceSheet(
                    communicationCard = sampleCard,
                    initialTab = FaceToFaceTab.Card,
                    onDismiss = {},
                    onSpeak = {},
                )
            }
        }
        compose.waitForIdle()

        compose.onNodeWithText(label(R.string.f2f_tab_card)).assertIsDisplayed()
        compose.onNodeWithText(sampleCard.name).assertIsDisplayed()
        compose.onNodeWithText(sampleCard.bio).assertIsDisplayed()
        compose.onNodeWithText(label(R.string.f2f_flip_180)).assertIsDisplayed()
        compose.onNodeWithText(label(R.string.f2f_replay_tts)).assertIsDisplayed()

        // Strictly zero reply / input / translation-tab UI
        compose.onAllNodesWithText(label(R.string.f2f_tab_translation)).assertCountEquals(0)
        compose.onAllNodesWithText(label(R.string.f2f_partner_reply_heading)).assertCountEquals(0)
        compose.onAllNodesWithText(label(R.string.f2f_quick_reply_1)).assertCountEquals(0)
        compose.onAllNodes(hasSetTextAction()).assertCountEquals(0)
    }

    @Test
    fun imeOpensReliablyAndStaysFlippedAfterFlip180() {
        val sent = mutableListOf<String>()
        compose.activityRule.scenario.onActivity { it.enableEdgeToEdge() }
        compose.setContent {
            SRTAppTheme {
                FaceToFaceSheet(
                    translationText = "请问抽血窗口在哪里？",
                    communicationCard = sampleCard,
                    initialTab = FaceToFaceTab.Translation,
                    onDismiss = {},
                    onSpeak = {},
                    onPartnerReply = { sent += it },
                )
            }
        }
        compose.waitForIdle()

        compose.onNodeWithText(label(R.string.f2f_flip_180)).performClick()
        compose.waitForIdle()
        Thread.sleep(450)
        compose.onNodeWithText(label(R.string.f2f_flip_restore)).assertIsDisplayed()
        val hardwareFlipped = currentRotation() == Surface.ROTATION_180

        val inputNode = compose.onNode(hasSetTextAction())
        inputNode.performClick()
        assertTrue("IME must open after flipping 180 degrees", waitForIme(true))
        inputNode.assertIsFocused()
        assertEquals("Window must not pan after flip", 0, decorTopOnScreen())
        if (hardwareFlipped) {
            assertEquals("Hardware 180° flip must stay active while partner types", Surface.ROTATION_180, currentRotation())
        }

        inputNode.performTextInput("在一楼大厅右侧")
        compose.onNodeWithContentDescription(label(R.string.send_reply)).performClick()
        compose.waitForIdle()
        compose.onNodeWithText("在一楼大厅右侧").assertIsDisplayed()
        assertEquals(listOf("在一楼大厅右侧"), sent)

        if (hardwareFlipped) {
            compose.onNodeWithText(label(R.string.f2f_flip_restore)).assertIsDisplayed().performClick()
            assertTrue("IME should dismiss when restoring orientation", waitForIme(false))
            compose.waitForIdle()
            Thread.sleep(450)
            assertEquals("Restore must return display to 0°", Surface.ROTATION_0, currentRotation())
        }
    }

    @Test
    fun landscapeImeKeepsInputFieldFullyUsable() {
        val sent = mutableListOf<String>()
        compose.activityRule.scenario.onActivity { activity ->
            activity.enableEdgeToEdge()
            activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE
        }
        Thread.sleep(600)
        try {
            compose.setContent {
                SRTAppTheme {
                    FaceToFaceSheet(
                        translationText = "请问挂号窗口在一楼还是二楼？",
                        communicationCard = sampleCard,
                        initialTab = FaceToFaceTab.Translation,
                        onDismiss = {},
                        onSpeak = {},
                        onPartnerReply = { sent += it },
                    )
                }
            }
            compose.waitForIdle()

            val inputNode = compose.onNode(hasSetTextAction())
            inputNode.performClick()
            assertTrue("IME must open in landscape", waitForIme(true))
            inputNode.assertIsFocused()

            val inputBounds = inputNode.getUnclippedBoundsInRoot()
            val inputHeight = (inputBounds.bottom - inputBounds.top).value
            saveFullWindowScreenshot("verify_05_landscape_ime")
            assertTrue(
                "Input field must not collapse in landscape IME (height=$inputHeight dp)",
                inputHeight >= 48f,
            )

            inputNode.performTextInput("二楼左转")
            compose.onNodeWithContentDescription(label(R.string.send_reply)).performClick()
            compose.waitForIdle()
            assertEquals(listOf("二楼左转"), sent)
        } finally {
            compose.activityRule.scenario.onActivity { activity ->
                activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
            }
        }
    }
}
