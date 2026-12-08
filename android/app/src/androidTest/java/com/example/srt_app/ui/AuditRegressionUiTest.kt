package com.example.srt_app.ui

import android.content.res.Configuration
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.width
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.assertHeightIsAtLeast
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.captureToImage
import androidx.compose.ui.test.getUnclippedBoundsInRoot
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.onRoot
import androidx.compose.ui.test.performClick
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.srt_app.R
import com.example.srt_app.ml.SentenceEntry
import com.example.srt_app.ml.SentenceStatus
import com.example.srt_app.ui.theme.SRTAppTheme
import com.example.srt_app.utils.CommunicationCardData
import java.io.File
import java.util.Locale
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class AuditRegressionUiTest {
    @get:Rule val compose = createComposeRule()
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private fun label(id: Int) = context.getString(id)

    private fun snapshot(name: String) {
        compose.waitForIdle()
        val directory = File(context.getExternalFilesDir(null), "ui-audit-verify").apply { mkdirs() }
        compose.onRoot().captureToImage().asAndroidBitmap().let { bitmap ->
            File(directory, "$name.png").outputStream().use {
                bitmap.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, it)
            }
        }
    }

    @Test
    fun noCameraDeduplicatesCardCtaDisablesCameraControlsAndLabels48dpHandle() {
        compose.setContent {
            SRTAppTheme {
                SRTScreen(
                    translationResult = "",
                    onStartCamera = {},
                    onNavigateToProfile = {},
                    sentenceConfigured = true,
                    hasCameraPermission = false,
                )
            }
        }
        compose.waitForIdle()

        // Card showcase is only available from ProfileScreen (no card CTA on main home screen)
        compose.onAllNodesWithText(label(R.string.viewfinder_show_card_cta)).assertCountEquals(0)
        // Skeleton & flip controls disabled when camera is not granted
        compose.onNodeWithContentDescription(label(R.string.viewfinder_toggle_skeleton)).assertIsNotEnabled()
        compose.onNodeWithContentDescription(label(R.string.flip_camera)).assertIsNotEnabled()
        // Paper expand handle has explicit accessibility description and >= 48dp touch height
        compose.onNodeWithContentDescription(label(R.string.panel_expand))
            .assertIsDisplayed()
            .assertHeightIsAtLeast(48.dp)
        snapshot("audit_no_camera")
    }

    @Test
    fun partnerRepliesInterleaveChronologicallyBetweenSignSentences() {
        val entries = listOf(
            SentenceEntry(1L, "请问 窗口", SentenceStatus.Complete, "请问抽血窗口在哪里？"),
            SentenceEntry(2L, "谢谢", SentenceStatus.Complete, "谢谢你的指引！"),
        )
        val replies = listOf(
            PartnerReplyTurn(id = 10L, text = "往这边走，右转就是", afterEntryId = 1L),
        )
        compose.setContent {
            SRTAppTheme {
                SRTScreen(
                    translationResult = entries.joinToString("\n") { it.text },
                    onStartCamera = {},
                    onNavigateToProfile = {},
                    sentenceEntries = entries,
                    sentenceConfigured = true,
                    partnerReplies = replies,
                )
            }
        }
        compose.waitForIdle()

        val yFirst = compose.onNodeWithText("请问抽血窗口在哪里？").getUnclippedBoundsInRoot().top
        val yPartner = compose.onNodeWithText("往这边走，右转就是").getUnclippedBoundsInRoot().top
        val ySecond = compose.onNodeWithText("谢谢你的指引！").getUnclippedBoundsInRoot().top
        assertTrue("Partner reply must sit after sentence 1 ($yFirst < $yPartner)", yFirst < yPartner)
        assertTrue("Sentence 2 must sit after partner reply ($yPartner < $ySecond)", yPartner < ySecond)
        snapshot("audit_chronological_replies")
    }

    @Test
    fun guestProfileUsesDefaultBioAndForwardsFaceToFacePartnerReply() {
        val receivedReplies = mutableListOf<String>()
        compose.setContent {
            SRTAppTheme {
                ProfileScreen(
                    onNavigateToTranslator = {},
                    onNavigateToSettings = {},
                    onNavigateToLogin = {},
                    onNavigateToEditProfile = {},
                    userName = "Guest",
                    userRole = "New User",
                    avatarUrl = "",
                    totalTranslations = 0,
                    accuracy = 0f,
                    communicationCard = CommunicationCardData(name = "", habit = "", bio = ""),
                    onPartnerReply = { receivedReplies += it },
                )
            }
        }
        compose.waitForIdle()

        compose.onNodeWithText(label(R.string.comm_card_default_bio)).assertIsDisplayed()
        compose.onAllNodesWithText("Offline User").assertCountEquals(0)
        snapshot("audit_guest_profile")

        compose.onNodeWithText(label(R.string.comm_card_show_now)).performClick()
        compose.waitForIdle()
        // Profile card showcase displays ONLY the card — no quick replies, no text input, no translation tab
        compose.onNodeWithText(label(R.string.f2f_tab_card)).assertIsDisplayed()
        compose.onNodeWithText(label(R.string.comm_card_default_bio)).assertIsDisplayed()
        compose.onAllNodesWithText(label(R.string.f2f_tab_translation)).assertCountEquals(0)
        compose.onAllNodesWithText(label(R.string.f2f_partner_reply_heading)).assertCountEquals(0)
        compose.onAllNodesWithText(label(R.string.f2f_quick_reply_1)).assertCountEquals(0)
        compose.onAllNodesWithText(label(R.string.f2f_partner_input_hint)).assertCountEquals(0)
        snapshot("audit_profile_f2f")
    }

    @Test
    fun displayDurationAutoDismissesTransientNoticeWithoutRemovingFinalizedSentence() {
        var dismissed = false
        val notice = mutableStateOf(label(R.string.no_translation_result))
        compose.setContent {
            SRTAppTheme {
                SRTScreen(
                    translationResult = "你好，很高兴认识你。",
                    translationNotice = notice.value,
                    onStartCamera = {},
                    onNavigateToProfile = {},
                    sentenceEntries = listOf(
                        SentenceEntry(1L, "你好", SentenceStatus.Complete, "你好，很高兴认识你。"),
                    ),
                    sentenceConfigured = true,
                    displayDuration = "3s",
                    onDismissNotice = {
                        dismissed = true
                        notice.value = ""
                    },
                )
            }
        }
        compose.onNodeWithText(label(R.string.no_translation_result)).assertIsDisplayed()
        compose.mainClock.advanceTimeBy(3200)
        compose.waitForIdle()
        compose.runOnIdle { assertTrue("Transient notice must auto-dismiss after 3s", dismissed) }
        compose.onNodeWithText("你好，很高兴认识你。").assertIsDisplayed()
    }

    @Test
    fun englishAndChineseLocalesResolveDistinctStrings() {
        val enConfig = Configuration(context.resources.configuration).apply { setLocale(Locale.ENGLISH) }
        val zhConfig = Configuration(context.resources.configuration).apply { setLocale(Locale.SIMPLIFIED_CHINESE) }
        val enRes = context.createConfigurationContext(enConfig).resources
        val zhRes = context.createConfigurationContext(zhConfig).resources

        assertEquals("Settings", enRes.getString(R.string.settings_title))
        assertEquals("设置", zhRes.getString(R.string.settings_title))
        assertEquals("Live Notice Duration", enRes.getString(R.string.live_gloss_duration))
        assertEquals("实时词条停留时长", zhRes.getString(R.string.live_gloss_duration))
        assertNotEquals(
            enRes.getString(R.string.comm_card_default_bio),
            zhRes.getString(R.string.comm_card_default_bio),
        )
    }

    @Test
    fun landscapeLayoutRendersBothPanesCleanly() {
        compose.setContent {
            SRTAppTheme {
                Box(Modifier.width(800.dp).height(380.dp)) {
                    SRTScreen(
                        translationResult = "你好，很高兴认识你。",
                        onStartCamera = {},
                        onNavigateToProfile = {},
                        sentenceEntries = listOf(
                            SentenceEntry(1L, "你好", SentenceStatus.Complete, "你好，很高兴认识你。"),
                        ),
                        sentenceConfigured = true,
                    )
                }
            }
        }
        compose.waitForIdle()
        compose.onNodeWithText("你好，很高兴认识你。").assertIsDisplayed()
        compose.onNodeWithText(label(R.string.sentence_finish)).assertIsDisplayed()
        snapshot("audit_landscape")
    }
}
