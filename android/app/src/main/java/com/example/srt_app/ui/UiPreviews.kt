package com.example.srt_app.ui

import android.content.res.Configuration
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import com.example.srt_app.ml.SentenceEntry
import com.example.srt_app.ml.SentenceFailure
import com.example.srt_app.ml.SentenceGenerationMode
import com.example.srt_app.ml.SentenceStatus
import com.example.srt_app.ml.SentenceTranslationConfig
import com.example.srt_app.ui.theme.SRTAppTheme
import com.example.srt_app.utils.UserSettings

private val previewEntries = listOf(
    SentenceEntry(
        id = 1L,
        gloss = "你好 认识 你 高兴",
        status = SentenceStatus.Complete,
        text = "你好，很高兴认识你。",
    ),
    SentenceEntry(
        id = 2L,
        gloss = "今天 天气 很好",
        status = SentenceStatus.Translating,
    ),
)

@Preview(name = "SRTScreen - Light", showBackground = true, showSystemUi = true)
@Preview(name = "SRTScreen - Dark", showBackground = true, showSystemUi = true, uiMode = Configuration.UI_MODE_NIGHT_YES)
@Composable
fun SRTScreenPreview() {
    SRTAppTheme {
        SRTScreen(
            translationResult = "你好，很高兴认识你。",
            onStartCamera = {},
            onNavigateToProfile = {},
            sentenceEntries = previewEntries,
            sentenceConfigured = true,
            canFinishSentence = true,
            sentenceMode = SentenceGenerationMode.Offline,
        )
    }
}

@Preview(name = "Transcript Panel - Error & Retry", showBackground = true)
@Preview(name = "Transcript Panel - Dark", showBackground = true, uiMode = Configuration.UI_MODE_NIGHT_YES)
@Composable
fun TranscriptPanelPreview() {
    SRTAppTheme {
        SentenceTranscriptPanel(
            entries = listOf(
                SentenceEntry(1L, "你好", SentenceStatus.Complete, "今天天气很好，我们一起出去走走吧。"),
                SentenceEntry(2L, "学习", SentenceStatus.Failed, failure = SentenceFailure.Timeout),
            ),
            notice = "",
            configured = true,
            textSize = "AA",
            canFinish = true,
            canClear = true,
            onFinish = {},
            onRetry = {},
            onClear = {},
            onConfigure = {},
            modifier = Modifier.padding(16.dp),
        )
    }
}

@Preview(name = "ProfileScreen - Light", showBackground = true, showSystemUi = true)
@Preview(name = "ProfileScreen - Dark", showBackground = true, showSystemUi = true, uiMode = Configuration.UI_MODE_NIGHT_YES)
@Composable
fun ProfileScreenPreview() {
    SRTAppTheme {
        ProfileScreen(
            onNavigateToTranslator = {},
            onNavigateToSettings = {},
            onNavigateToLogin = {},
            onNavigateToEditProfile = {},
            userName = "林小语",
            userRole = "Elite Interpreter",
            avatarUrl = "",
            totalTranslations = 148,
            accuracy = 0.94f,
            sentenceMode = SentenceGenerationMode.Offline,
        )
    }
}

@Preview(name = "SettingsScreen - Light", showBackground = true, showSystemUi = true)
@Preview(name = "SettingsScreen - Dark", showBackground = true, showSystemUi = true, uiMode = Configuration.UI_MODE_NIGHT_YES)
@Composable
fun SettingsScreenPreview() {
    SRTAppTheme {
        SettingsScreen(
            onBack = {},
            onNavigateToProfile = {},
            onSave = {},
            initialSettings = UserSettings(appLanguage = "zh", textSize = "AA"),
        )
    }
}

@Preview(name = "SentenceSettings - Offline Light", showBackground = true, showSystemUi = true)
@Preview(name = "SentenceSettings - Offline Dark", showBackground = true, showSystemUi = true, uiMode = Configuration.UI_MODE_NIGHT_YES)
@Composable
fun SentenceSettingsPreview() {
    SRTAppTheme {
        SentenceSettingsScreen(
            initialConfig = SentenceTranslationConfig(
                endpoint = "https://example.com/v1/chat/completions",
                model = "qwen-plus",
                apiKey = "",
            ),
            initialMode = SentenceGenerationMode.Offline,
            onBack = {},
            onSave = { _, _ -> },
        )
    }
}
