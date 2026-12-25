package com.example.srt_app.ui

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.HelpOutline
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.CenterFocusStrong
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material.icons.filled.FlashOn
import androidx.compose.material.icons.filled.FormatSize
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Language
import androidx.compose.material.icons.filled.RestartAlt
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.filled.Timer
import androidx.compose.material.icons.filled.Translate
import androidx.compose.material.icons.filled.Vibration
import androidx.compose.material.icons.filled.Visibility
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.srt_app.BuildConfig
import com.example.srt_app.R
import com.example.srt_app.ml.DEPLOYED_OUTPUT_LANGUAGE
import com.example.srt_app.ml.DEPLOYED_SIGN_LANGUAGE
import com.example.srt_app.ui.components.SrtCard
import com.example.srt_app.ui.components.SrtSegmentedControl
import com.example.srt_app.ui.components.SrtTopBar
import com.example.srt_app.ui.theme.SrtDimens
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.ui.theme.SrtTheme
import com.example.srt_app.ui.theme.SrtTypography
import com.example.srt_app.utils.UserSettings

@Composable
fun SettingsScreen(
    onBack: () -> Unit,
    onNavigateToProfile: () -> Unit,
    onSave: (UserSettings) -> Unit,
    onReset: () -> Unit = {},
    initialSettings: UserSettings,
    onConfigureSentences: () -> Unit = {},
) {
    var appLanguage by remember { mutableStateOf(initialSettings.appLanguage) }
    var signLanguage by remember { mutableStateOf(initialSettings.signLanguageStandard) }
    var outputLanguage by remember { mutableStateOf(initialSettings.outputLanguage) }
    var showSkeleton by remember { mutableStateOf(initialSettings.showSkeleton) }
    var confidenceThreshold by remember { mutableFloatStateOf(initialSettings.confidenceThreshold) }
    var autoFocus by remember { mutableStateOf(initialSettings.autoFocus) }
    var textSize by remember { mutableStateOf(initialSettings.textSize) }
    var displayDuration by remember { mutableStateOf(initialSettings.displayDuration) }
    var flashOnTranslation by remember { mutableStateOf(initialSettings.flashOnTranslation) }
    var vibration by remember { mutableStateOf(initialSettings.vibration) }
    var showUserGuideDialog by remember { mutableStateOf(false) }
    var showResetDialog by remember { mutableStateOf(false) }

    LaunchedEffect(initialSettings) {
        appLanguage = initialSettings.appLanguage
        signLanguage = initialSettings.signLanguageStandard
        outputLanguage = initialSettings.outputLanguage
        showSkeleton = initialSettings.showSkeleton
        confidenceThreshold = initialSettings.confidenceThreshold
        autoFocus = initialSettings.autoFocus
        textSize = initialSettings.textSize
        displayDuration = initialSettings.displayDuration
        flashOnTranslation = initialSettings.flashOnTranslation
        vibration = initialSettings.vibration
    }

    fun persistSettings(
        nextAppLanguage: String = appLanguage,
        nextSignLanguage: String = signLanguage,
        nextOutputLanguage: String = outputLanguage,
        nextShowSkeleton: Boolean = showSkeleton,
        nextConfidenceThreshold: Float = confidenceThreshold,
        nextAutoFocus: Boolean = autoFocus,
        nextTextSize: String = textSize,
        nextDisplayDuration: String = displayDuration,
        nextFlashOnTranslation: Boolean = flashOnTranslation,
        nextVibration: Boolean = vibration,
    ) {
        onSave(
            initialSettings.copy(
                appLanguage = nextAppLanguage,
                signLanguageStandard = nextSignLanguage,
                outputLanguage = nextOutputLanguage,
                showSkeleton = nextShowSkeleton,
                confidenceThreshold = nextConfidenceThreshold,
                autoFocus = nextAutoFocus,
                textSize = nextTextSize,
                displayDuration = nextDisplayDuration,
                flashOnTranslation = nextFlashOnTranslation,
                vibration = nextVibration,
            ),
        )
    }

    fun resetLocalSettings() {
        appLanguage = "zh"
        signLanguage = DEPLOYED_SIGN_LANGUAGE
        outputLanguage = DEPLOYED_OUTPUT_LANGUAGE
        showSkeleton = true
        confidenceThreshold = 0.5f
        autoFocus = true
        textSize = "AA"
        displayDuration = "5s"
        flashOnTranslation = false
        vibration = true
        onReset()
        showResetDialog = false
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            SrtTopBar(
                title = stringResource(R.string.settings_title),
                subtitle = stringResource(R.string.settings_auto_saved),
                onBack = onBack,
            )
        },
    ) { paddingValues ->
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
                .navigationBarsPadding()
                .padding(horizontal = SrtDimens.ScreenHorizontal),
            verticalArrangement = Arrangement.spacedBy(SrtDimens.SectionSpacing),
        ) {
            // 1. Translation & Typography
            item {
                SettingsSection(title = stringResource(R.string.header_translation)) {
                    SettingItem(
                        icon = Icons.Default.AutoAwesome,
                        title = stringResource(R.string.sentence_settings),
                        subtitle = stringResource(R.string.sentence_settings_hint),
                        onClick = onConfigureSentences,
                        trailing = {
                            Icon(
                                imageVector = Icons.Default.ChevronRight,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        },
                    )
                    SettingsDivider()
                    TextSizeSetting(
                        selected = textSize,
                        onSelect = {
                            textSize = it
                            persistSettings(nextTextSize = it)
                        },
                    )
                    SettingsDivider()
                    LiveGlossDurationSetting(
                        selected = displayDuration,
                        onSelect = {
                            displayDuration = it
                            persistSettings(nextDisplayDuration = it)
                        },
                    )
                    SettingsDivider()
                    SettingItem(
                        icon = Icons.Default.Translate,
                        title = stringResource(R.string.sign_language_standard),
                        trailing = { InfoBadge(text = stringResource(R.string.std_csl)) },
                    )
                    SettingsDivider()
                    SettingItem(
                        icon = Icons.Default.Translate,
                        title = stringResource(R.string.output_language),
                        trailing = { InfoBadge(text = stringResource(R.string.lang_chinese)) },
                    )
                }
            }

            // 2. Camera & Tracking
            item {
                SettingsSection(title = stringResource(R.string.header_camera_tracking)) {
                    Column(modifier = Modifier.padding(16.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Icon(
                                imageVector = Icons.Default.Speed,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(21.dp),
                            )
                            Text(
                                text = stringResource(R.string.confidence_threshold),
                                style = SrtTypography.BodyMd,
                                fontWeight = FontWeight.Medium,
                                modifier = Modifier
                                    .weight(1f)
                                    .padding(start = 14.dp),
                            )
                            Surface(
                                color = MaterialTheme.colorScheme.primaryContainer,
                                shape = SrtShapes.Pill,
                            ) {
                                Text(
                                    text = "%.0f%%".format(confidenceThreshold * 100),
                                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                                    style = SrtTypography.LabelSm,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                                )
                            }
                        }
                        Slider(
                            value = confidenceThreshold,
                            onValueChange = { confidenceThreshold = it },
                            onValueChangeFinished = { persistSettings(nextConfidenceThreshold = confidenceThreshold) },
                            valueRange = 0.2f..0.9f,
                            steps = 6,
                            colors = SliderDefaults.colors(
                                activeTrackColor = MaterialTheme.colorScheme.primary,
                                thumbColor = MaterialTheme.colorScheme.primary,
                                inactiveTrackColor = SrtTheme.colors.paperSubtle,
                            ),
                            modifier = Modifier.padding(top = 6.dp),
                        )
                    }
                    SettingsDivider()
                    SettingItem(
                        icon = Icons.Default.Visibility,
                        title = stringResource(R.string.show_skeleton_overlay),
                        subtitle = stringResource(R.string.show_skeleton_subtitle),
                        onClick = {
                            val next = !showSkeleton
                            showSkeleton = next
                            persistSettings(nextShowSkeleton = next)
                        },
                        trailing = {
                            Switch(
                                checked = showSkeleton,
                                onCheckedChange = {
                                    showSkeleton = it
                                    persistSettings(nextShowSkeleton = it)
                                },
                            )
                        },
                    )
                    SettingsDivider()
                    SettingItem(
                        icon = Icons.Default.CenterFocusStrong,
                        title = stringResource(R.string.auto_focus),
                        onClick = {
                            val next = !autoFocus
                            autoFocus = next
                            persistSettings(nextAutoFocus = next)
                        },
                        trailing = {
                            Switch(
                                checked = autoFocus,
                                onCheckedChange = {
                                    autoFocus = it
                                    persistSettings(nextAutoFocus = it)
                                },
                            )
                        },
                    )
                }
            }

            // 3. Feedback & Language (full SettingsManager coverage)
            item {
                SettingsSection(title = stringResource(R.string.header_notifications)) {
                    SettingItem(
                        icon = Icons.Default.Vibration,
                        title = stringResource(R.string.vibration),
                        onClick = {
                            val next = !vibration
                            vibration = next
                            persistSettings(nextVibration = next)
                        },
                        trailing = {
                            Switch(
                                checked = vibration,
                                onCheckedChange = {
                                    vibration = it
                                    persistSettings(nextVibration = it)
                                },
                            )
                        },
                    )
                    SettingsDivider()
                    SettingItem(
                        icon = Icons.Default.FlashOn,
                        title = stringResource(R.string.flash_on_translation),
                        subtitle = stringResource(R.string.flash_on_translation_subtitle),
                        onClick = {
                            val next = !flashOnTranslation
                            flashOnTranslation = next
                            persistSettings(nextFlashOnTranslation = next)
                        },
                        trailing = {
                            Switch(
                                checked = flashOnTranslation,
                                onCheckedChange = {
                                    flashOnTranslation = it
                                    persistSettings(nextFlashOnTranslation = it)
                                },
                            )
                        },
                    )
                    SettingsDivider()
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 14.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(
                                imageVector = Icons.Default.Language,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(21.dp),
                            )
                            Text(
                                text = stringResource(R.string.app_language),
                                style = SrtTypography.BodyMd,
                                fontWeight = FontWeight.Medium,
                                modifier = Modifier.padding(start = 14.dp),
                            )
                        }
                        SrtSegmentedControl(
                            options = listOf(
                                "zh" to stringResource(R.string.lang_simplified_chinese),
                                "en" to stringResource(R.string.lang_english),
                            ),
                            selected = if (appLanguage.equals("en", ignoreCase = true)) "en" else "zh",
                            onSelect = {
                                appLanguage = it
                                persistSettings(nextAppLanguage = it)
                            },
                        )
                    }
                }
            }

            // 4. Help & Reset
            item {
                SettingsSection(title = stringResource(R.string.header_about_help)) {
                    SettingItem(
                        icon = Icons.AutoMirrored.Filled.HelpOutline,
                        title = stringResource(R.string.user_guide),
                        onClick = { showUserGuideDialog = true },
                        trailing = {
                            Icon(
                                imageVector = Icons.Default.ChevronRight,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        },
                    )
                    SettingsDivider()
                    SettingItem(
                        icon = Icons.Default.Info,
                        title = stringResource(R.string.version),
                        trailing = { InfoBadge(text = BuildConfig.VERSION_NAME) },
                    )
                    SettingsDivider()
                    SettingItem(
                        icon = Icons.Default.RestartAlt,
                        title = stringResource(R.string.reset_settings),
                        onClick = { showResetDialog = true },
                        contentColor = MaterialTheme.colorScheme.error,
                    )
                }
            }
            item { Spacer(modifier = Modifier.height(20.dp)) }
        }
    }

    if (showUserGuideDialog) {
        AlertDialog(
            onDismissRequest = { showUserGuideDialog = false },
            title = { Text(stringResource(R.string.user_guide_title), style = SrtTypography.TitleMd) },
            text = { Text(stringResource(R.string.user_guide_body), style = SrtTypography.BodyMd) },
            confirmButton = {
                TextButton(onClick = { showUserGuideDialog = false }) {
                    Text(stringResource(R.string.ok))
                }
            },
        )
    }

    if (showResetDialog) {
        AlertDialog(
            onDismissRequest = { showResetDialog = false },
            title = { Text(stringResource(R.string.reset_settings_title), style = SrtTypography.TitleMd) },
            text = { Text(stringResource(R.string.reset_settings_desc), style = SrtTypography.BodyMd) },
            confirmButton = {
                TextButton(onClick = { resetLocalSettings() }) {
                    Text(
                        text = stringResource(R.string.reset),
                        color = MaterialTheme.colorScheme.error,
                        fontWeight = FontWeight.SemiBold,
                    )
                }
            },
            dismissButton = {
                TextButton(onClick = { showResetDialog = false }) {
                    Text(stringResource(R.string.cancel))
                }
            },
        )
    }
}

@Composable
private fun InfoBadge(text: String) {
    Surface(
        color = SrtTheme.colors.paperSubtle,
        shape = SrtShapes.Pill,
    ) {
        Text(
            text = text,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            style = SrtTypography.LabelSm,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
        )
    }
}

@Composable
private fun TextSizeSetting(
    selected: String,
    onSelect: (String) -> Unit,
) {
    val extended = SrtTheme.colors
    // Render preview glyphs once at the largest crisp size (26sp) and scale smoothly in graphicsLayer
    // so switching A / AA / AAA avoids per-frame glyph rasterization and LazyColumn layout jitter.
    val baseSp = 26f
    val targetScale = when (selected) {
        "A" -> 18f / baseSp
        "AAA" -> 1f
        else -> 22f / baseSp
    }
    val scaleState = animateFloatAsState(
        targetValue = targetScale,
        animationSpec = SrtMotion.SpatialSpring,
        label = "text-size-preview-scale",
    )

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 14.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(
                imageVector = Icons.Default.FormatSize,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier.size(21.dp),
            )
            Text(
                text = stringResource(R.string.text_size),
                style = SrtTypography.BodyMd,
                fontWeight = FontWeight.Medium,
                modifier = Modifier.padding(start = 14.dp),
            )
        }
        SrtSegmentedControl(
            options = listOf(
                "A" to stringResource(R.string.text_size_small),
                "AA" to stringResource(R.string.text_size_medium),
                "AAA" to stringResource(R.string.text_size_large),
            ),
            selected = selected,
            onSelect = onSelect,
        )
        Surface(
            color = extended.paperStage,
            shape = SrtShapes.Md,
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 60.dp),
        ) {
            Box(
                modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                contentAlignment = Alignment.CenterStart,
            ) {
                Text(
                    text = stringResource(R.string.text_size_preview_sample),
                    fontSize = baseSp.sp,
                    lineHeight = (baseSp * 1.38f).sp,
                    fontWeight = FontWeight.SemiBold,
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    softWrap = false,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.graphicsLayer {
                        val s = scaleState.value
                        scaleX = s
                        scaleY = s
                        transformOrigin = TransformOrigin(0f, 0.5f)
                    },
                )
            }
        }
    }
}

@Composable
private fun LiveGlossDurationSetting(
    selected: String,
    onSelect: (String) -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 14.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(verticalAlignment = Alignment.Top) {
            Icon(
                imageVector = Icons.Default.Timer,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier
                    .padding(top = 2.dp)
                    .size(21.dp),
            )
            Column(
                modifier = Modifier.padding(start = 14.dp),
                verticalArrangement = Arrangement.spacedBy(2.dp),
            ) {
                Text(
                    text = stringResource(R.string.live_gloss_duration),
                    style = SrtTypography.BodyMd,
                    fontWeight = FontWeight.Medium,
                )
                Text(
                    text = stringResource(R.string.live_gloss_duration_subtitle),
                    style = SrtTypography.BodySm,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
        SrtSegmentedControl(
            options = listOf(
                "3s" to stringResource(R.string.duration_3s),
                "5s" to stringResource(R.string.duration_5s),
                "10s" to stringResource(R.string.duration_10s),
                "always" to stringResource(R.string.duration_always),
            ),
            selected = selected,
            onSelect = onSelect,
        )
    }
}

@Composable
fun SettingsSection(
    title: String,
    content: @Composable ColumnScope.() -> Unit,
) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(
            text = title,
            modifier = Modifier.padding(horizontal = 2.dp),
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            style = SrtTypography.LabelSm,
        )
        SrtCard(content = content)
    }
}

@Composable
fun SettingItem(
    icon: ImageVector,
    title: String,
    subtitle: String? = null,
    onClick: (() -> Unit)? = null,
    trailing: (@Composable () -> Unit)? = null,
    contentColor: Color = MaterialTheme.colorScheme.onSurface,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = SrtDimens.MinTouchTarget)
            .then(if (onClick != null) Modifier.clickable(role = Role.Button, onClick = onClick) else Modifier)
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(
            imageVector = icon,
            contentDescription = null,
            tint = if (contentColor == MaterialTheme.colorScheme.onSurface) {
                MaterialTheme.colorScheme.primary
            } else {
                contentColor
            },
            modifier = Modifier.size(21.dp),
        )
        Column(
            modifier = Modifier
                .weight(1f)
                .padding(horizontal = 14.dp),
        ) {
            Text(
                text = title,
                style = SrtTypography.BodyMd,
                color = contentColor,
                fontWeight = FontWeight.Medium,
            )
            if (subtitle != null) {
                Text(
                    text = subtitle,
                    modifier = Modifier.padding(top = 2.dp),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    style = SrtTypography.BodySm,
                )
            }
        }
        trailing?.invoke()
    }
}

@Composable
private fun SettingsDivider() {
    HorizontalDivider(
        modifier = Modifier.padding(horizontal = 16.dp),
        color = MaterialTheme.colorScheme.outlineVariant,
    )
}
