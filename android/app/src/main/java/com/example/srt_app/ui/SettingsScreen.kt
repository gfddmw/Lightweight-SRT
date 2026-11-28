package com.example.srt_app.ui

import androidx.compose.animation.animateContentSize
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
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.HelpOutline
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.CenterFocusStrong
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material.icons.filled.FormatSize
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Language
import androidx.compose.material.icons.filled.RestartAlt
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.filled.Translate
import androidx.compose.material.icons.filled.Vibration
import androidx.compose.material.icons.filled.Visibility
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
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
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.srt_app.R
import com.example.srt_app.ml.DEPLOYED_OUTPUT_LANGUAGE
import com.example.srt_app.ml.DEPLOYED_SIGN_LANGUAGE
import com.example.srt_app.ui.theme.SrtDimens
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.utils.UserSettings

@OptIn(ExperimentalMaterial3Api::class)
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
                flashOnTranslation = false,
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
        vibration = true
        onReset()
        showResetDialog = false
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text(
                            text = stringResource(R.string.settings_title),
                            fontWeight = FontWeight.SemiBold,
                        )
                        Text(
                            text = stringResource(R.string.settings_auto_saved),
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Filled.ArrowBack,
                            contentDescription = stringResource(R.string.back),
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background,
                    titleContentColor = MaterialTheme.colorScheme.onBackground,
                    navigationIconContentColor = MaterialTheme.colorScheme.onBackground,
                ),
            )
        },
    ) { paddingValues ->
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
                .padding(horizontal = SrtDimens.ScreenHorizontal),
            verticalArrangement = Arrangement.spacedBy(SrtDimens.SectionSpacing),
        ) {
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
                                modifier = Modifier.size(22.dp),
                            )
                            Text(
                                text = stringResource(R.string.confidence_threshold),
                                modifier = Modifier
                                    .weight(1f)
                                    .padding(start = 14.dp),
                                fontWeight = FontWeight.Medium,
                            )
                            Surface(
                                color = MaterialTheme.colorScheme.primaryContainer,
                                shape = SrtShapes.Pill,
                            ) {
                                Text(
                                    text = "%.0f%%".format(confidenceThreshold * 100),
                                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                                    style = MaterialTheme.typography.labelMedium,
                                    fontWeight = FontWeight.SemiBold,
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
                    SettingItem(
                        icon = Icons.Default.Language,
                        title = stringResource(R.string.app_language),
                        trailing = {
                            InfoBadge(text = stringResource(R.string.lang_simplified_chinese))
                        },
                    )
                    SettingsDivider()
                    SettingItem(
                        icon = Icons.Default.Translate,
                        title = stringResource(R.string.sign_language_standard),
                        trailing = {
                            InfoBadge(text = stringResource(R.string.std_csl))
                        },
                    )
                    SettingsDivider()
                    SettingItem(
                        icon = Icons.Default.Translate,
                        title = stringResource(R.string.output_language),
                        trailing = {
                            InfoBadge(text = stringResource(R.string.lang_chinese))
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
                }
            }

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
                }
            }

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
                        trailing = {
                            InfoBadge(text = "1.0.0")
                        },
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
            item { Spacer(modifier = Modifier.height(24.dp)) }
        }
    }

    if (showUserGuideDialog) {
        AlertDialog(
            onDismissRequest = { showUserGuideDialog = false },
            title = { Text(stringResource(R.string.user_guide_title)) },
            text = { Text(stringResource(R.string.user_guide_body)) },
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
            title = { Text(stringResource(R.string.reset_settings_title)) },
            text = { Text(stringResource(R.string.reset_settings_desc)) },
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
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        shape = SrtShapes.Pill,
    ) {
        Text(
            text = text,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            style = MaterialTheme.typography.labelMedium,
            fontWeight = FontWeight.Medium,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
        )
    }
}

@Composable
private fun TextSizeSetting(
    selected: String,
    onSelect: (String) -> Unit,
) {
    val haptic = LocalHapticFeedback.current
    val targetSp = when (selected) {
        "A" -> 20f
        "AAA" -> 28f
        else -> 24f
    }
    val animatedSp by animateFloatAsState(
        targetValue = targetSp,
        animationSpec = SrtMotion.SpatialSpring,
        label = "text-size-preview",
    )
    val previewSize = animatedSp.sp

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
                modifier = Modifier.size(22.dp),
            )
            Text(
                text = stringResource(R.string.text_size),
                fontWeight = FontWeight.Medium,
                modifier = Modifier.padding(start = 14.dp),
            )
        }
        Row(
            modifier = Modifier.padding(start = 36.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            listOf(
                "A" to stringResource(R.string.text_size_small),
                "AA" to stringResource(R.string.text_size_medium),
                "AAA" to stringResource(R.string.text_size_large),
            ).forEach { (value, label) ->
                FilterChip(
                    selected = selected == value,
                    onClick = {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        onSelect(value)
                    },
                    label = { Text(label) },
                )
            }
        }
        Surface(
            color = MaterialTheme.colorScheme.surfaceContainerLow,
            shape = RoundedCornerShape(14.dp),
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.6f)),
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 36.dp)
                .animateContentSize(animationSpec = SrtMotion.SizeSpring),
        ) {
            Box(modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
                Text(
                    text = stringResource(R.string.text_size_preview_sample),
                    fontSize = previewSize,
                    lineHeight = previewSize * 1.32f,
                    fontWeight = FontWeight.Medium,
                    color = MaterialTheme.colorScheme.onSurface,
                )
            }
        }
    }
}

@Composable
fun SettingsSection(
    title: String,
    content: @Composable ColumnScope.() -> Unit,
) {
    Column(Modifier.animateContentSize(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(
            text = title,
            modifier = Modifier.padding(horizontal = 4.dp),
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            style = MaterialTheme.typography.labelLarge,
            fontWeight = FontWeight.SemiBold,
        )
        Surface(
            modifier = Modifier.fillMaxWidth(),
            color = MaterialTheme.colorScheme.surface,
            shape = SrtShapes.Card,
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
            content = { Column(content = content) },
        )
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
            .then(if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier)
            .padding(horizontal = 16.dp, vertical = 14.dp),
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
            modifier = Modifier.size(22.dp),
        )
        Column(
            modifier = Modifier
                .weight(1f)
                .padding(horizontal = 14.dp),
        ) {
            Text(
                text = title,
                color = contentColor,
                fontWeight = FontWeight.Medium,
            )
            if (subtitle != null) {
                Text(
                    text = subtitle,
                    modifier = Modifier.padding(top = 3.dp),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    style = MaterialTheme.typography.bodySmall,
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
