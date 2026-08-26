package com.example.srt_app.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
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
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material.icons.filled.CenterFocusStrong
import androidx.compose.material.icons.filled.HelpOutline
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Language
import androidx.compose.material.icons.filled.RestartAlt
import androidx.compose.material.icons.filled.Save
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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.srt_app.R
import com.example.srt_app.ml.DEPLOYED_OUTPUT_LANGUAGE
import com.example.srt_app.ml.DEPLOYED_SIGN_LANGUAGE
import com.example.srt_app.utils.UserSettings

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(
    onBack: () -> Unit,
    onNavigateToProfile: () -> Unit,
    onSave: (UserSettings) -> Unit,
    onReset: () -> Unit = {},
    initialSettings: UserSettings,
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

    fun currentSettings() = initialSettings.copy(
        appLanguage = appLanguage,
        signLanguageStandard = signLanguage,
        outputLanguage = outputLanguage,
        showSkeleton = showSkeleton,
        confidenceThreshold = confidenceThreshold,
        autoFocus = autoFocus,
        textSize = textSize,
        displayDuration = displayDuration,
        flashOnTranslation = false,
        vibration = vibration,
    )

    fun resetLocalSettings() {
        appLanguage = "en"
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
                    Text(
                        text = stringResource(R.string.settings_title),
                        fontWeight = FontWeight.SemiBold,
                    )
                },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Filled.ArrowBack,
                            contentDescription = stringResource(R.string.back),
                        )
                    }
                },
                actions = {
                    IconButton(onClick = { onSave(currentSettings()) }) {
                        Icon(
                            imageVector = Icons.Default.Save,
                            contentDescription = stringResource(R.string.save),
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background,
                ),
            )
        },
    ) { paddingValues ->
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
                .padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(24.dp),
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
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Text(
                                text = stringResource(R.string.confidence_threshold),
                                modifier = Modifier
                                    .weight(1f)
                                    .padding(start = 14.dp),
                            )
                            Text(
                                text = "%.0f%%".format(confidenceThreshold * 100),
                                color = MaterialTheme.colorScheme.primary,
                                fontWeight = FontWeight.SemiBold,
                            )
                        }
                        Slider(
                            value = confidenceThreshold,
                            onValueChange = { confidenceThreshold = it },
                            valueRange = 0.2f..0.9f,
                            steps = 6,
                        )
                    }
                    SettingsDivider()
                    SettingItem(
                        icon = Icons.Default.Visibility,
                        title = stringResource(R.string.show_skeleton_overlay),
                        subtitle = stringResource(R.string.show_skeleton_subtitle),
                        onClick = { showSkeleton = !showSkeleton },
                        trailing = {
                            Switch(
                                checked = showSkeleton,
                                onCheckedChange = { showSkeleton = it },
                            )
                        },
                    )
                    SettingsDivider()
                    SettingItem(
                        icon = Icons.Default.CenterFocusStrong,
                        title = stringResource(R.string.auto_focus),
                        onClick = { autoFocus = !autoFocus },
                        trailing = {
                            Switch(
                                checked = autoFocus,
                                onCheckedChange = { autoFocus = it },
                            )
                        },
                    )
                }
            }

            item {
                SettingsSection(title = stringResource(R.string.header_translation)) {
                    ChoiceSetting(
                        icon = Icons.Default.Language,
                        title = stringResource(R.string.app_language),
                        options = listOf(
                            "en" to stringResource(R.string.lang_english),
                            "zh" to stringResource(R.string.lang_chinese),
                        ),
                        selected = appLanguage,
                        onSelect = { appLanguage = it },
                    )
                    SettingsDivider()
                    ChoiceSetting(
                        icon = Icons.Default.Translate,
                        title = stringResource(R.string.sign_language_standard),
                        options = listOf(DEPLOYED_SIGN_LANGUAGE to "CSL (CSL-Daily)"),
                        selected = signLanguage,
                        onSelect = { signLanguage = it },
                    )
                    SettingsDivider()
                    ChoiceSetting(
                        icon = Icons.Default.Translate,
                        title = stringResource(R.string.output_language),
                        options = listOf(
                            DEPLOYED_OUTPUT_LANGUAGE to stringResource(R.string.lang_chinese),
                        ),
                        selected = outputLanguage,
                        onSelect = { outputLanguage = it },
                    )
                    SettingsDivider()
                    ChoiceSetting(
                        icon = Icons.Default.Info,
                        title = stringResource(R.string.text_size),
                        options = listOf("A" to "A", "AA" to "AA", "AAA" to "AAA"),
                        selected = textSize,
                        onSelect = { textSize = it },
                    )
                    SettingsDivider()
                    ChoiceSetting(
                        icon = Icons.Default.Info,
                        title = stringResource(R.string.display_duration),
                        options = listOf("3s" to "3 s", "5s" to "5 s", "8s" to "8 s"),
                        selected = displayDuration,
                        onSelect = { displayDuration = it },
                    )
                }
            }

            item {
                SettingsSection(title = stringResource(R.string.header_notifications)) {
                    SettingItem(
                        icon = Icons.Default.Vibration,
                        title = stringResource(R.string.vibration),
                        onClick = { vibration = !vibration },
                        trailing = {
                            Switch(
                                checked = vibration,
                                onCheckedChange = { vibration = it },
                            )
                        },
                    )
                }
            }

            item {
                SettingsSection(title = stringResource(R.string.header_about_help)) {
                    SettingItem(
                        icon = Icons.Default.HelpOutline,
                        title = stringResource(R.string.user_guide),
                        onClick = { showUserGuideDialog = true },
                        trailing = {
                            Icon(
                                imageVector = Icons.Default.ChevronRight,
                                contentDescription = null,
                            )
                        },
                    )
                    SettingsDivider()
                    SettingItem(
                        icon = Icons.Default.Info,
                        title = stringResource(R.string.version),
                        trailing = {
                            Text(
                                text = "1.0.0",
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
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
fun SettingsSection(
    title: String,
    content: @Composable ColumnScope.() -> Unit,
) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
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
            shape = RoundedCornerShape(16.dp),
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
    contentColor: androidx.compose.ui.graphics.Color = MaterialTheme.colorScheme.onSurface,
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
                MaterialTheme.colorScheme.onSurfaceVariant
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
            Text(text = title, color = contentColor)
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
private fun ChoiceSetting(
    icon: ImageVector,
    title: String,
    options: List<Pair<String, String>>,
    selected: String,
    onSelect: (String) -> Unit,
) {
    Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 14.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.size(22.dp),
            )
            Text(
                text = title,
                modifier = Modifier.padding(start = 14.dp),
            )
        }
        Row(
            modifier = Modifier.padding(start = 36.dp, top = 10.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            options.forEach { (value, label) ->
                FilterChip(
                    selected = selected == value,
                    onClick = { onSelect(value) },
                    label = { Text(label) },
                )
            }
        }
    }
}

@Composable
private fun SettingsDivider() {
    HorizontalDivider(
        modifier = Modifier.padding(horizontal = 16.dp),
        color = MaterialTheme.colorScheme.outlineVariant,
    )
}
