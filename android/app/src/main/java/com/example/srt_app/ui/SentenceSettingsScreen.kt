package com.example.srt_app.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.CloudQueue
import androidx.compose.material.icons.filled.PhoneAndroid
import androidx.compose.material.icons.filled.Visibility
import androidx.compose.material.icons.filled.VisibilityOff
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.unit.dp
import com.example.srt_app.R
import com.example.srt_app.ml.SentenceGenerationMode
import com.example.srt_app.ml.SentenceTranslationConfig
import com.example.srt_app.ui.theme.SrtDimens
import com.example.srt_app.ui.theme.SrtShapes

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SentenceSettingsScreen(
    initialConfig: SentenceTranslationConfig,
    initialMode: SentenceGenerationMode,
    onBack: () -> Unit,
    onSave: (SentenceTranslationConfig, SentenceGenerationMode) -> Unit,
) {
    var endpoint by remember { mutableStateOf(initialConfig.endpoint) }
    var model by remember { mutableStateOf(initialConfig.model) }
    // Credentials must never enter saved-instance state, animations or previews.
    var apiKey by remember { mutableStateOf(initialConfig.apiKey) }
    var showApiKey by remember { mutableStateOf(false) }
    var saveFailed by remember { mutableStateOf(false) }
    var mode by remember { mutableStateOf(initialMode) }
    val config = SentenceTranslationConfig(endpoint.trim(), model.trim(), apiKey.trim())
    val invalid = mode == SentenceGenerationMode.Online && config.validationFailure() != null

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            TopAppBar(
                title = {
                    Text(
                        text = stringResource(R.string.sentence_settings),
                        style = MaterialTheme.typography.titleMedium,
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
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background,
                    titleContentColor = MaterialTheme.colorScheme.onBackground,
                    navigationIconContentColor = MaterialTheme.colorScheme.onBackground,
                ),
            )
        },
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .verticalScroll(rememberScrollState())
                .imePadding()
                .padding(horizontal = SrtDimens.ScreenHorizontal, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(SrtDimens.SectionSpacing),
        ) {
            val heroGradient = Brush.linearGradient(
                colors = listOf(
                    MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.72f),
                    MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.36f),
                ),
            )
            Surface(
                color = MaterialTheme.colorScheme.surface,
                shape = SrtShapes.Card,
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.18f)),
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(heroGradient)
                        .padding(20.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(16.dp),
                ) {
                    Surface(
                        color = MaterialTheme.colorScheme.surface.copy(alpha = 0.85f),
                        shape = RoundedCornerShape(18.dp),
                    ) {
                        TranslationMotion(TranslationMotion.Conversation, Modifier.size(62.dp))
                    }
                    Column(
                        modifier = Modifier.weight(1f),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Text(
                            text = stringResource(R.string.motion_settings_title),
                            style = MaterialTheme.typography.titleLarge,
                            fontWeight = FontWeight.SemiBold,
                        )
                        Text(
                            text = stringResource(R.string.motion_settings_subtitle),
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }

            Column(Modifier.selectableGroup(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text(
                    text = stringResource(R.string.motion_mode_heading),
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(start = 4.dp),
                )
                GenerationModeCard(
                    title = stringResource(R.string.sentence_mode_offline),
                    subtitle = stringResource(R.string.motion_offline_caption),
                    icon = Icons.Default.PhoneAndroid,
                    selected = mode == SentenceGenerationMode.Offline,
                ) {
                    mode = SentenceGenerationMode.Offline
                    saveFailed = false
                }
                GenerationModeCard(
                    title = stringResource(R.string.sentence_mode_online),
                    subtitle = stringResource(R.string.motion_online_caption),
                    icon = Icons.Default.CloudQueue,
                    selected = mode == SentenceGenerationMode.Online,
                ) {
                    mode = SentenceGenerationMode.Online
                    saveFailed = false
                }
            }

            Surface(
                color = MaterialTheme.colorScheme.surface,
                shape = SrtShapes.Card,
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
            ) {
                Text(
                    text = stringResource(
                        if (mode == SentenceGenerationMode.Offline) {
                            R.string.sentence_offline_description
                        } else {
                            R.string.sentence_privacy
                        },
                    ),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier
                        .padding(18.dp)
                        .animateContentSize(),
                )
            }

            AnimatedVisibility(
                visible = mode == SentenceGenerationMode.Online,
                enter = fadeIn(tween(180)) + expandVertically(tween(220)),
                exit = fadeOut(tween(100)) + shrinkVertically(tween(180)),
            ) {
                Surface(
                    color = MaterialTheme.colorScheme.surface,
                    shape = SrtShapes.Card,
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(18.dp),
                        verticalArrangement = Arrangement.spacedBy(14.dp),
                    ) {
                        OutlinedTextField(
                            value = endpoint,
                            onValueChange = { endpoint = it; saveFailed = false },
                            label = { Text(stringResource(R.string.sentence_endpoint)) },
                            modifier = Modifier.fillMaxWidth(),
                            singleLine = true,
                            shape = SrtShapes.Input,
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
                            supportingText = { Text(stringResource(R.string.sentence_endpoint_hint)) },
                        )
                        OutlinedTextField(
                            value = model,
                            onValueChange = { model = it; saveFailed = false },
                            label = { Text(stringResource(R.string.sentence_model)) },
                            modifier = Modifier.fillMaxWidth(),
                            singleLine = true,
                            shape = SrtShapes.Input,
                        )
                        OutlinedTextField(
                            value = apiKey,
                            onValueChange = { apiKey = it; saveFailed = false },
                            label = { Text(stringResource(R.string.sentence_api_key)) },
                            modifier = Modifier.fillMaxWidth(),
                            singleLine = true,
                            shape = SrtShapes.Input,
                            visualTransformation = if (showApiKey) {
                                VisualTransformation.None
                            } else {
                                PasswordVisualTransformation()
                            },
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
                            trailingIcon = {
                                IconButton(onClick = { showApiKey = !showApiKey }) {
                                    Icon(
                                        imageVector = if (showApiKey) Icons.Default.VisibilityOff else Icons.Default.Visibility,
                                        contentDescription = stringResource(
                                            if (showApiKey) R.string.hide_api_key else R.string.show_api_key,
                                        ),
                                    )
                                }
                            },
                            supportingText = { Text(stringResource(R.string.sentence_api_key_hint)) },
                        )
                        Text(
                            text = stringResource(R.string.sentence_provider_hint),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }

            AnimatedVisibility(visible = invalid || saveFailed) {
                Surface(
                    color = MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.7f),
                    shape = SrtShapes.Item,
                ) {
                    Text(
                        text = stringResource(
                            if (invalid) R.string.sentence_invalid_config else R.string.sentence_save_failed,
                        ),
                        color = MaterialTheme.colorScheme.onErrorContainer,
                        style = MaterialTheme.typography.bodyMedium,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 14.dp, vertical = 10.dp),
                    )
                }
            }

            val saveInteraction = remember { MutableInteractionSource() }
            val saveHaptic = LocalHapticFeedback.current
            Button(
                onClick = {
                    saveHaptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    runCatching { onSave(config, mode) }.onFailure { saveFailed = true }
                },
                enabled = !invalid,
                interactionSource = saveInteraction,
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = SrtDimens.ButtonHeight)
                    .pressBounce(saveInteraction),
                shape = SrtShapes.Button,
            ) {
                Text(stringResource(R.string.save), fontWeight = FontWeight.SemiBold)
            }
            Spacer(Modifier.height(10.dp))
        }
    }
}

@Composable
private fun GenerationModeCard(
    title: String,
    subtitle: String,
    icon: ImageVector,
    selected: Boolean,
    onClick: () -> Unit,
) {
    val haptic = LocalHapticFeedback.current
    val background by animateColorAsState(
        targetValue = if (selected) {
            MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.62f)
        } else {
            MaterialTheme.colorScheme.surface
        },
        animationSpec = tween(220),
        label = "generation-mode",
    )
    val cardScale by animateFloatAsState(
        targetValue = if (selected) 1.014f else 1f,
        animationSpec = SrtMotion.SnappySpring,
        label = "generation-mode-scale",
    )
    Surface(
        color = background,
        shape = SrtShapes.Card,
        border = BorderStroke(
            width = if (selected) 1.6.dp else 1.dp,
            color = if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant,
        ),
        modifier = Modifier
            .fillMaxWidth()
            .graphicsLayer {
                scaleX = cardScale
                scaleY = cardScale
            }
            .clip(SrtShapes.Card)
            .selectable(
                selected = selected,
                role = Role.RadioButton,
                onClick = {
                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    onClick()
                },
            ),
    ) {
        Row(
            modifier = Modifier.padding(18.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Surface(
                color = if (selected) {
                    MaterialTheme.colorScheme.primary.copy(alpha = 0.16f)
                } else {
                    MaterialTheme.colorScheme.surfaceContainerHigh
                },
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.size(40.dp),
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(
                        imageVector = icon,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(22.dp),
                    )
                }
            }
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                Text(title, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
                Text(subtitle, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            AnimatedVisibility(
                visible = selected,
                enter = scaleIn(animationSpec = SrtMotion.SnappySpring, initialScale = 0.5f) + fadeIn(tween(140)),
                exit = scaleOut(targetScale = 0.6f) + fadeOut(tween(100)),
            ) {
                Icon(
                    imageVector = Icons.Default.CheckCircle,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(22.dp),
                )
            }
        }
    }
}
