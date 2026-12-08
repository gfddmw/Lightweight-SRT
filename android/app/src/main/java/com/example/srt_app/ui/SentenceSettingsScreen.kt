package com.example.srt_app.ui

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.SizeTransform
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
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
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.CloudQueue
import androidx.compose.material.icons.filled.PhoneAndroid
import androidx.compose.material.icons.filled.Visibility
import androidx.compose.material.icons.filled.VisibilityOff
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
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
import com.example.srt_app.ui.components.SrtCard
import com.example.srt_app.ui.components.SrtTopBar
import com.example.srt_app.ui.theme.SrtDimens
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.ui.theme.SrtTheme
import com.example.srt_app.ui.theme.SrtTypography

@Composable
fun SentenceSettingsScreen(
    initialConfig: SentenceTranslationConfig,
    initialMode: SentenceGenerationMode,
    onBack: () -> Unit,
    onSave: (SentenceTranslationConfig, SentenceGenerationMode) -> Unit,
) {
    var endpoint by rememberSaveable { mutableStateOf(initialConfig.endpoint) }
    var model by rememberSaveable { mutableStateOf(initialConfig.model) }
    // Credentials must never enter saved-instance state, animations or previews.
    var apiKey by remember { mutableStateOf(initialConfig.apiKey) }
    var showApiKey by remember { mutableStateOf(false) }
    var saveFailed by remember { mutableStateOf(false) }
    var mode by rememberSaveable { mutableStateOf(initialMode) }

    val config = SentenceTranslationConfig(endpoint.trim(), model.trim(), apiKey.trim())
    val invalid = mode == SentenceGenerationMode.Online && config.validationFailure() != null
    val extended = SrtTheme.colors

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            SrtTopBar(
                title = stringResource(R.string.sentence_settings),
                subtitle = stringResource(R.string.motion_settings_subtitle),
                onBack = onBack,
            )
        },
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .verticalScroll(rememberScrollState())
                .imePadding()
                .navigationBarsPadding()
                .padding(horizontal = SrtDimens.ScreenHorizontal, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(SrtDimens.Lg),
        ) {
            // Mode selector group (preserves unsaved fields when toggling Offline <-> Online)
            Column(Modifier.selectableGroup(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text(
                    text = stringResource(R.string.motion_mode_heading),
                    style = SrtTypography.LabelSm,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(start = 2.dp),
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

            // Editorial privacy / offline explanation note with clean crossfade + spring size transform
            val reducedMotion = rememberReducedMotion()
            SrtCard(containerColor = extended.paperElevated) {
                AnimatedContent(
                    targetState = mode,
                    transitionSpec = {
                        if (reducedMotion) {
                            (fadeIn(tween(0)) togetherWith fadeOut(tween(0)))
                                .using(SizeTransform(clip = false) { _, _ -> tween(0) })
                        } else {
                            fadeIn(tween(180, easing = SrtMotion.EmphasizedDecelerateEasing)) togetherWith
                                fadeOut(tween(110, easing = SrtMotion.EmphasizedAccelerateEasing)) using
                                SizeTransform(clip = false) { _, _ -> SrtMotion.SizeSpring }
                        }
                    },
                    label = "mode-explanation",
                ) { activeMode ->
                    Text(
                        text = stringResource(
                            if (activeMode == SentenceGenerationMode.Offline) {
                                R.string.sentence_offline_description
                            } else {
                                R.string.sentence_privacy
                            },
                        ),
                        style = SrtTypography.BodySm,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(16.dp),
                    )
                }
            }

            AnimatedVisibility(
                visible = mode == SentenceGenerationMode.Online,
                enter = if (reducedMotion) {
                    EnterTransition.None
                } else {
                    fadeIn(tween(180, easing = SrtMotion.EmphasizedDecelerateEasing)) +
                        expandVertically(tween(220, easing = SrtMotion.EmphasizedDecelerateEasing))
                },
                exit = if (reducedMotion) {
                    ExitTransition.None
                } else {
                    fadeOut(tween(110, easing = SrtMotion.EmphasizedAccelerateEasing)) +
                        shrinkVertically(tween(180, easing = SrtMotion.EmphasizedAccelerateEasing))
                },
            ) {
                SrtCard(containerColor = extended.paperElevated) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(16.dp),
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
                            style = SrtTypography.BodySm,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }

            AnimatedVisibility(
                visible = invalid || saveFailed,
                enter = if (reducedMotion) {
                    EnterTransition.None
                } else {
                    fadeIn(tween(160, easing = SrtMotion.EmphasizedDecelerateEasing)) +
                        expandVertically(tween(190, easing = SrtMotion.EmphasizedDecelerateEasing))
                },
                exit = if (reducedMotion) {
                    ExitTransition.None
                } else {
                    fadeOut(tween(120, easing = SrtMotion.EmphasizedAccelerateEasing)) +
                        shrinkVertically(tween(160, easing = SrtMotion.EmphasizedAccelerateEasing))
                },
            ) {
                Surface(
                    color = MaterialTheme.colorScheme.errorContainer,
                    shape = SrtShapes.Md,
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.error.copy(alpha = 0.25f)),
                ) {
                    Text(
                        text = stringResource(
                            if (invalid) R.string.sentence_invalid_config else R.string.sentence_save_failed,
                        ),
                        color = MaterialTheme.colorScheme.onErrorContainer,
                        style = SrtTypography.BodySm,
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
                elevation = ButtonDefaults.buttonElevation(0.dp, 0.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = SrtDimens.MinTouchTarget)
                    .pressBounce(saveInteraction),
                shape = SrtShapes.Button,
            ) {
                Text(
                    text = stringResource(R.string.save),
                    style = SrtTypography.LabelMd,
                    fontWeight = FontWeight.SemiBold,
                )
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
    val extended = SrtTheme.colors
    val background by animateColorAsState(
        targetValue = if (selected) {
            MaterialTheme.colorScheme.primaryContainer.copy(alpha = if (extended.isDark) 0.55f else 0.72f)
        } else {
            extended.paperElevated
        },
        animationSpec = tween(200),
        label = "generation-mode",
    )

    val borderColor by animateColorAsState(
        targetValue = if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant,
        animationSpec = tween(180, easing = SrtMotion.StandardEasing),
        label = "generation-mode-border",
    )

    Surface(
        color = background,
        shape = SrtShapes.Card,
        border = BorderStroke(
            width = if (selected) 1.5.dp else 1.dp,
            color = borderColor,
        ),
        modifier = Modifier
            .fillMaxWidth()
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
            modifier = Modifier.padding(16.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Surface(
                color = if (selected) {
                    MaterialTheme.colorScheme.primary.copy(alpha = 0.16f)
                } else {
                    extended.paperSubtle
                },
                shape = SrtShapes.Md,
                modifier = Modifier.size(40.dp),
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(
                        imageVector = icon,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(21.dp),
                    )
                }
            }
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                Text(
                    text = title,
                    style = SrtTypography.TitleMd,
                    color = MaterialTheme.colorScheme.onSurface,
                )
                Text(
                    text = subtitle,
                    style = SrtTypography.BodySm,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            AnimatedVisibility(
                visible = selected,
                enter = scaleIn(animationSpec = SrtMotion.SnappySpring, initialScale = 0.6f) + fadeIn(tween(140)),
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
