package com.example.srt_app.ui.components

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.KeyboardReturn
import androidx.compose.material.icons.filled.Check
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.State
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import coil.compose.AsyncImage
import com.example.srt_app.R
import com.example.srt_app.ui.SrtMotion
import com.example.srt_app.ui.horizontalShake
import com.example.srt_app.ui.oneShotOpticalGlint
import com.example.srt_app.ui.pressBounce
import com.example.srt_app.ui.rememberPulseState
import com.example.srt_app.ui.rememberReducedMotion
import com.example.srt_app.ui.shutterPress
import com.example.srt_app.ui.theme.CameraPillBg
import com.example.srt_app.ui.theme.CameraPillBorder
import com.example.srt_app.ui.theme.SrtDimens
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.ui.theme.SrtTheme
import com.example.srt_app.ui.theme.SrtTypography
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collectLatest

/**
 * Editorial warm-paper top bar with 48dp minimum touch targets.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SrtTopBar(
    title: String,
    subtitle: String? = null,
    onBack: (() -> Unit)? = null,
    actions: @Composable RowScope.() -> Unit = {},
) {
    TopAppBar(
        title = {
            Column {
                Text(
                    text = title,
                    style = SrtTypography.TitleMd,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                if (!subtitle.isNullOrBlank()) {
                    Text(
                        text = subtitle,
                        style = SrtTypography.LabelSm,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
        },
        navigationIcon = {
            if (onBack != null) {
                IconButton(
                    onClick = onBack,
                    modifier = Modifier.defaultMinSize(minWidth = SrtDimens.MinTouchTarget, minHeight = SrtDimens.MinTouchTarget),
                ) {
                    Icon(
                        imageVector = Icons.AutoMirrored.Filled.ArrowBack,
                        contentDescription = stringResource(R.string.back),
                    )
                }
            }
        },
        actions = actions,
        colors = TopAppBarDefaults.topAppBarColors(
            containerColor = MaterialTheme.colorScheme.background,
            titleContentColor = MaterialTheme.colorScheme.onBackground,
            navigationIconContentColor = MaterialTheme.colorScheme.onBackground,
            actionIconContentColor = MaterialTheme.colorScheme.onBackground,
        ),
    )
}

/**
 * Editorial paper card: solid elevated paper, crisp 1dp hairline outline, zero heavy drop shadows.
 */
@Composable
fun SrtCard(
    modifier: Modifier = Modifier,
    containerColor: Color = SrtTheme.colors.paperElevated,
    borderColor: Color = MaterialTheme.colorScheme.outlineVariant,
    borderWidth: Dp = 1.dp,
    content: @Composable ColumnScope.() -> Unit,
) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        color = containerColor,
        shape = SrtShapes.Card,
        border = BorderStroke(borderWidth, borderColor),
    ) {
        Column(content = content)
    }
}

/**
 * Tactile physical shutter primary CTA ("完成这句").
 * - Uses return/commit glyph (not a static checkmark), morphing briefly to checkmark on commit.
 * - Embeds a 2dp bottom readiness hairline mapped to [readinessProgress] (bufferedFrames / 32f).
 * - Fires a single one-shot optical glint when crossing ready; never loops idly.
 */
@Composable
fun SrtShutterButton(
    text: String,
    enabled: Boolean,
    readinessProgress: Float,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    compact: Boolean = false,
    readinessProgressState: State<Float>? = null,
) {
    val haptic = LocalHapticFeedback.current
    val reducedMotion = rememberReducedMotion()
    val interactionSource = remember { MutableInteractionSource() }
    var commitTick by remember { mutableIntStateOf(0) }
    var showCommitCheck by remember { mutableStateOf(false) }
    var readyGlintTick by remember { mutableIntStateOf(0) }
    var wasReady by remember { mutableStateOf(false) }

    LaunchedEffect(enabled) {
        if (enabled && !wasReady) {
            readyGlintTick += 1
        }
        wasReady = enabled
    }

    LaunchedEffect(commitTick) {
        if (commitTick > 0) {
            showCommitCheck = true
            delay(460)
            showCommitCheck = false
        }
    }

    // Drive the 2dp readiness hairline strictly inside a coroutine + drawBehind so
    // 15–24Hz buffered-frame updates never recompose SrtShutterButton or its ancestors.
    val readinessAnim = remember { Animatable(if (enabled) 1f else readinessProgress.coerceIn(0f, 1f)) }
    if (readinessProgressState != null) {
        LaunchedEffect(readinessProgressState, enabled, reducedMotion) {
            snapshotFlow {
                if (enabled) 1f else readinessProgressState.value.coerceIn(0f, 1f)
            }.collectLatest { target ->
                if (reducedMotion || target == 0f) {
                    readinessAnim.snapTo(target)
                } else {
                    readinessAnim.animateTo(target, tween(140, easing = SrtMotion.StandardEasing))
                }
            }
        }
    } else {
        LaunchedEffect(enabled, readinessProgress, reducedMotion) {
            val target = if (enabled) 1f else readinessProgress.coerceIn(0f, 1f)
            if (reducedMotion || target == 0f) {
                readinessAnim.snapTo(target)
            } else {
                readinessAnim.animateTo(target, tween(140, easing = SrtMotion.StandardEasing))
            }
        }
    }

    val containerColor by animateColorAsState(
        targetValue = if (enabled) MaterialTheme.colorScheme.primary else SrtTheme.colors.paperSubtle,
        animationSpec = tween(180, easing = SrtMotion.StandardEasing),
        label = "shutter-bg",
    )
    val contentColor by animateColorAsState(
        targetValue = if (enabled) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.72f),
        animationSpec = tween(180, easing = SrtMotion.StandardEasing),
        label = "shutter-fg",
    )
    val hairlineColor = if (enabled) {
        MaterialTheme.colorScheme.onPrimary.copy(alpha = 0.55f)
    } else {
        MaterialTheme.colorScheme.primary.copy(alpha = 0.65f)
    }

    Button(
        onClick = {
            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
            commitTick += 1
            onClick()
        },
        enabled = enabled,
        interactionSource = interactionSource,
        shape = SrtShapes.Button,
        elevation = ButtonDefaults.buttonElevation(
            defaultElevation = 0.dp,
            pressedElevation = 0.dp,
            disabledElevation = 0.dp,
        ),
        colors = ButtonDefaults.buttonColors(
            containerColor = containerColor,
            contentColor = contentColor,
            disabledContainerColor = containerColor,
            disabledContentColor = contentColor,
        ),
        contentPadding = PaddingValues(horizontal = if (compact) 12.dp else 16.dp, vertical = 10.dp),
        modifier = modifier
            .heightIn(min = SrtDimens.MinTouchTarget)
            .shutterPress(interactionSource, enabled = enabled)
            .clip(SrtShapes.Button)
            .oneShotOpticalGlint(triggerKey = readyGlintTick + commitTick)
            .drawWithContent {
                drawContent()
                val animatedReadiness = readinessAnim.value
                if (animatedReadiness > 0.01f) {
                    val barHeight = 2.dp.toPx()
                    drawRect(
                        color = hairlineColor,
                        topLeft = Offset(0f, size.height - barHeight),
                        size = Size(size.width * animatedReadiness, barHeight),
                    )
                }
            },
    ) {
        if (!compact) {
            AnimatedContent(
                targetState = showCommitCheck,
                transitionSpec = {
                    (fadeIn(tween(120)) + scaleIn(initialScale = 0.75f, animationSpec = SrtMotion.SnappySpring)) togetherWith
                        fadeOut(tween(90))
                },
                label = "shutter-icon",
            ) { committed ->
                Icon(
                    imageVector = if (committed) Icons.Default.Check else Icons.AutoMirrored.Filled.KeyboardReturn,
                    contentDescription = null,
                    modifier = Modifier.size(18.dp),
                )
            }
            Spacer(Modifier.width(7.dp))
        }
        Text(
            text = text,
            style = SrtTypography.LabelMd,
            fontWeight = FontWeight.SemiBold,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

/**
 * Ghost dock action button: guaranteed 48x48dp hit target, clean surface with active/danger highlights.
 */
@Composable
fun SrtGhostDockButton(
    icon: ImageVector,
    contentDescriptionText: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    active: Boolean = false,
    dangerArmed: Boolean = false,
    badgeDot: Boolean = false,
    armedLabel: String? = null,
    isSpeaking: Boolean = false,
    shakeTriggerKey: Int = 0,
) {
    val haptic = LocalHapticFeedback.current
    val interactionSource = remember { MutableInteractionSource() }
    val reducedMotion = rememberReducedMotion()

    val containerColor by animateColorAsState(
        targetValue = when {
            !enabled -> Color.Transparent
            dangerArmed -> MaterialTheme.colorScheme.error
            active -> MaterialTheme.colorScheme.primaryContainer
            else -> Color.Transparent
        },
        animationSpec = tween(160, easing = SrtMotion.StandardEasing),
        label = "dock-bg",
    )
    val contentColor by animateColorAsState(
        targetValue = when {
            !enabled -> MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.36f)
            dangerArmed -> MaterialTheme.colorScheme.onError
            active -> MaterialTheme.colorScheme.onPrimaryContainer
            else -> MaterialTheme.colorScheme.onSurface
        },
        animationSpec = tween(160, easing = SrtMotion.StandardEasing),
        label = "dock-fg",
    )
    val showArmedText = dangerArmed && armedLabel != null
    val speakingPulse = rememberPulseState(
        enabled = isSpeaking && enabled && !showArmedText,
        durationMs = 760,
    )
    val waveColor = MaterialTheme.colorScheme.primary

    Surface(
        onClick = {
            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
            onClick()
        },
        enabled = enabled,
        interactionSource = interactionSource,
        shape = SrtShapes.TonalButton,
        color = containerColor,
        contentColor = contentColor,
        modifier = modifier
            .defaultMinSize(minWidth = SrtDimens.MinTouchTarget, minHeight = SrtDimens.MinTouchTarget)
            .animateContentSize(animationSpec = SrtMotion.SizeSpring)
            .horizontalShake(triggerKey = shakeTriggerKey, amplitudeDp = 3.5.dp, durationMs = 280)
            .pressBounce(interactionSource, pressedScale = 0.90f)
            .semantics {
                contentDescription = contentDescriptionText
                role = Role.Button
                if (active) {
                    stateDescription = "active"
                }
            },
    ) {
        Box(
            modifier = Modifier
                .drawBehind {
                    val p = speakingPulse.value
                    if (isSpeaking && enabled && !showArmedText && p > 0.01f) {
                        val strokePx = 1.6.dp.toPx()
                        val outerRadius = 15.dp.toPx() + 4.dp.toPx() * p
                        val innerRadius = 12.dp.toPx() + 2.5.dp.toPx() * p
                        val cx = size.width * 0.5f
                        val cy = size.height * 0.5f
                        drawArc(
                            color = waveColor.copy(alpha = 0.42f * (1f - p * 0.7f)),
                            startAngle = -42f,
                            sweepAngle = 84f,
                            useCenter = false,
                            topLeft = Offset(cx - outerRadius, cy - outerRadius),
                            size = Size(outerRadius * 2f, outerRadius * 2f),
                            style = Stroke(width = strokePx, cap = StrokeCap.Round),
                        )
                        drawArc(
                            color = waveColor.copy(alpha = 0.52f * (0.4f + 0.6f * (1f - p))),
                            startAngle = -34f,
                            sweepAngle = 68f,
                            useCenter = false,
                            topLeft = Offset(cx - innerRadius, cy - innerRadius),
                            size = Size(innerRadius * 2f, innerRadius * 2f),
                            style = Stroke(width = strokePx, cap = StrokeCap.Round),
                        )
                    }
                }
                .padding(horizontal = if (showArmedText) 10.dp else 0.dp),
            contentAlignment = Alignment.Center,
        ) {
            AnimatedContent(
                targetState = if (showArmedText) armedLabel else icon,
                transitionSpec = {
                    if (reducedMotion) {
                        fadeIn(tween(0)) togetherWith fadeOut(tween(0))
                    } else {
                        (fadeIn(tween(140, easing = SrtMotion.EmphasizedDecelerateEasing)) +
                            scaleIn(initialScale = 0.82f, animationSpec = SrtMotion.SnappySpring)) togetherWith
                            fadeOut(tween(90))
                    }
                },
                label = "dock-content",
            ) { state ->
                if (state is String) {
                    Text(
                        text = state,
                        style = SrtTypography.LabelSm,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                    )
                } else {
                    Icon(
                        imageVector = state as ImageVector,
                        contentDescription = null,
                        modifier = Modifier.size(21.dp),
                    )
                }
            }
            if (badgeDot && enabled && !showArmedText) {
                Box(
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(top = 9.dp, end = 9.dp)
                        .size(6.dp)
                        .background(MaterialTheme.colorScheme.primary, CircleShape),
                )
            }
        }
    }
}

/**
 * High-contrast SurfaceView-safe viewfinder floating pill (84% matte dark scrim + 1dp specular rim).
 * Interactive instances guarantee a 48dp minimum touch target even when the visual pill is compact.
 */
@Composable
fun SrtViewfinderPill(
    modifier: Modifier = Modifier,
    onClick: (() -> Unit)? = null,
    enabled: Boolean = true,
    contentDescriptionText: String? = null,
    borderColor: Color = CameraPillBorder,
    backgroundColor: Color = CameraPillBg,
    contentPadding: PaddingValues = PaddingValues(horizontal = 12.dp, vertical = 7.dp),
    content: @Composable RowScope.() -> Unit,
) {
    val interactionSource = remember { MutableInteractionSource() }
    val haptic = LocalHapticFeedback.current
    val hitModifier = if (onClick != null) {
        modifier
            .defaultMinSize(minWidth = SrtDimens.MinTouchTarget, minHeight = SrtDimens.MinTouchTarget)
            .then(if (enabled) Modifier.pressBounce(interactionSource, pressedScale = 0.92f) else Modifier)
            .clickable(
                enabled = enabled,
                interactionSource = interactionSource,
                indication = null,
                role = Role.Button,
                onClick = {
                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    onClick()
                },
            )
            .then(
                if (contentDescriptionText != null) {
                    Modifier.semantics { contentDescription = contentDescriptionText }
                } else {
                    Modifier
                },
            )
    } else {
        modifier
    }

    val animatedBorderColor by animateColorAsState(
        targetValue = borderColor,
        animationSpec = tween(180, easing = SrtMotion.StandardEasing),
        label = "vf-pill-border",
    )

    Box(
        modifier = hitModifier,
        contentAlignment = Alignment.Center,
    ) {
        Surface(
            color = backgroundColor,
            shape = SrtShapes.Pill,
            border = BorderStroke(1.dp, animatedBorderColor),
        ) {
            Row(
                modifier = Modifier.padding(contentPadding),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                content = content,
            )
        }
    }
}

/**
 * Warm linen monogram avatar (with optional Coil photo overlay).
 */
@Composable
fun SrtMonogramAvatar(
    name: String,
    avatarUrl: String = "",
    size: Dp = 48.dp,
    modifier: Modifier = Modifier,
) {
    val initial = name.trim().firstOrNull()?.uppercaseChar()?.toString() ?: "语"
    val extended = SrtTheme.colors
    Surface(
        modifier = modifier.size(size),
        shape = SrtShapes.Md,
        color = extended.avatarBg,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
    ) {
        if (avatarUrl.isNotBlank()) {
            AsyncImage(
                model = avatarUrl,
                contentDescription = name,
                contentScale = ContentScale.Crop,
                modifier = Modifier.clip(SrtShapes.Md),
            )
        } else {
            Box(contentAlignment = Alignment.Center) {
                Text(
                    text = initial,
                    style = SrtTypography.TitleMd,
                    fontWeight = FontWeight.Bold,
                    color = extended.avatarInk,
                )
            }
        }
    }
}

/**
 * Editorial segmented control (warm stone track + spring-gliding elevated paper active thumb).
 * The sliding indicator is rendered strictly in drawBehind for 60–120Hz zero-recomposition motion.
 */
@Composable
fun <T> SrtSegmentedControl(
    options: List<Pair<T, String>>,
    selected: T,
    onSelect: (T) -> Unit,
    modifier: Modifier = Modifier,
) {
    val haptic = LocalHapticFeedback.current
    val extended = SrtTheme.colors
    val reducedMotion = rememberReducedMotion()
    val count = options.size.coerceAtLeast(1)
    val selectedIndex = options.indexOfFirst { it.first == selected }.coerceAtLeast(0)
    val animatedIndexState = animateFloatAsState(
        targetValue = selectedIndex.toFloat(),
        animationSpec = if (reducedMotion) tween(0) else SrtMotion.SpatialSpring,
        label = "seg-indicator",
    )
    val thumbColor = extended.paperElevated
    val thumbBorderColor = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.65f)

    Row(
        modifier = modifier
            .fillMaxWidth()
            .background(extended.paperSubtle, SrtShapes.Md)
            .padding(4.dp)
            .drawBehind {
                val gapPx = 4.dp.toPx()
                val slotWidth = (size.width - gapPx * (count - 1)) / count
                if (slotWidth > 0f && size.height > 0f) {
                    val left = animatedIndexState.value * (slotWidth + gapPx)
                    val radiusPx = 8.dp.toPx()
                    val strokePx = 1.dp.toPx()
                    val topLeft = Offset(left, 0f)
                    val thumbSize = Size(slotWidth, size.height)
                    val corner = CornerRadius(radiusPx, radiusPx)
                    drawRoundRect(
                        color = thumbColor,
                        topLeft = topLeft,
                        size = thumbSize,
                        cornerRadius = corner,
                    )
                    drawRoundRect(
                        color = thumbBorderColor,
                        topLeft = Offset(left + strokePx * 0.5f, strokePx * 0.5f),
                        size = Size(slotWidth - strokePx, size.height - strokePx),
                        cornerRadius = corner,
                        style = Stroke(width = strokePx),
                    )
                }
            },
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        options.forEach { (value, label) ->
            val active = value == selected
            val labelColor by animateColorAsState(
                targetValue = if (active) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.onSurfaceVariant,
                animationSpec = tween(160, easing = SrtMotion.StandardEasing),
                label = "seg-label",
            )
            Box(
                modifier = Modifier
                    .weight(1f)
                    .heightIn(min = SrtDimens.MinTouchTarget)
                    .clip(SrtShapes.Chip)
                    .clickable(role = Role.Tab) {
                        if (!active) {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            onSelect(value)
                        }
                    }
                    .padding(horizontal = 8.dp, vertical = 8.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = label,
                    style = SrtTypography.LabelMd,
                    fontWeight = FontWeight.SemiBold,
                    color = labelColor,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}
