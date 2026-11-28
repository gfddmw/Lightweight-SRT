package com.example.srt_app.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.ErrorOutline
import androidx.compose.material.icons.filled.ExpandMore
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.srt_app.R
import com.example.srt_app.ml.SentenceEntry
import com.example.srt_app.ml.SentenceFailure
import com.example.srt_app.ml.SentenceStatus
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.ui.theme.SuccessColor
import kotlinx.coroutines.delay

@Composable
fun SentenceTranscriptPanel(
    entries: List<SentenceEntry>,
    notice: String,
    configured: Boolean,
    textSize: String,
    canFinish: Boolean,
    canClear: Boolean,
    onFinish: () -> Unit,
    onRetry: () -> Unit,
    onClear: () -> Unit,
    onConfigure: () -> Unit,
    modifier: Modifier = Modifier,
    embedded: Boolean = false,
) {
    val listState = rememberLazyListState()
    val clipboard = LocalClipboardManager.current
    val haptic = LocalHapticFeedback.current
    val density = LocalDensity.current
    val transcript = entries.filter { it.status == SentenceStatus.Complete }.joinToString("\n") { it.text }
    val latestCompletedId = entries.lastOrNull { it.status == SentenceStatus.Complete }?.id
    val fontSize = when (textSize) {
        "A" -> 20.sp
        "AAA" -> 28.sp
        else -> 24.sp
    }

    var isExpanded by remember { mutableStateOf(true) }
    var copiedTick by remember { mutableIntStateOf(0) }
    var showCopiedFeedback by remember { mutableStateOf(false) }

    val chevronRotation by animateFloatAsState(
        targetValue = if (isExpanded) 0f else 180f,
        animationSpec = SrtMotion.SnappySpring,
        label = "panel-chevron-rotation",
    )

    // Expressive one-shot pop when Finish Sentence becomes enabled
    val finishReadyScale = remember { Animatable(1f) }
    var previousCanFinish by remember { mutableStateOf(canFinish) }
    LaunchedEffect(canFinish) {
        if (canFinish && !previousCanFinish) {
            finishReadyScale.animateTo(1.035f, animationSpec = SrtMotion.SnappySpring)
            finishReadyScale.animateTo(1f, animationSpec = SrtMotion.SpatialSpring)
        }
        previousCanFinish = canFinish
    }

    LaunchedEffect(copiedTick) {
        if (copiedTick > 0) {
            showCopiedFeedback = true
            delay(1800)
            showCopiedFeedback = false
        }
    }

    LaunchedEffect(entries, configured, notice, isExpanded) {
        if (!isExpanded) return@LaunchedEffect
        if (notice.isNotBlank()) {
            listState.animateScrollToItem(maxOf(entries.size, 1) + if (configured) 0 else 1)
        } else if (entries.isNotEmpty() && !listState.isScrollInProgress) {
            listState.animateScrollToItem(entries.lastIndex + if (configured) 0 else 1)
        }
    }

    val dragThresholdPx = with(density) { 26.dp.toPx() }
    var accumulatedDrag by remember { mutableFloatStateOf(0f) }

    val content: @Composable () -> Unit = {
        BoxWithConstraints {
            val compact = maxHeight < 360.dp
            val effectiveExpanded = compact || isExpanded

            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .animateContentSize(animationSpec = SrtMotion.SizeSpring)
                    .padding(
                        start = if (compact) 14.dp else 18.dp,
                        end = if (compact) 14.dp else 18.dp,
                        top = 10.dp,
                        bottom = if (compact) 10.dp else 14.dp,
                    ),
                verticalArrangement = Arrangement.spacedBy(if (compact) 8.dp else 10.dp),
            ) {
                // Draggable & clickable top handle + header zone
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .then(
                            if (!compact) {
                                Modifier.pointerInput(Unit) {
                                    detectVerticalDragGestures(
                                        onDragStart = { accumulatedDrag = 0f },
                                        onDragCancel = { accumulatedDrag = 0f },
                                        onDragEnd = { accumulatedDrag = 0f },
                                        onVerticalDrag = { _, dragAmount ->
                                            accumulatedDrag += dragAmount
                                            if (accumulatedDrag > dragThresholdPx && isExpanded) {
                                                isExpanded = false
                                                accumulatedDrag = 0f
                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            } else if (accumulatedDrag < -dragThresholdPx && !isExpanded) {
                                                isExpanded = true
                                                accumulatedDrag = 0f
                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            }
                                        },
                                    )
                                }
                            } else {
                                Modifier
                            },
                        ),
                    verticalArrangement = Arrangement.spacedBy(if (compact) 6.dp else 8.dp),
                ) {
                    if (!compact) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(SrtShapes.Pill)
                                .clickable(
                                    role = Role.Button,
                                    onClickLabel = stringResource(
                                        if (isExpanded) R.string.panel_collapse else R.string.panel_expand,
                                    ),
                                ) {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    isExpanded = !isExpanded
                                }
                                .padding(vertical = 3.dp),
                            horizontalArrangement = Arrangement.Center,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(width = 38.dp, height = 4.dp)
                                    .background(
                                        MaterialTheme.colorScheme.outlineVariant,
                                        CircleShape,
                                    ),
                            )
                            Spacer(Modifier.width(5.dp))
                            Icon(
                                imageVector = Icons.Default.ExpandMore,
                                contentDescription = stringResource(
                                    if (isExpanded) R.string.panel_collapse else R.string.panel_expand,
                                ),
                                modifier = Modifier
                                    .size(16.dp)
                                    .graphicsLayer { rotationZ = chevronRotation },
                                tint = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.75f),
                            )
                        }
                    }

                    // Header bar
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(
                            modifier = Modifier
                                .weight(1f)
                                .padding(end = 4.dp),
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Text(
                                    text = stringResource(R.string.motion_transcript_title),
                                    style = if (compact) MaterialTheme.typography.titleMedium else MaterialTheme.typography.titleLarge,
                                    fontWeight = FontWeight.SemiBold,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                                AnimatedVisibility(
                                    visible = showCopiedFeedback,
                                    enter = fadeIn(tween(150)) + scaleIn(initialScale = 0.8f, animationSpec = SrtMotion.SnappySpring),
                                    exit = fadeOut(tween(200)),
                                ) {
                                    Surface(
                                        color = SuccessColor.copy(alpha = 0.16f),
                                        shape = SrtShapes.Pill,
                                    ) {
                                        Text(
                                            text = stringResource(R.string.sentence_copied),
                                            color = SuccessColor,
                                            style = MaterialTheme.typography.labelSmall,
                                            fontWeight = FontWeight.SemiBold,
                                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                                        )
                                    }
                                }
                            }
                            if (!compact && effectiveExpanded) {
                                Text(
                                    text = stringResource(R.string.sentence_transcript),
                                    style = MaterialTheme.typography.labelMedium,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }

                        val settingsInteraction = remember { MutableInteractionSource() }
                        val copyInteraction = remember { MutableInteractionSource() }
                        val clearInteraction = remember { MutableInteractionSource() }

                        IconButton(
                            onClick = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onConfigure()
                            },
                            interactionSource = settingsInteraction,
                            modifier = Modifier
                                .size(40.dp)
                                .pressBounce(settingsInteraction, pressedScale = 0.88f),
                        ) {
                            Icon(
                                imageVector = Icons.Default.Settings,
                                contentDescription = stringResource(R.string.sentence_settings),
                                modifier = Modifier.size(20.dp),
                            )
                        }
                        IconButton(
                            onClick = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                clipboard.setText(AnnotatedString(transcript))
                                copiedTick++
                            },
                            enabled = transcript.isNotBlank(),
                            interactionSource = copyInteraction,
                            modifier = Modifier
                                .size(40.dp)
                                .pressBounce(copyInteraction, pressedScale = 0.88f),
                        ) {
                            Icon(
                                imageVector = if (showCopiedFeedback) Icons.Default.Check else Icons.Default.ContentCopy,
                                contentDescription = stringResource(R.string.sentence_copy),
                                modifier = Modifier.size(20.dp),
                                tint = if (showCopiedFeedback) {
                                    SuccessColor
                                } else {
                                    MaterialTheme.colorScheme.onSurface.copy(
                                        alpha = if (transcript.isNotBlank()) 1f else 0.38f,
                                    )
                                },
                            )
                        }
                        IconButton(
                            onClick = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onClear()
                            },
                            enabled = entries.isNotEmpty() || canFinish || canClear,
                            interactionSource = clearInteraction,
                            modifier = Modifier
                                .size(40.dp)
                                .pressBounce(clearInteraction, pressedScale = 0.88f),
                        ) {
                            Icon(
                                imageVector = Icons.Default.DeleteOutline,
                                contentDescription = stringResource(R.string.sentence_clear),
                                modifier = Modifier.size(20.dp),
                            )
                        }
                    }
                }

                if (!effectiveExpanded) {
                    CollapsedTranscriptPreview(
                        entries = entries,
                        notice = notice,
                        configured = configured,
                        onExpand = {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            isExpanded = true
                        },
                    )
                } else {
                    // Stable list and entry IDs preserve selection and scroll across status changes.
                    LazyColumn(
                        state = listState,
                        modifier = Modifier
                            .fillMaxWidth()
                            .weight(1f, fill = false)
                            .heightIn(max = 240.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        if (!configured) {
                            item(key = "configure") {
                                Surface(
                                    color = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.55f),
                                    shape = SrtShapes.Item,
                                ) {
                                    Column(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(horizontal = 14.dp, vertical = 10.dp),
                                    ) {
                                        Text(
                                            text = stringResource(R.string.sentence_configure_first),
                                            style = MaterialTheme.typography.bodyMedium,
                                            color = MaterialTheme.colorScheme.onSecondaryContainer,
                                        )
                                        TextButton(onClick = onConfigure) {
                                            Text(stringResource(R.string.sentence_settings))
                                        }
                                    }
                                }
                            }
                        }
                        if (entries.isEmpty()) {
                            item(key = "empty") {
                                Surface(
                                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                                    shape = RoundedCornerShape(18.dp),
                                    border = BorderStroke(
                                        1.dp,
                                        MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f),
                                    ),
                                ) {
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(horizontal = 14.dp, vertical = 12.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                                    ) {
                                        Surface(
                                            color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.7f),
                                            shape = RoundedCornerShape(18.dp),
                                        ) {
                                            TranslationMotion(TranslationMotion.Conversation, Modifier.size(62.dp))
                                        }
                                        Column(
                                            modifier = Modifier.weight(1f),
                                            verticalArrangement = Arrangement.spacedBy(4.dp),
                                        ) {
                                            Text(
                                                text = stringResource(R.string.motion_start_title),
                                                style = MaterialTheme.typography.titleSmall,
                                                fontWeight = FontWeight.SemiBold,
                                            )
                                            Text(
                                                text = stringResource(R.string.sentence_placeholder),
                                                style = MaterialTheme.typography.bodyMedium,
                                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                            )
                                        }
                                    }
                                }
                            }
                        }
                        itemsIndexed(entries, key = { _, entry -> entry.id }) { index, entry ->
                            val isLatestCompleted = entry.status == SentenceStatus.Complete && entry.id == latestCompletedId
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .animateItem(
                                        fadeInSpec = tween(220),
                                        placementSpec = SrtMotion.SpatialSpring.let {
                                            androidx.compose.animation.core.spring(
                                                dampingRatio = 0.75f,
                                                stiffness = androidx.compose.animation.core.Spring.StiffnessMediumLow,
                                            )
                                        },
                                    ),
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                                verticalAlignment = Alignment.Top,
                            ) {
                                Box(
                                    modifier = Modifier
                                        .padding(top = 4.dp)
                                        .size(26.dp)
                                        .background(
                                            when {
                                                isLatestCompleted -> MaterialTheme.colorScheme.primary
                                                entry.status == SentenceStatus.Complete -> MaterialTheme.colorScheme.primaryContainer
                                                else -> MaterialTheme.colorScheme.surfaceContainerHigh
                                            },
                                            CircleShape,
                                        ),
                                    contentAlignment = Alignment.Center,
                                ) {
                                    Text(
                                        text = "${index + 1}",
                                        style = MaterialTheme.typography.labelSmall,
                                        fontWeight = FontWeight.SemiBold,
                                        color = when {
                                            isLatestCompleted -> MaterialTheme.colorScheme.onPrimary
                                            entry.status == SentenceStatus.Complete -> MaterialTheme.colorScheme.onPrimaryContainer
                                            else -> MaterialTheme.colorScheme.onSurfaceVariant
                                        },
                                    )
                                }
                                // Do not crossfade retained text into duplicate accessible nodes.
                                Column(
                                    modifier = Modifier
                                        .weight(1f)
                                        .animateContentSize(animationSpec = SrtMotion.SizeSpring),
                                ) {
                                    when (entry.status) {
                                        SentenceStatus.Complete -> Surface(
                                            color = if (isLatestCompleted) {
                                                MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.28f)
                                            } else {
                                                MaterialTheme.colorScheme.surfaceContainerLow
                                            },
                                            shape = RoundedCornerShape(16.dp),
                                            border = BorderStroke(
                                                width = if (isLatestCompleted) 1.2.dp else 1.dp,
                                                color = if (isLatestCompleted) {
                                                    MaterialTheme.colorScheme.primary.copy(alpha = 0.34f)
                                                } else {
                                                    MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f)
                                                },
                                            ),
                                        ) {
                                            Row(
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .height(IntrinsicSize.Min),
                                                verticalAlignment = Alignment.CenterVertically,
                                            ) {
                                                if (isLatestCompleted) {
                                                    Box(
                                                        modifier = Modifier
                                                            .padding(start = 6.dp, top = 8.dp, bottom = 8.dp)
                                                            .width(3.5.dp)
                                                            .fillMaxHeight()
                                                            .background(
                                                                MaterialTheme.colorScheme.primary,
                                                                SrtShapes.Pill,
                                                            ),
                                                    )
                                                }
                                                SelectionContainer {
                                                    Text(
                                                        text = entry.text,
                                                        fontSize = fontSize,
                                                        lineHeight = fontSize * 1.35f,
                                                        fontWeight = if (isLatestCompleted) FontWeight.SemiBold else FontWeight.Medium,
                                                        color = if (isLatestCompleted) {
                                                            MaterialTheme.colorScheme.onSurface
                                                        } else {
                                                            MaterialTheme.colorScheme.onSurface.copy(alpha = 0.82f)
                                                        },
                                                        modifier = Modifier
                                                            .fillMaxWidth()
                                                            .padding(
                                                                start = if (isLatestCompleted) 10.dp else 14.dp,
                                                                end = 14.dp,
                                                                top = 10.dp,
                                                                bottom = 10.dp,
                                                            )
                                                            .semantics { liveRegion = LiveRegionMode.Polite },
                                                    )
                                                }
                                            }
                                        }
                                        SentenceStatus.Queued, SentenceStatus.Translating -> Surface(
                                            color = MaterialTheme.colorScheme.surfaceContainerLow,
                                            shape = RoundedCornerShape(14.dp),
                                            border = BorderStroke(
                                                1.dp,
                                                MaterialTheme.colorScheme.primary.copy(alpha = 0.22f),
                                            ),
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .clip(RoundedCornerShape(14.dp))
                                                .shimmerSweep(
                                                    enabled = true,
                                                    highlightColor = MaterialTheme.colorScheme.primary,
                                                ),
                                        ) {
                                            Row(
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .padding(horizontal = 12.dp, vertical = 9.dp),
                                                verticalAlignment = Alignment.CenterVertically,
                                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                            ) {
                                                if (entry.status == SentenceStatus.Translating) {
                                                    TranslationMotion(
                                                        TranslationMotion.Waveform,
                                                        Modifier.size(30.dp),
                                                        loop = true,
                                                    )
                                                } else {
                                                    CircularProgressIndicator(
                                                        modifier = Modifier
                                                            .padding(6.dp)
                                                            .size(16.dp),
                                                        strokeWidth = 2.dp,
                                                    )
                                                }
                                                Text(
                                                    text = stringResource(
                                                        if (entry.status == SentenceStatus.Queued) {
                                                            R.string.sentence_queued
                                                        } else {
                                                            R.string.sentence_generating
                                                        },
                                                        index + 1,
                                                    ),
                                                    style = MaterialTheme.typography.bodyMedium,
                                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                                    modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                                                )
                                            }
                                        }
                                        SentenceStatus.Failed -> Surface(
                                            color = MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.72f),
                                            shape = RoundedCornerShape(14.dp),
                                        ) {
                                            Row(
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .padding(12.dp),
                                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                                verticalAlignment = Alignment.Top,
                                            ) {
                                                Icon(
                                                    imageVector = Icons.Default.ErrorOutline,
                                                    contentDescription = null,
                                                    tint = MaterialTheme.colorScheme.error,
                                                    modifier = Modifier.size(18.dp),
                                                )
                                                Text(
                                                    text = stringResource(
                                                        R.string.sentence_failed_number,
                                                        index + 1,
                                                        stringResource(sentenceFailureString(entry.failure)),
                                                    ),
                                                    color = MaterialTheme.colorScheme.onErrorContainer,
                                                    style = MaterialTheme.typography.bodyMedium,
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (notice.isNotBlank()) {
                            item(key = "notice") {
                                Surface(
                                    color = MaterialTheme.colorScheme.surfaceContainerHigh,
                                    shape = RoundedCornerShape(12.dp),
                                ) {
                                    Text(
                                        text = notice,
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(horizontal = 12.dp, vertical = 8.dp)
                                            .semantics { liveRegion = LiveRegionMode.Polite },
                                    )
                                }
                            }
                        }
                    }
                }

                // Bottom action row
                val hasFailedEntries = entries.any { it.status == SentenceStatus.Failed }
                val actionButtonPadding = PaddingValues(
                    horizontal = if (hasFailedEntries) 10.dp else 16.dp,
                    vertical = 10.dp,
                )
                val finishInteraction = remember { MutableInteractionSource() }
                val retryInteraction = remember { MutableInteractionSource() }

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .animateContentSize(animationSpec = SrtMotion.SizeSpring),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Button(
                        onClick = {
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                            onFinish()
                        },
                        enabled = canFinish,
                        interactionSource = finishInteraction,
                        contentPadding = actionButtonPadding,
                        modifier = Modifier
                            .weight(1f)
                            .heightIn(min = if (compact) 48.dp else 52.dp)
                            .graphicsLayer {
                                scaleX = finishReadyScale.value
                                scaleY = finishReadyScale.value
                            }
                            .pressBounce(finishInteraction),
                        shape = SrtShapes.Button,
                    ) {
                        if (!compact) {
                            Icon(Icons.Default.Check, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(if (hasFailedEntries) 5.dp else 8.dp))
                        }
                        Text(
                            text = stringResource(R.string.sentence_finish),
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    if (hasFailedEntries) {
                        OutlinedButton(
                            onClick = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onRetry()
                            },
                            enabled = configured,
                            interactionSource = retryInteraction,
                            contentPadding = actionButtonPadding,
                            modifier = Modifier
                                .weight(1f)
                                .heightIn(min = if (compact) 48.dp else 52.dp)
                                .pressBounce(retryInteraction),
                            shape = SrtShapes.Button,
                        ) {
                            if (!compact) {
                                Icon(Icons.Default.Refresh, contentDescription = null, modifier = Modifier.size(17.dp))
                                Spacer(Modifier.width(5.dp))
                            }
                            Text(
                                text = stringResource(R.string.sentence_retry),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                }
            }
        }
    }

    if (embedded) {
        Box(modifier = modifier.fillMaxWidth()) {
            content()
        }
    } else {
        Surface(
            modifier = modifier.fillMaxWidth(),
            shape = SrtShapes.Sheet,
            color = MaterialTheme.colorScheme.surface,
            shadowElevation = 12.dp,
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.6f)),
        ) {
            content()
        }
    }
}

@Composable
private fun CollapsedTranscriptPreview(
    entries: List<SentenceEntry>,
    notice: String,
    configured: Boolean,
    onExpand: () -> Unit,
) {
    val latestCompleted = entries.lastOrNull { it.status == SentenceStatus.Complete }
    val previewText = when {
        notice.isNotBlank() -> notice
        latestCompleted != null -> latestCompleted.text
        entries.any { it.status == SentenceStatus.Translating } -> stringResource(R.string.sentence_processing)
        !configured -> stringResource(R.string.sentence_configure_first)
        else -> stringResource(R.string.motion_start_title)
    }

    Surface(
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        shape = SrtShapes.Item,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f)),
        modifier = Modifier
            .fillMaxWidth()
            .clip(SrtShapes.Item)
            .clickable(onClick = onExpand),
    ) {
        Text(
            text = previewText,
            style = MaterialTheme.typography.bodyMedium,
            color = if (latestCompleted != null) {
                MaterialTheme.colorScheme.onSurface
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant
            },
            fontWeight = if (latestCompleted != null) FontWeight.Medium else FontWeight.Normal,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
        )
    }
}

private fun sentenceFailureString(failure: SentenceFailure?): Int = when (failure) {
    SentenceFailure.NotConfigured -> R.string.sentence_configure_first
    SentenceFailure.InvalidConfiguration -> R.string.sentence_invalid_config
    SentenceFailure.Authentication -> R.string.sentence_auth_error
    SentenceFailure.RateLimited -> R.string.sentence_rate_limited
    SentenceFailure.Timeout -> R.string.sentence_timeout
    SentenceFailure.InvalidResponse -> R.string.sentence_invalid_response
    SentenceFailure.Server -> R.string.sentence_server_error
    SentenceFailure.QueueFull -> R.string.sentence_queue_full
    SentenceFailure.LocalModelUnavailable -> R.string.sentence_local_unavailable
    SentenceFailure.LocalGenerationError -> R.string.sentence_local_error
    SentenceFailure.InputTooLong -> R.string.sentence_input_too_long
    SentenceFailure.AmbiguousRecognition -> R.string.sentence_ambiguous_recognition
    SentenceFailure.UnsafeTranslation -> R.string.sentence_unsafe_translation
    else -> R.string.sentence_network_error
}
