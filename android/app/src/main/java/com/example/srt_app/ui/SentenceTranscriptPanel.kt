package com.example.srt_app.ui

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.SizeTransform
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.displayCutoutPadding
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.VolumeOff
import androidx.compose.material.icons.automirrored.filled.VolumeUp
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.ErrorOutline
import androidx.compose.material.icons.filled.MoreHoriz
import androidx.compose.material.icons.filled.OpenInFull
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.State
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.util.VelocityTracker
import androidx.compose.ui.layout.layout
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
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
import com.example.srt_app.ui.components.SrtGhostDockButton
import com.example.srt_app.ui.components.SrtShutterButton
import com.example.srt_app.ui.theme.SrtDimens
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.ui.theme.SrtTheme
import com.example.srt_app.ui.theme.SrtTypography
import kotlinx.coroutines.delay
import kotlin.math.roundToInt

@OptIn(ExperimentalFoundationApi::class)
@Composable
fun SentenceTranscriptPanel(
    entries: List<SentenceEntry>,
    notice: String,
    configured: Boolean,
    textSize: String,
    canFinish: Boolean,
    canClear: Boolean,
    onFinish: () -> Unit,
    onRetry: () -> Unit = {},
    onClear: () -> Unit,
    onConfigure: () -> Unit,
    modifier: Modifier = Modifier,
    embedded: Boolean = false,
    partnerReplies: List<PartnerReplyTurn> = emptyList(),
    bufferedFrameRatio: Float = 0f,
    bufferedFrameRatioState: State<Float>? = null,
    isMuted: Boolean = false,
    isSpeaking: Boolean = false,
    onToggleMute: () -> Unit = {},
    onOpenFaceToFace: (initialText: String?, initialTab: FaceToFaceTab) -> Unit = { _, _ -> },
    onSpeakSentence: (String) -> Unit = {},
    isExpanded: Boolean = false,
    onExpandedChange: ((Boolean) -> Unit)? = null,
    onStageDragDeltaPx: ((Float) -> Unit)? = null,
    onStageDragEnd: ((velocityPxPerSec: Float) -> Unit)? = null,
    confirmClearTwice: Boolean = false,
    showCardShortcut: Boolean = true,
    applyLandscapeSafeTopPadding: Boolean = false,
    compactOverride: Boolean? = null,
) {
    val listState = rememberLazyListState()
    val clipboard = LocalClipboardManager.current
    val haptic = LocalHapticFeedback.current
    val density = LocalDensity.current
    val extended = SrtTheme.colors
    val reducedMotion = rememberReducedMotion()

    val completedEntries = remember(entries) { entries.filter { it.status == SentenceStatus.Complete } }
    val transcript = remember(completedEntries) { completedEntries.joinToString("\n") { it.text } }
    val latestCompleted = completedEntries.lastOrNull()
    val latestCompletedId = latestCompleted?.id
    val completedRankById = remember(completedEntries) {
        val lastIdx = completedEntries.lastIndex
        completedEntries.mapIndexed { idx, entry -> entry.id to (lastIdx - idx) }.toMap()
    }

    val heroFontSize = when (textSize) {
        "A" -> 18.sp
        "AAA" -> 26.sp
        else -> 22.sp
    }

    var copiedTick by remember { mutableIntStateOf(0) }
    var showCopiedFeedback by remember { mutableStateOf(false) }
    var clearArmed by remember { mutableStateOf(false) }
    var activeSentenceMenuId by remember { mutableStateOf<Long?>(null) }
    var muteShakeTick by remember { mutableIntStateOf(0) }
    var prevMuted by remember { mutableStateOf(isMuted) }

    LaunchedEffect(isMuted) {
        if (isMuted && !prevMuted) {
            muteShakeTick += 1
        }
        prevMuted = isMuted
    }

    LaunchedEffect(copiedTick) {
        if (copiedTick > 0) {
            showCopiedFeedback = true
            delay(1250)
            showCopiedFeedback = false
        }
    }

    LaunchedEffect(clearArmed) {
        if (clearArmed) {
            delay(3000)
            clearArmed = false
        }
    }

    LaunchedEffect(entries.size, partnerReplies.size) {
        if (entries.isEmpty() && partnerReplies.isEmpty()) {
            clearArmed = false
            activeSentenceMenuId = null
        }
    }

    // Merge sign entries and isolated partner replies in true chronological order
    val timelineItems = remember(entries, partnerReplies) {
        buildTranscriptTimeline(entries, partnerReplies)
    }

    // Auto-scroll to bottom when new utterances, notices, or partner replies arrive
    val totalItemCount = (if (!configured) 1 else 0) +
        (if (entries.isEmpty() && partnerReplies.isEmpty()) 1 else 0) +
        timelineItems.size +
        (if (notice.isNotBlank()) 1 else 0)

    val lastItemSignature = remember(entries, partnerReplies, notice) {
        val lastEntry = entries.lastOrNull()
        val lastReply = partnerReplies.lastOrNull()
        "${entries.size}:${lastEntry?.id}:${lastEntry?.status}:${lastEntry?.text?.length}:${partnerReplies.size}:${lastReply?.id}:${notice}"
    }
    var hasInitializedScroll by remember { mutableStateOf(false) }

    LaunchedEffect(totalItemCount, lastItemSignature, configured) {
        if (totalItemCount > 0 && !listState.isScrollInProgress) {
            val targetIndex = (totalItemCount - 1).coerceAtLeast(0)
            if (!hasInitializedScroll) {
                hasInitializedScroll = true
                listState.scrollToItem(targetIndex)
            } else {
                listState.animateScrollToItem(targetIndex)
            }
        }
    }

    // Ensure expanding per-sentence action chips near the bottom edge scrolls smoothly into full view.
    LaunchedEffect(activeSentenceMenuId) {
        val targetEntryId = activeSentenceMenuId ?: return@LaunchedEffect
        val timelineIdx = timelineItems.indexOfFirst {
            it is TranscriptFeedItem.Entry && it.entry.id == targetEntryId
        }
        if (timelineIdx < 0) return@LaunchedEffect
        val headerOffset = (if (!configured) 1 else 0) +
            (if (entries.isEmpty() && partnerReplies.isEmpty()) 1 else 0)
        val itemIndex = headerOffset + timelineIdx
        delay(60)
        val visible = listState.layoutInfo.visibleItemsInfo.firstOrNull { it.index == itemIndex }
        val nearBottom = visible == null ||
            visible.offset + visible.size > listState.layoutInfo.viewportEndOffset - 16 ||
            timelineIdx == timelineItems.lastIndex
        if (nearBottom) {
            listState.animateScrollToItem(itemIndex)
        }
    }

    val showTopPaperFade by remember(entries.size, partnerReplies.size) {
        derivedStateOf {
            (entries.size + partnerReplies.size) > 1 &&
                (listState.firstVisibleItemIndex > 0 || listState.firstVisibleItemScrollOffset > 6)
        }
    }
    val topFadeAlphaState = animateFloatAsState(
        targetValue = if (showTopPaperFade) 1f else 0f,
        animationSpec = tween(180, easing = SrtMotion.StandardEasing),
        label = "top-paper-fade",
    )

    val dragThresholdPx = with(density) { 24.dp.toPx() }
    var accumulatedDrag by remember { mutableFloatStateOf(0f) }

    val latestIsExpanded by rememberUpdatedState(isExpanded)
    val latestOnExpandedChange by rememberUpdatedState(onExpandedChange)
    val latestOnStageDragDeltaPx by rememberUpdatedState(onStageDragDeltaPx)
    val latestOnStageDragEnd by rememberUpdatedState(onStageDragEnd)
    val hasInteractiveDrag = onStageDragDeltaPx != null && onStageDragEnd != null

    val clearEnabled = entries.isNotEmpty() || partnerReplies.isNotEmpty() || canFinish || canClear

    val body: @Composable (Boolean) -> Unit = { compact ->
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .fillMaxHeight()
                    .then(if (applyLandscapeSafeTopPadding) Modifier.statusBarsPadding().displayCutoutPadding() else Modifier)
                    .then(if (embedded) Modifier.navigationBarsPadding() else Modifier)
                    .padding(
                        start = if (compact) 14.dp else 18.dp,
                        end = if (compact) 14.dp else 18.dp,
                        top = if (onExpandedChange != null && !compact) 0.dp else 6.dp,
                        bottom = if (compact) 6.dp else 10.dp,
                    ),
                verticalArrangement = Arrangement.spacedBy(if (compact) 4.dp else 6.dp),
            ) {
                // Quiet editorial drag handle with guaranteed 48dp touch height & tactile stretch feedback
                if (onExpandedChange != null && !compact) {
                    val handleLabel = stringResource(
                        if (isExpanded) R.string.panel_collapse else R.string.panel_expand,
                    )
                    val handleInteraction = remember { MutableInteractionSource() }
                    val isHandlePressed by handleInteraction.collectIsPressedAsState()
                    var isHandleDragging by remember { mutableStateOf(false) }
                    val handleActive = isHandlePressed || isHandleDragging
                    val handleStretchState = animateFloatAsState(
                        targetValue = if (handleActive) 1f else 0f,
                        animationSpec = SrtMotion.SnappySpring,
                        label = "handle-stretch",
                    )
                    val handleColor by animateColorAsState(
                        targetValue = if (handleActive) {
                            MaterialTheme.colorScheme.primary.copy(alpha = 0.62f)
                        } else {
                            MaterialTheme.colorScheme.outlineVariant
                        },
                        animationSpec = tween(160, easing = SrtMotion.StandardEasing),
                        label = "handle-color",
                    )
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = SrtDimens.MinTouchTarget)
                            .clip(SrtShapes.Pill)
                            .semantics { contentDescription = handleLabel }
                            .pointerInput(hasInteractiveDrag) {
                                if (hasInteractiveDrag) {
                                    val velocityTracker = VelocityTracker()
                                    detectVerticalDragGestures(
                                        onDragStart = {
                                            isHandleDragging = true
                                            velocityTracker.resetTracking()
                                        },
                                        onDragCancel = {
                                            isHandleDragging = false
                                            latestOnStageDragEnd?.invoke(0f)
                                        },
                                        onDragEnd = {
                                            isHandleDragging = false
                                            val vy = velocityTracker.calculateVelocity().y
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            latestOnStageDragEnd?.invoke(vy)
                                        },
                                        onVerticalDrag = { change, dragAmount ->
                                            velocityTracker.addPosition(change.uptimeMillis, change.position)
                                            latestOnStageDragDeltaPx?.invoke(dragAmount)
                                        },
                                    )
                                } else {
                                    detectVerticalDragGestures(
                                        onDragStart = {
                                            isHandleDragging = true
                                            accumulatedDrag = 0f
                                        },
                                        onDragCancel = {
                                            isHandleDragging = false
                                            accumulatedDrag = 0f
                                        },
                                        onDragEnd = {
                                            isHandleDragging = false
                                            accumulatedDrag = 0f
                                        },
                                        onVerticalDrag = { _, dragAmount ->
                                            accumulatedDrag += dragAmount
                                            val expandedNow = latestIsExpanded
                                            if (accumulatedDrag < -dragThresholdPx && !expandedNow) {
                                                accumulatedDrag = 0f
                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                latestOnExpandedChange?.invoke(true)
                                            } else if (accumulatedDrag > dragThresholdPx && expandedNow) {
                                                accumulatedDrag = 0f
                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                latestOnExpandedChange?.invoke(false)
                                            }
                                        },
                                    )
                                }
                            }
                            .clickable(
                                interactionSource = handleInteraction,
                                indication = null,
                                role = Role.Button,
                                onClickLabel = handleLabel,
                            ) {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onExpandedChange(!isExpanded)
                            },
                        contentAlignment = Alignment.Center,
                    ) {
                        Box(
                            modifier = Modifier
                                .size(width = 32.dp, height = 3.5.dp)
                                .graphicsLayer {
                                    if (!reducedMotion) {
                                        val s = handleStretchState.value
                                        scaleX = 1f + 0.32f * s
                                        scaleY = 1f + 0.14f * s
                                    }
                                }
                                .background(
                                    handleColor,
                                    SrtShapes.Pill,
                                ),
                        )
                    }
                }

                // Editorial paper transcript feed with compact 30dp top fade mask; fills height so Dock stays anchored at bottom
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f, fill = true),
                ) {
                    LazyColumn(
                        state = listState,
                        modifier = Modifier.fillMaxSize(),
                        contentPadding = PaddingValues(top = 0.dp, bottom = 4.dp),
                        verticalArrangement = Arrangement.spacedBy(if (compact) 6.dp else 10.dp, Alignment.Top),
                    ) {
                        if (!configured) {
                            item(key = "configure") {
                                Surface(
                                    color = extended.processingBg,
                                    shape = SrtShapes.Md,
                                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.secondary.copy(alpha = 0.25f)),
                                ) {
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(horizontal = 12.dp, vertical = 8.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                    ) {
                                        Text(
                                            text = stringResource(R.string.sentence_configure_first),
                                            style = SrtTypography.BodySm,
                                            color = extended.processingInk,
                                            modifier = Modifier.weight(1f),
                                        )
                                        TextButton(onClick = onConfigure) {
                                            Text(
                                                text = stringResource(R.string.sentence_settings),
                                                style = SrtTypography.LabelSm,
                                                fontWeight = FontWeight.SemiBold,
                                            )
                                        }
                                    }
                                }
                            }
                        }

                        if (entries.isEmpty() && partnerReplies.isEmpty()) {
                            item(key = "empty") {
                                val ruleColor = MaterialTheme.colorScheme.outlineVariant
                                Box(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(vertical = 4.dp)
                                        .drawBehind {
                                            val ruleWidth = 3.dp.toPx()
                                            val padY = 2.dp.toPx()
                                            val ruleHeight = (size.height - padY * 2f).coerceAtLeast(0f)
                                            drawRoundRect(
                                                color = ruleColor,
                                                topLeft = Offset(0f, padY),
                                                size = Size(ruleWidth, ruleHeight),
                                                cornerRadius = CornerRadius(ruleWidth * 0.5f, ruleWidth * 0.5f),
                                            )
                                        }
                                        .padding(start = 15.dp),
                                ) {
                                    Text(
                                        text = stringResource(R.string.sentence_placeholder),
                                        style = SrtTypography.BodyMd,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        modifier = Modifier.fillMaxWidth(),
                                    )
                                }
                            }
                        }

                        items(timelineItems, key = { it.key }) { item ->
                            when (item) {
                                is TranscriptFeedItem.Entry -> {
                                    val index = item.index
                                    val entry = item.entry
                                    val isLatestCompleted = entry.status == SentenceStatus.Complete && entry.id == latestCompletedId
                                    val dist = completedRankById[entry.id] ?: 0
                                    val targetHistoryAlpha = when {
                                        isLatestCompleted -> 1f
                                        isExpanded -> 0.90f
                                        dist == 1 -> 0.72f
                                        dist == 2 -> 0.34f
                                        else -> 0.18f
                                    }
                                    val historyAlphaState = animateFloatAsState(
                                        targetValue = targetHistoryAlpha,
                                        animationSpec = tween(220, easing = SrtMotion.StandardEasing),
                                        label = "history-alpha",
                                    )
                                    val bookmarkAlphaState = animateFloatAsState(
                                        targetValue = if (isLatestCompleted) 1f else 0f,
                                        animationSpec = tween(200, easing = SrtMotion.StandardEasing),
                                        label = "bookmark-alpha",
                                    )
                                    val primaryColor = MaterialTheme.colorScheme.primary
                                    val sentenceTextColor by animateColorAsState(
                                        targetValue = if (isLatestCompleted) {
                                            MaterialTheme.colorScheme.onSurface
                                        } else {
                                            MaterialTheme.colorScheme.onSurfaceVariant
                                        },
                                        animationSpec = tween(220, easing = SrtMotion.StandardEasing),
                                        label = "sentence-color",
                                    )
                                    // Smooth GPU settle scale when the latest hero sentence steps down into history.
                                    var wasLatestCompleted by remember(entry.id) { mutableStateOf(isLatestCompleted) }
                                    val demoteScale = remember(entry.id) { Animatable(1f) }
                                    LaunchedEffect(isLatestCompleted, reducedMotion) {
                                        if (wasLatestCompleted && !isLatestCompleted && !reducedMotion) {
                                            demoteScale.snapTo(1.12f)
                                            demoteScale.animateTo(1f, SrtMotion.SpatialSpring)
                                        } else if (reducedMotion) {
                                            demoteScale.snapTo(1f)
                                        }
                                        wasLatestCompleted = isLatestCompleted
                                    }

                                    Column(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .animateItem(
                                                fadeInSpec = tween(200, easing = SrtMotion.EmphasizedDecelerateEasing),
                                                placementSpec = SrtMotion.PlacementSpring,
                                                fadeOutSpec = tween(140),
                                            ),
                                    ) {
                                        AnimatedContent(
                                            targetState = entry.status,
                                            transitionSpec = {
                                                if (reducedMotion) {
                                                    (fadeIn(tween(0)) togetherWith fadeOut(tween(0)))
                                                        .using(SizeTransform(clip = false) { _, _ -> tween(0) })
                                                } else {
                                                    (fadeIn(tween(200, easing = SrtMotion.EmphasizedDecelerateEasing)) +
                                                        slideInVertically(tween(220, easing = SrtMotion.EmphasizedDecelerateEasing)) { it / 10 }) togetherWith
                                                        fadeOut(tween(120, easing = SrtMotion.EmphasizedAccelerateEasing)) using
                                                        SizeTransform(clip = false) { _, _ -> SrtMotion.SizeSpring }
                                                }
                                            },
                                            label = "sentence-status",
                                        ) { status ->
                                            when (status) {
                                            SentenceStatus.Complete -> {
                                                val menuOpen = activeSentenceMenuId == entry.id
                                                Column(modifier = Modifier.fillMaxWidth()) {
                                                Row(
                                                    modifier = Modifier
                                                        .fillMaxWidth()
                                                        .combinedClickable(
                                                            onClick = {
                                                                activeSentenceMenuId = if (menuOpen) null else entry.id
                                                            },
                                                            onLongClick = {
                                                                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                                                activeSentenceMenuId = entry.id
                                                            },
                                                        )
                                                        .drawBehind {
                                                            val ruleAlpha = bookmarkAlphaState.value
                                                            if (ruleAlpha > 0.01f) {
                                                                val ruleWidth = 3.dp.toPx()
                                                                val padY = 6.dp.toPx()
                                                                val ruleHeight = (size.height - padY * 2f).coerceAtLeast(0f)
                                                                drawRoundRect(
                                                                    color = primaryColor.copy(alpha = ruleAlpha),
                                                                    topLeft = Offset(0f, padY),
                                                                    size = Size(ruleWidth, ruleHeight),
                                                                    cornerRadius = CornerRadius(ruleWidth * 0.5f, ruleWidth * 0.5f),
                                                                )
                                                            }
                                                        }
                                                        .padding(
                                                            top = if (isLatestCompleted) 4.dp else 2.dp,
                                                            bottom = if (isLatestCompleted) 4.dp else 2.dp,
                                                        ),
                                                    verticalAlignment = Alignment.Top,
                                                ) {
                                                    SelectionContainer(
                                                        modifier = Modifier
                                                            .weight(1f)
                                                            .layout { measurable, constraints ->
                                                                val indentPx = (15.dp.toPx() * bookmarkAlphaState.value)
                                                                    .roundToInt()
                                                                    .coerceIn(0, constraints.maxWidth)
                                                                val innerMaxW = (constraints.maxWidth - indentPx).coerceAtLeast(0)
                                                                val innerMinW = (constraints.minWidth - indentPx).coerceIn(0, innerMaxW)
                                                                val placeable = measurable.measure(
                                                                    constraints.copy(minWidth = innerMinW, maxWidth = innerMaxW),
                                                                )
                                                                layout(placeable.width + indentPx, placeable.height) {
                                                                    placeable.place(indentPx, 0)
                                                                }
                                                            }
                                                            .graphicsLayer {
                                                                alpha = historyAlphaState.value
                                                                val ds = demoteScale.value
                                                                if (ds != 1f) {
                                                                    scaleX = ds
                                                                    scaleY = ds
                                                                    transformOrigin = TransformOrigin(0f, 0.5f)
                                                                }
                                                            },
                                                    ) {
                                                        Text(
                                                            text = entry.text,
                                                            style = if (isLatestCompleted) {
                                                                SrtTypography.TranscriptHero.copy(
                                                                    fontSize = heroFontSize,
                                                                    lineHeight = heroFontSize * 1.42f,
                                                                )
                                                            } else {
                                                                SrtTypography.TranscriptHistory
                                                            },
                                                            color = sentenceTextColor,
                                                            modifier = Modifier
                                                                .fillMaxWidth()
                                                                .semantics {
                                                                    if (isLatestCompleted) {
                                                                        liveRegion = LiveRegionMode.Polite
                                                                    }
                                                                },
                                                        )
                                                    }
                                                    IconButton(
                                                        onClick = {
                                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                            activeSentenceMenuId = if (menuOpen) null else entry.id
                                                        },
                                                        modifier = Modifier.defaultMinSize(
                                                            minWidth = SrtDimens.MinTouchTarget,
                                                            minHeight = SrtDimens.MinTouchTarget,
                                                        ),
                                                    ) {
                                                        Icon(
                                                            imageVector = Icons.Default.MoreHoriz,
                                                            contentDescription = stringResource(R.string.sentence_actions_more),
                                                            tint = MaterialTheme.colorScheme.onSurfaceVariant.copy(
                                                                alpha = if (menuOpen || isLatestCompleted) 0.78f else 0.45f,
                                                            ),
                                                            modifier = Modifier.size(18.dp),
                                                        )
                                                    }
                                                }

                                                AnimatedVisibility(
                                                    visible = menuOpen,
                                                    enter = fadeIn(tween(150, easing = SrtMotion.EmphasizedDecelerateEasing)) +
                                                        expandVertically(tween(180, easing = SrtMotion.EmphasizedDecelerateEasing)),
                                                    exit = fadeOut(tween(120, easing = SrtMotion.EmphasizedAccelerateEasing)) +
                                                        shrinkVertically(tween(150, easing = SrtMotion.EmphasizedAccelerateEasing)),
                                                ) {
                                                    Row(
                                                        modifier = Modifier
                                                            .padding(
                                                                start = if (isLatestCompleted) 15.dp else 0.dp,
                                                                top = 2.dp,
                                                                bottom = 6.dp,
                                                            ),
                                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                                    ) {
                                                        SentenceActionChip(
                                                            label = stringResource(R.string.sentence_action_speak),
                                                            onClick = {
                                                                onSpeakSentence(entry.text)
                                                                activeSentenceMenuId = null
                                                            },
                                                        )
                                                        SentenceActionChip(
                                                            label = stringResource(R.string.sentence_action_zoom),
                                                            onClick = {
                                                                onOpenFaceToFace(entry.text, FaceToFaceTab.Translation)
                                                                activeSentenceMenuId = null
                                                            },
                                                        )
                                                        SentenceActionChip(
                                                            label = stringResource(R.string.sentence_action_copy),
                                                            onClick = {
                                                                clipboard.setText(AnnotatedString(entry.text))
                                                                copiedTick += 1
                                                                activeSentenceMenuId = null
                                                            },
                                                        )
                                                    }
                                                }
                                                }
                                            }

                                            SentenceStatus.Queued, SentenceStatus.Translating -> {
                                                Surface(
                                                    color = extended.processingBg,
                                                    shape = SrtShapes.Md,
                                                    border = BorderStroke(
                                                        1.dp,
                                                        MaterialTheme.colorScheme.secondary.copy(alpha = 0.22f),
                                                    ),
                                                    modifier = Modifier
                                                        .fillMaxWidth()
                                                        .clip(SrtShapes.Md)
                                                        .shimmerSweep(
                                                            enabled = status == SentenceStatus.Translating,
                                                            highlightColor = MaterialTheme.colorScheme.secondary,
                                                        ),
                                                ) {
                                                    Row(
                                                        modifier = Modifier
                                                            .fillMaxWidth()
                                                            .padding(horizontal = 12.dp, vertical = 9.dp),
                                                        verticalAlignment = Alignment.CenterVertically,
                                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                                    ) {
                                                        if (status == SentenceStatus.Translating) {
                                                            TranslationMotion(
                                                                TranslationMotion.Waveform,
                                                                Modifier.size(26.dp),
                                                                loop = true,
                                                            )
                                                        } else {
                                                            CircularProgressIndicator(
                                                                modifier = Modifier.size(16.dp),
                                                                strokeWidth = 2.dp,
                                                                color = MaterialTheme.colorScheme.secondary,
                                                            )
                                                        }
                                                        Text(
                                                            text = stringResource(
                                                                if (status == SentenceStatus.Queued) {
                                                                    R.string.sentence_queued
                                                                } else {
                                                                    R.string.sentence_generating
                                                                },
                                                                index + 1,
                                                            ),
                                                            style = SrtTypography.BodySm,
                                                            fontWeight = FontWeight.Medium,
                                                            color = extended.processingInk,
                                                            modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                                                        )
                                                    }
                                                }
                                            }

                                            SentenceStatus.Failed -> {
                                                val retryable = isRetryableFailure(entry.failure)
                                                Surface(
                                                    color = MaterialTheme.colorScheme.errorContainer,
                                                    shape = SrtShapes.Md,
                                                    border = BorderStroke(
                                                        1.dp,
                                                        MaterialTheme.colorScheme.error.copy(alpha = 0.28f),
                                                    ),
                                                ) {
                                                    Row(
                                                        modifier = Modifier
                                                            .fillMaxWidth()
                                                            .padding(
                                                                start = 12.dp,
                                                                end = if (retryable) 6.dp else 12.dp,
                                                                top = 6.dp,
                                                                bottom = 6.dp,
                                                            ),
                                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                                        verticalAlignment = Alignment.CenterVertically,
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
                                                            style = SrtTypography.BodySm,
                                                            modifier = Modifier
                                                                .weight(1f)
                                                                .padding(vertical = 4.dp),
                                                        )
                                                        if (retryable) {
                                                            TextButton(
                                                                onClick = {
                                                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                                    onRetry()
                                                                },
                                                                modifier = Modifier.heightIn(min = SrtDimens.MinTouchTarget),
                                                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                                                            ) {
                                                                Text(
                                                                    text = stringResource(R.string.sentence_retry_action),
                                                                    style = SrtTypography.LabelSm,
                                                                    fontWeight = FontWeight.SemiBold,
                                                                    color = MaterialTheme.colorScheme.error,
                                                                )
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        }
                                    }
                                }

                                is TranscriptFeedItem.Partner -> {
                                    val reply = item.reply
                                    val isLocalTyped = !reply.fromFlippedSide
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .animateItem(
                                                fadeInSpec = tween(180, easing = SrtMotion.EmphasizedDecelerateEasing),
                                                placementSpec = SrtMotion.PlacementSpring,
                                                fadeOutSpec = tween(140),
                                            ),
                                        horizontalArrangement = Arrangement.End,
                                    ) {
                                        Surface(
                                            color = if (isLocalTyped) {
                                                MaterialTheme.colorScheme.primaryContainer
                                            } else {
                                                extended.partnerBubbleBg
                                            },
                                            shape = SrtShapes.Md,
                                            border = BorderStroke(
                                                1.dp,
                                                if (isLocalTyped) {
                                                    MaterialTheme.colorScheme.primary.copy(alpha = 0.22f)
                                                } else {
                                                    MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.7f)
                                                },
                                            ),
                                        ) {
                                            Text(
                                                text = reply.text,
                                                style = SrtTypography.BodyMd,
                                                color = if (isLocalTyped) {
                                                    MaterialTheme.colorScheme.onPrimaryContainer
                                                } else {
                                                    extended.partnerBubbleInk
                                                },
                                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                                            )
                                        }
                                    }
                                }
                            }
                        }

                        if (notice.isNotBlank()) {
                            item(key = "notice") {
                                Surface(
                                    color = extended.paperSubtle,
                                    shape = SrtShapes.Md,
                                ) {
                                    Text(
                                        text = notice,
                                        style = SrtTypography.BodySm,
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

                    // Compact 30dp top paper fade mask drawn only when alpha > 0 (zero idle overdraw)
                    val paperStageColor = extended.paperStage
                    Box(
                        modifier = Modifier
                            .align(Alignment.TopCenter)
                            .fillMaxWidth()
                            .height(30.dp)
                            .drawWithCache {
                                val fadeBrush = Brush.verticalGradient(
                                    colors = listOf(
                                        paperStageColor,
                                        paperStageColor.copy(alpha = 0f),
                                    ),
                                )
                                onDrawBehind {
                                    val a = topFadeAlphaState.value
                                    if (a > 0.01f) {
                                        drawRect(brush = fadeBrush, alpha = a)
                                    }
                                }
                            },
                    )

                    // Transient copied badge
                    androidx.compose.animation.AnimatedVisibility(
                        visible = showCopiedFeedback,
                        enter = fadeIn(tween(140)) + scaleIn(initialScale = 0.85f, animationSpec = SrtMotion.SnappySpring),
                        exit = fadeOut(tween(180)),
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(top = 2.dp),
                    ) {
                        Surface(
                            color = MaterialTheme.colorScheme.primaryContainer,
                            shape = SrtShapes.Pill,
                        ) {
                            Text(
                                text = stringResource(R.string.sentence_copied),
                                color = MaterialTheme.colorScheme.onPrimaryContainer,
                                style = SrtTypography.LabelSm,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                            )
                        }
                    }
                }

                // Single-hand Thumb Action Dock: Shutter CTA + 4 unambiguous 48dp Ghost Dock icons
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    SrtShutterButton(
                        text = stringResource(R.string.sentence_finish),
                        enabled = canFinish,
                        readinessProgress = bufferedFrameRatio,
                        readinessProgressState = bufferedFrameRatioState,
                        onClick = onFinish,
                        compact = compact,
                        modifier = Modifier.weight(1f),
                    )

                    SrtGhostDockButton(
                        icon = if (isMuted) Icons.AutoMirrored.Filled.VolumeOff else Icons.AutoMirrored.Filled.VolumeUp,
                        contentDescriptionText = stringResource(
                            if (isMuted) R.string.dock_tts_unmute else R.string.dock_tts_mute,
                        ),
                        onClick = onToggleMute,
                        active = !isMuted,
                        badgeDot = !isMuted,
                        isSpeaking = isSpeaking && !isMuted,
                        shakeTriggerKey = muteShakeTick,
                    )

                    SrtGhostDockButton(
                        icon = Icons.Default.OpenInFull,
                        contentDescriptionText = stringResource(R.string.dock_face_to_face),
                        onClick = {
                            onOpenFaceToFace(
                                latestCompleted?.text,
                                FaceToFaceTab.Translation,
                            )
                        },
                    )

                    SrtGhostDockButton(
                        icon = if (showCopiedFeedback) Icons.Default.Check else Icons.Default.ContentCopy,
                        contentDescriptionText = stringResource(R.string.sentence_copy),
                        enabled = transcript.isNotBlank(),
                        active = showCopiedFeedback,
                        onClick = {
                            clipboard.setText(AnnotatedString(transcript))
                            copiedTick += 1
                        },
                    )

                    SrtGhostDockButton(
                        icon = Icons.Default.DeleteOutline,
                        contentDescriptionText = stringResource(R.string.sentence_clear),
                        enabled = clearEnabled,
                        dangerArmed = confirmClearTwice && clearArmed,
                        armedLabel = if (confirmClearTwice && clearArmed) stringResource(R.string.dock_clear_arm) else null,
                        onClick = {
                            if (confirmClearTwice && !clearArmed) {
                                clearArmed = true
                            } else {
                                clearArmed = false
                                onClear()
                            }
                        },
                    )
                }
            }
    }

    val content: @Composable () -> Unit = {
        if (compactOverride != null) {
            body(compactOverride)
        } else {
            BoxWithConstraints {
                body(maxHeight < 210.dp)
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
            color = extended.paperStage,
            border = BorderStroke(1.dp, extended.stageTopBorder),
        ) {
            content()
        }
    }
}

private sealed interface TranscriptFeedItem {
    val key: String

    data class Entry(val index: Int, val entry: SentenceEntry) : TranscriptFeedItem {
        override val key: String = "entry_${entry.id}"
    }

    data class Partner(val reply: PartnerReplyTurn) : TranscriptFeedItem {
        override val key: String = "partner_${reply.id}"
    }
}

private fun buildTranscriptTimeline(
    entries: List<SentenceEntry>,
    partnerReplies: List<PartnerReplyTurn>,
): List<TranscriptFeedItem> {
    if (partnerReplies.isEmpty()) {
        return entries.mapIndexed { index, entry -> TranscriptFeedItem.Entry(index, entry) }
    }
    val entryIds = entries.mapTo(HashSet()) { it.id }
    val repliesByAnchor = partnerReplies.groupBy { it.afterEntryId }
    val result = ArrayList<TranscriptFeedItem>(entries.size + partnerReplies.size)

    // Replies sent before any sign entry existed
    repliesByAnchor[null]?.forEach { result.add(TranscriptFeedItem.Partner(it)) }

    entries.forEachIndexed { index, entry ->
        result.add(TranscriptFeedItem.Entry(index, entry))
        repliesByAnchor[entry.id]?.forEach { result.add(TranscriptFeedItem.Partner(it)) }
    }

    // Any orphaned reply whose anchor entry is no longer present stays at the bottom
    partnerReplies.forEach { reply ->
        val anchor = reply.afterEntryId
        if (anchor != null && anchor !in entryIds) {
            result.add(TranscriptFeedItem.Partner(reply))
        }
    }
    return result
}

@Composable
private fun SentenceActionChip(
    label: String,
    onClick: () -> Unit,
) {
    val extended = SrtTheme.colors
    Surface(
        onClick = onClick,
        color = extended.paperSubtle,
        shape = SrtShapes.Chip,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
        modifier = Modifier.heightIn(min = SrtDimens.MinTouchTarget),
    ) {
        Box(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
            contentAlignment = Alignment.Center,
        ) {
            Text(
                text = label,
                style = SrtTypography.LabelSm,
                color = MaterialTheme.colorScheme.onSurface,
            )
        }
    }
}

private fun isRetryableFailure(failure: SentenceFailure?): Boolean = when (failure) {
    SentenceFailure.Network,
    SentenceFailure.Timeout,
    SentenceFailure.RateLimited,
    SentenceFailure.Server,
    SentenceFailure.QueueFull,
    SentenceFailure.InvalidResponse,
    SentenceFailure.LocalGenerationError,
    null,
    -> true
    SentenceFailure.NotConfigured,
    SentenceFailure.InvalidConfiguration,
    SentenceFailure.Authentication,
    SentenceFailure.LocalModelUnavailable,
    SentenceFailure.InputTooLong,
    SentenceFailure.AmbiguousRecognition,
    SentenceFailure.UnsafeTranslation,
    -> false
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
    SentenceFailure.Network, null -> R.string.sentence_network_error
}
