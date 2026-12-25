package com.example.srt_app.ui

import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.displayCutoutPadding
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsTopHeight
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.FlipCameraAndroid
import androidx.compose.material.icons.filled.PanTool
import androidx.compose.material.icons.filled.Person
import androidx.compose.material.icons.filled.VideocamOff
import androidx.compose.material.icons.filled.Visibility
import androidx.compose.material.icons.filled.VisibilityOff
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.State
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.layout
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.view.doOnLayout
import com.example.srt_app.R
import com.example.srt_app.ml.DEPLOYED_OUTPUT_LANGUAGE
import com.example.srt_app.ml.DEPLOYED_SIGN_LANGUAGE
import com.example.srt_app.ml.LiveFramingHint
import com.example.srt_app.ml.NormalizedPoint
import com.example.srt_app.ml.SentenceEntry
import com.example.srt_app.ml.SentenceGenerationMode
import com.example.srt_app.ml.SentenceStatus
import com.example.srt_app.ui.components.SrtViewfinderPill
import com.example.srt_app.ui.theme.CameraPillBg
import com.example.srt_app.ui.theme.CameraPillBorder
import com.example.srt_app.ui.theme.SkeletonActive
import com.example.srt_app.ui.theme.SkeletonHand
import com.example.srt_app.ui.theme.SrtDimens
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.ui.theme.SrtTheme
import com.example.srt_app.ui.theme.SrtTypography
import com.example.srt_app.ui.theme.ViewfinderBg
import com.example.srt_app.ui.theme.ViewfinderInk
import com.example.srt_app.utils.CommunicationCardData
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

private val SkeletonHaloColor = ViewfinderBg.copy(alpha = 0.72f)
private val SkeletonBoneColor = SkeletonHand.copy(alpha = 0.94f)
private val SkeletonTipHaloColor = ViewfinderBg.copy(alpha = 0.85f)
private val SkeletonJointHaloColor = ViewfinderBg.copy(alpha = 0.78f)
private val ViewfinderShadowColor = ViewfinderBg.copy(alpha = 0.65f)

private val HandConnectionPairs: IntArray by lazy(LazyThreadSafetyMode.NONE) {
    val connections = HandLandmarker.HAND_CONNECTIONS
    IntArray(connections.size * 2).also { out ->
        var idx = 0
        for (c in connections) {
            out[idx++] = c.start()
            out[idx++] = c.end()
        }
    }
}

private fun isFingertip(index: Int): Boolean =
    index == 4 || index == 8 || index == 12 || index == 16 || index == 20

data class FocusTapIndicator(
    val xPx: Float,
    val yPx: Float,
    val id: Long,
)

data class SkeletonOverlayFrame(
    val handLandmarks: List<List<NormalizedPoint>>? = null,
    val inputWidth: Int = 0,
    val inputHeight: Int = 0,
    val rotationDegrees: Int = 0,
    val cropLeft: Int = 0,
    val cropTop: Int = 0,
    val cropRight: Int = 0,
    val cropBottom: Int = 0,
)

@Composable
fun SRTScreen(
    translationResult: String,
    translationCandidate: String = "",
    translationNotice: String = "",
    onStartCamera: (PreviewView) -> Unit,
    onNavigateToProfile: () -> Unit,
    onFlipCamera: () -> Unit = {},
    showSkeleton: Boolean = true,
    handLandmarks: List<List<NormalizedPoint>>? = null,
    analysisInputWidth: Int = 0,
    analysisInputHeight: Int = 0,
    analysisRotationDegrees: Int = 0,
    analysisCropLeft: Int = 0,
    analysisCropTop: Int = 0,
    analysisCropRight: Int = 0,
    analysisCropBottom: Int = 0,
    skeletonOverlayState: State<SkeletonOverlayFrame>? = null,
    isFrontCamera: Boolean = false,
    signLanguage: String = DEPLOYED_SIGN_LANGUAGE,
    outputLanguage: String = DEPLOYED_OUTPUT_LANGUAGE,
    textSize: String = "AA",
    sentenceEntries: List<SentenceEntry> = emptyList(),
    sentenceConfigured: Boolean = false,
    canFinishSentence: Boolean = false,
    onFinishSentence: () -> Unit = {},
    onRetrySentences: () -> Unit = {},
    onClearConversation: () -> Unit = {},
    onConfigureSentences: () -> Unit = {},
    isDecoding: Boolean = false,
    sentenceMode: SentenceGenerationMode = SentenceGenerationMode.Offline,
    bufferedFrameRatio: Float = 0f,
    isMuted: Boolean = false,
    onToggleMute: () -> Unit = {},
    onToggleSkeleton: () -> Unit = {},
    onSpeakSentence: (String) -> Unit = {},
    communicationCard: CommunicationCardData = CommunicationCardData("", "", ""),
    hasCameraPermission: Boolean = true,
    onRequestCameraPermission: () -> Unit = {},
    flashOnTranslation: Boolean = false,
    confirmClearTwice: Boolean = false,
    displayDuration: String = "5s",
    onDismissNotice: () -> Unit = {},
    partnerReplies: List<PartnerReplyTurn>? = null,
    onPartnerReply: ((String) -> Unit)? = null,
    onSendChatMessage: ((text: String, fromFlippedSide: Boolean) -> Unit)? = null,
    onFaceToFaceOpenChange: (Boolean) -> Unit = {},
    bufferedFrameRatioState: State<Float>? = null,
    isSpeaking: Boolean = false,
    focusTapIndicator: FocusTapIndicator? = null,
    framingHint: LiveFramingHint = LiveFramingHint.GOOD,
) {
    val extended = SrtTheme.colors
    val reducedMotion = rememberReducedMotion()
    val scope = rememberCoroutineScope()
    var stageExpanded by rememberSaveable { mutableStateOf(false) }
    var faceToFaceOpen by rememberSaveable { mutableStateOf(false) }
    var faceToFaceText by rememberSaveable { mutableStateOf("") }
    var localPartnerReplies by remember { mutableStateOf<List<PartnerReplyTurn>>(emptyList()) }
    var nextReplyId by remember { mutableStateOf(1L) }

    LaunchedEffect(faceToFaceOpen) {
        onFaceToFaceOpenChange(faceToFaceOpen)
    }
    androidx.compose.runtime.DisposableEffect(Unit) {
        onDispose { onFaceToFaceOpenChange(false) }
    }

    val effectivePartnerReplies = partnerReplies ?: localPartnerReplies
    val handleSendChatMessage: (String, Boolean) -> Unit = { replyText, fromFlipped ->
        when {
            onSendChatMessage != null -> onSendChatMessage(replyText, fromFlipped)
            onPartnerReply != null -> onPartnerReply(replyText)
            else -> {
                val anchorId = sentenceEntries.lastOrNull()?.id
                localPartnerReplies = localPartnerReplies + PartnerReplyTurn(
                    id = nextReplyId++,
                    text = replyText,
                    afterEntryId = anchorId,
                    fromFlippedSide = fromFlipped,
                )
            }
        }
    }

    // Apply live notice / gloss auto-dismiss duration ("3s" | "5s" | "10s" | "always"); finalized sentences always persist.
    val autoDismissMs = remember(displayDuration) {
        when (displayDuration) {
            "3s" -> 3_000L
            "5s" -> 5_000L
            "10s" -> 10_000L
            else -> null
        }
    }
    var visibleNotice by remember { mutableStateOf(translationNotice) }
    LaunchedEffect(translationNotice, autoDismissMs) {
        visibleNotice = translationNotice
        if (translationNotice.isNotBlank() && autoDismissMs != null) {
            delay(autoDismissMs)
            visibleNotice = ""
            onDismissNotice()
        }
    }

    var visibleGloss by remember { mutableStateOf(translationCandidate) }
    LaunchedEffect(translationCandidate, autoDismissMs) {
        visibleGloss = translationCandidate
        if (translationCandidate.isNotBlank() && autoDismissMs != null) {
            delay(autoDismissMs)
            visibleGloss = ""
        }
    }

    val hasHand by remember(skeletonOverlayState, handLandmarks) {
        derivedStateOf {
            val activeLandmarks = skeletonOverlayState?.value?.handLandmarks ?: handLandmarks
            activeLandmarks?.isNotEmpty() == true
        }
    }

    val uiModel = translatorUiModel(
        hasHand = hasHand,
        translation = translationResult,
        candidate = visibleGloss,
        notice = visibleNotice,
        isGenerating = isDecoding || sentenceEntries.any {
            it.status == SentenceStatus.Queued || it.status == SentenceStatus.Translating
        },
        hasFailure = sentenceEntries.any { it.status == SentenceStatus.Failed },
    )

    val latestCompleteText = remember(sentenceEntries) {
        sentenceEntries.lastOrNull { it.status == SentenceStatus.Complete }?.text.orEmpty()
    }

    // Soft rim flash feedback only when a NEW sentence completes (never on screen re-entry)
    val completionFlash = remember { Animatable(0f) }
    val completedCount = remember(sentenceEntries) {
        sentenceEntries.count { it.status == SentenceStatus.Complete }
    }
    var previousCompletedCount by remember { mutableIntStateOf(completedCount) }
    LaunchedEffect(completedCount, flashOnTranslation, reducedMotion) {
        val newlyCompleted = completedCount > previousCompletedCount
        previousCompletedCount = completedCount
        if (newlyCompleted && flashOnTranslation && !reducedMotion) {
            completionFlash.snapTo(1f)
            completionFlash.animateTo(0f, tween(520, easing = SrtMotion.EmphasizedDecelerateEasing))
        } else if (reducedMotion) {
            completionFlash.snapTo(0f)
        }
    }

    Box(modifier = Modifier.fillMaxSize().background(ViewfinderBg)) {
        BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
            val screenHeight = maxHeight
            val landscape = maxWidth > screenHeight && maxWidth >= 600.dp
            val density = LocalDensity.current
            val modalOpen = faceToFaceOpen

            if (landscape) {
                Row(modifier = Modifier.fillMaxSize()) {
                    OpticalViewfinderPane(
                        modifier = Modifier
                            .weight(0.48f)
                            .fillMaxHeight(),
                        hasCameraPermission = hasCameraPermission,
                        onStartCamera = onStartCamera,
                        onRequestCameraPermission = onRequestCameraPermission,
                        showSkeleton = showSkeleton && !modalOpen,
                        skeletonOverlayState = skeletonOverlayState,
                        handLandmarks = handLandmarks,
                        analysisInputWidth = analysisInputWidth,
                        analysisInputHeight = analysisInputHeight,
                        analysisRotationDegrees = analysisRotationDegrees,
                        analysisCropLeft = analysisCropLeft,
                        analysisCropTop = analysisCropTop,
                        analysisCropRight = analysisCropRight,
                        analysisCropBottom = analysisCropBottom,
                        isFrontCamera = isFrontCamera,
                        phase = uiModel.phase,
                        sentenceMode = sentenceMode,
                        liveGloss = visibleGloss,
                        showGuide = !modalOpen && screenHeight >= 360.dp,
                        showHint = uiModel.phase == RecognitionPhase.WaitingForHand && sentenceEntries.isEmpty(),
                        framingHint = framingHint,
                        guideAlphaProvider = { 1f },
                        completionFlashProvider = { completionFlash.value },
                        focusTapIndicator = focusTapIndicator,
                        onConfigureSentences = onConfigureSentences,
                        onToggleSkeleton = onToggleSkeleton,
                        onFlipCamera = onFlipCamera,
                        onNavigateToProfile = onNavigateToProfile,
                    )

                    Surface(
                        modifier = Modifier
                            .weight(0.52f)
                            .fillMaxHeight(),
                        color = extended.paperStage,
                        border = BorderStroke(1.dp, extended.stageTopBorder),
                    ) {
                        Box(modifier = Modifier.fillMaxSize()) {
                            SentenceTranscriptPanel(
                                entries = sentenceEntries,
                                notice = visibleNotice,
                                configured = sentenceConfigured,
                                textSize = textSize,
                                canFinish = canFinishSentence,
                                canClear = isDecoding || hasHand,
                                onFinish = onFinishSentence,
                                onRetry = onRetrySentences,
                                onClear = {
                                    localPartnerReplies = emptyList()
                                    onClearConversation()
                                },
                                onConfigure = onConfigureSentences,
                                embedded = true,
                                partnerReplies = effectivePartnerReplies,
                                bufferedFrameRatio = bufferedFrameRatio,
                                bufferedFrameRatioState = bufferedFrameRatioState,
                                isMuted = isMuted,
                                isSpeaking = isSpeaking,
                                onToggleMute = onToggleMute,
                                onOpenFaceToFace = { text, _ ->
                                    faceToFaceText = text ?: latestCompleteText
                                    faceToFaceOpen = true
                                },
                                onSpeakSentence = onSpeakSentence,
                                confirmClearTwice = confirmClearTwice,
                                showCardShortcut = hasCameraPermission,
                                applyLandscapeSafeTopPadding = true,
                                compactOverride = screenHeight < 210.dp,
                                modifier = Modifier.fillMaxSize(),
                            )
                            // Protect white system status bar icons on light right paper pane in landscape
                            if (!extended.isDark) {
                                Box(
                                    modifier = Modifier
                                        .align(Alignment.TopCenter)
                                        .fillMaxWidth()
                                        .windowInsetsTopHeight(WindowInsets.statusBars)
                                        .background(
                                            Brush.verticalGradient(
                                                colors = listOf(
                                                    Color.Black.copy(alpha = 0.42f),
                                                    Color.Transparent,
                                                ),
                                            ),
                                        ),
                                )
                            }
                        }
                    }
                }
            } else {
                // Keep OpticalViewfinderPane at a stable collapsed height so CameraX SurfaceView
                // never resizes frame-by-frame during paper stage expansion or interactive drags.
                val collapsedStageHeight = if (screenHeight < 480.dp) {
                    (screenHeight * 0.64f).coerceAtLeast(216.dp)
                } else {
                    (screenHeight * 0.34f).coerceIn(228.dp, 320.dp)
                }
                val expandedStageHeight = if (screenHeight < 480.dp) {
                    collapsedStageHeight
                } else {
                    (screenHeight * 0.64f).coerceAtLeast(320.dp)
                }
                val collapsedPx = with(density) { collapsedStageHeight.toPx() }
                val expandedPx = with(density) { expandedStageHeight.toPx() }.coerceAtLeast(collapsedPx)
                val stageHeightPx = remember { Animatable(if (stageExpanded) expandedPx else collapsedPx) }
                var isDraggingStage by remember { mutableStateOf(false) }
                var pendingSettleVelocity by remember { mutableFloatStateOf(0f) }
                var settleVersion by remember { mutableIntStateOf(0) }

                val latestCollapsedPx by rememberUpdatedState(collapsedPx)
                val latestExpandedPx by rememberUpdatedState(expandedPx)
                val latestReducedMotion by rememberUpdatedState(reducedMotion)

                // Single authoritative animation owner for stageHeightPx so drag-release velocity
                // is never cancelled by a competing LaunchedEffect.
                LaunchedEffect(stageExpanded, settleVersion, collapsedPx, expandedPx, reducedMotion) {
                    if (!isDraggingStage) {
                        val targetPx = if (stageExpanded) expandedPx else collapsedPx
                        val initialVelocity = pendingSettleVelocity
                        pendingSettleVelocity = 0f
                        if (reducedMotion || expandedPx <= collapsedPx + 1f) {
                            stageHeightPx.snapTo(targetPx)
                        } else {
                            stageHeightPx.animateTo(
                                targetValue = targetPx,
                                initialVelocity = initialVelocity,
                                animationSpec = SrtMotion.SpatialSpring,
                            )
                        }
                    }
                }

                // Stable callbacks so pointerInput never resets mid-drag on unrelated recompositions.
                val onStageDragDeltaStable = remember(stageHeightPx) {
                    { dragDeltaPx: Float ->
                        val minPx = latestCollapsedPx
                        val maxPx = latestExpandedPx
                        if (maxPx > minPx + 1f) {
                            isDraggingStage = true
                            val nextHeight = (stageHeightPx.value - dragDeltaPx).coerceIn(minPx, maxPx)
                            scope.launch { stageHeightPx.snapTo(nextHeight) }
                        }
                    }
                }
                val onStageDragEndStable = remember(stageHeightPx) {
                    { velocityPxPerSec: Float ->
                        val minPx = latestCollapsedPx
                        val maxPx = latestExpandedPx
                        if (maxPx > minPx + 1f) {
                            val span = maxPx - minPx
                            val fraction = (stageHeightPx.value - minPx) / span
                            val shouldExpand = when {
                                velocityPxPerSec < -420f -> true
                                velocityPxPerSec > 420f -> false
                                else -> fraction >= 0.45f
                            }
                            pendingSettleVelocity = if (latestReducedMotion) 0f else -velocityPxPerSec
                            stageExpanded = shouldExpand
                            isDraggingStage = false
                            settleVersion += 1
                        } else {
                            isDraggingStage = false
                        }
                    }
                }

                val viewfinderHeight = (screenHeight - collapsedStageHeight).coerceAtLeast(120.dp)
                val scrimInteraction = remember { MutableInteractionSource() }

                Box(modifier = Modifier.fillMaxSize()) {
                    OpticalViewfinderPane(
                        modifier = Modifier
                            .align(Alignment.TopCenter)
                            .fillMaxWidth()
                            .height(viewfinderHeight),
                        hasCameraPermission = hasCameraPermission,
                        onStartCamera = onStartCamera,
                        onRequestCameraPermission = onRequestCameraPermission,
                        showSkeleton = showSkeleton && !modalOpen,
                        skeletonOverlayState = skeletonOverlayState,
                        handLandmarks = handLandmarks,
                        analysisInputWidth = analysisInputWidth,
                        analysisInputHeight = analysisInputHeight,
                        analysisRotationDegrees = analysisRotationDegrees,
                        analysisCropLeft = analysisCropLeft,
                        analysisCropTop = analysisCropTop,
                        analysisCropRight = analysisCropRight,
                        analysisCropBottom = analysisCropBottom,
                        isFrontCamera = isFrontCamera,
                        phase = uiModel.phase,
                        sentenceMode = sentenceMode,
                        liveGloss = visibleGloss,
                        showGuide = !modalOpen && screenHeight >= 520.dp,
                        showHint = uiModel.phase == RecognitionPhase.WaitingForHand && sentenceEntries.isEmpty() && !stageExpanded,
                        framingHint = framingHint,
                        guideAlphaProvider = {
                            val span = expandedPx - collapsedPx
                            if (span <= 1f) 1f else (1f - ((stageHeightPx.value - collapsedPx) / span) * 1.45f).coerceIn(0f, 1f)
                        },
                        completionFlashProvider = { completionFlash.value },
                        focusTapIndicator = focusTapIndicator,
                        onConfigureSentences = onConfigureSentences,
                        onToggleSkeleton = onToggleSkeleton,
                        onFlipCamera = onFlipCamera,
                        onNavigateToProfile = onNavigateToProfile,
                    )

                    // Draw-phase soft scrim over viewfinder when paper stage glides upward; tap to collapse.
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .drawBehind {
                                val span = expandedPx - collapsedPx
                                if (span > 1f) {
                                    val fraction = ((stageHeightPx.value - collapsedPx) / span).coerceIn(0f, 1f)
                                    if (fraction > 0.01f) {
                                        drawRect(Color.Black.copy(alpha = 0.34f * fraction))
                                    }
                                }
                            }
                            .then(
                                if (stageExpanded) {
                                    Modifier.clickable(
                                        interactionSource = scrimInteraction,
                                        indication = null,
                                        onClick = { stageExpanded = false },
                                    )
                                } else {
                                    Modifier
                                },
                            ),
                    )

                    Surface(
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .fillMaxWidth()
                            .layout { measurable, constraints ->
                                val heightPx = stageHeightPx.value
                                    .roundToInt()
                                    .coerceIn(0, constraints.maxHeight)
                                val placeable = measurable.measure(
                                    constraints.copy(minHeight = heightPx, maxHeight = heightPx),
                                )
                                layout(placeable.width, placeable.height) {
                                    placeable.place(0, 0)
                                }
                            },
                        shape = SrtShapes.SheetTop,
                        color = extended.paperStage,
                        border = BorderStroke(1.dp, extended.stageTopBorder),
                    ) {
                        SentenceTranscriptPanel(
                            entries = sentenceEntries,
                            notice = visibleNotice,
                            configured = sentenceConfigured,
                            textSize = textSize,
                            canFinish = canFinishSentence,
                            canClear = isDecoding || hasHand,
                            onFinish = onFinishSentence,
                            onRetry = onRetrySentences,
                            onClear = {
                                localPartnerReplies = emptyList()
                                onClearConversation()
                            },
                            onConfigure = onConfigureSentences,
                            embedded = true,
                            partnerReplies = effectivePartnerReplies,
                            bufferedFrameRatio = bufferedFrameRatio,
                            bufferedFrameRatioState = bufferedFrameRatioState,
                            isMuted = isMuted,
                            isSpeaking = isSpeaking,
                            onToggleMute = onToggleMute,
                            onOpenFaceToFace = { text, _ ->
                                faceToFaceText = text ?: latestCompleteText
                                faceToFaceOpen = true
                            },
                            onSpeakSentence = onSpeakSentence,
                            isExpanded = stageExpanded,
                            onExpandedChange = {
                                pendingSettleVelocity = 0f
                                stageExpanded = it
                            },
                            onStageDragDeltaPx = onStageDragDeltaStable,
                            onStageDragEnd = onStageDragEndStable,
                            confirmClearTwice = confirmClearTwice,
                            showCardShortcut = hasCameraPermission,
                            compactOverride = collapsedStageHeight < 210.dp,
                            modifier = Modifier.fillMaxSize(),
                        )
                    }
                }
            }
        }

        // 100% opaque top-level Face-to-Face translation & mutual chat modal (never shows card tab from home)
        AnimatedVisibility(
            visible = faceToFaceOpen,
            enter = if (reducedMotion) {
                EnterTransition.None
            } else {
                fadeIn(tween(200, easing = SrtMotion.EmphasizedDecelerateEasing)) +
                    slideInVertically(tween(240, easing = SrtMotion.EmphasizedDecelerateEasing)) { it / 16 }
            },
            exit = if (reducedMotion) {
                ExitTransition.None
            } else {
                fadeOut(tween(150, easing = SrtMotion.EmphasizedAccelerateEasing)) +
                    slideOutVertically(tween(180, easing = SrtMotion.EmphasizedAccelerateEasing)) { it / 20 }
            },
        ) {
            FaceToFaceSheet(
                translationText = faceToFaceText.ifBlank { latestCompleteText },
                communicationCard = communicationCard,
                initialTab = FaceToFaceTab.Translation,
                onDismiss = { faceToFaceOpen = false },
                onSpeak = onSpeakSentence,
                sentenceEntries = sentenceEntries,
                chatMessages = effectivePartnerReplies,
                onSendMessage = handleSendChatMessage,
            )
        }
    }
}

@Composable
private fun OpticalViewfinderPane(
    modifier: Modifier,
    hasCameraPermission: Boolean,
    onStartCamera: (PreviewView) -> Unit,
    onRequestCameraPermission: () -> Unit,
    showSkeleton: Boolean,
    skeletonOverlayState: State<SkeletonOverlayFrame>?,
    handLandmarks: List<List<NormalizedPoint>>?,
    analysisInputWidth: Int,
    analysisInputHeight: Int,
    analysisRotationDegrees: Int,
    analysisCropLeft: Int,
    analysisCropTop: Int,
    analysisCropRight: Int,
    analysisCropBottom: Int,
    isFrontCamera: Boolean,
    phase: RecognitionPhase,
    sentenceMode: SentenceGenerationMode,
    liveGloss: String,
    showGuide: Boolean,
    showHint: Boolean,
    framingHint: LiveFramingHint,
    guideAlphaProvider: () -> Float,
    completionFlashProvider: () -> Float,
    focusTapIndicator: FocusTapIndicator?,
    onConfigureSentences: () -> Unit,
    onToggleSkeleton: () -> Unit,
    onFlipCamera: () -> Unit,
    onNavigateToProfile: () -> Unit,
) {
    val reducedMotion = rememberReducedMotion()
    var flipTargetDegrees by remember { mutableFloatStateOf(0f) }
    var flipScrimTick by remember { mutableIntStateOf(0) }
    val flipRotationState = animateFloatAsState(
        targetValue = flipTargetDegrees,
        animationSpec = SrtMotion.SnappySpring,
        label = "flip-camera-rotation",
    )
    val cameraSwitchScrim = remember { Animatable(0f) }
    LaunchedEffect(flipScrimTick, reducedMotion) {
        if (flipScrimTick > 0 && !reducedMotion) {
            cameraSwitchScrim.snapTo(0.56f)
            delay(110)
            cameraSwitchScrim.animateTo(0f, tween(240, easing = SrtMotion.EmphasizedDecelerateEasing))
        } else {
            cameraSwitchScrim.snapTo(0f)
        }
    }

    val skeletonTint by animateColorAsState(
        targetValue = if (hasCameraPermission && showSkeleton) SkeletonHand else ViewfinderInk.copy(alpha = 0.72f),
        animationSpec = tween(180, easing = SrtMotion.StandardEasing),
        label = "skeleton-toggle-tint",
    )

    Box(modifier = modifier.background(ViewfinderBg)) {
        if (hasCameraPermission) {
            CameraPreview(onStartCamera)
            // Brief shutter veil bridges CameraX unbind/rebind frame gap smoothly on lens flip
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .drawBehind {
                        val a = cameraSwitchScrim.value
                        if (a > 0.01f) {
                            drawRect(ViewfinderBg.copy(alpha = a))
                        }
                    },
            )
        }

        // Sunlit-safe top & bottom vignettes (protect status bar and paper stage boundary)
        Box(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .height(84.dp)
                .background(
                    Brush.verticalGradient(
                        colors = listOf(
                            Color.Black.copy(alpha = 0.64f),
                            Color.Black.copy(alpha = 0.22f),
                            Color.Transparent,
                        ),
                    ),
                ),
        )
        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .height(72.dp)
                .background(
                    Brush.verticalGradient(
                        colors = listOf(
                            Color.Transparent,
                            Color.Black.copy(alpha = 0.56f),
                        ),
                    ),
                ),
        )

        // Optional subtle rim glow on translation completion (draw-phase only: zero recomposition)
        Box(
            modifier = Modifier
                .fillMaxSize()
                .drawWithCache {
                    val flashStroke = Stroke(width = 6.dp.toPx())
                    onDrawBehind {
                        val alpha = completionFlashProvider()
                        if (alpha > 0.01f) {
                            drawRect(
                                color = SkeletonHand.copy(alpha = 0.28f * alpha),
                                style = flashStroke,
                            )
                        }
                    }
                },
        )

        if (hasCameraPermission && showGuide) {
            ReactiveViewfinderOverlay(
                phase = phase,
                showHint = showHint,
                framingHint = framingHint,
                suppressHintBanner = liveGloss.isNotBlank(),
                modifier = Modifier
                    .fillMaxSize()
                    .graphicsLayer { alpha = guideAlphaProvider() },
            )
        }

        if (hasCameraPermission && focusTapIndicator != null) {
            OpticalFocusRing(
                indicator = focusTapIndicator,
                modifier = Modifier.fillMaxSize(),
            )
        }

        if (hasCameraPermission && showSkeleton) {
            if (skeletonOverlayState != null) {
                SkeletonOverlay(
                    frameProvider = { skeletonOverlayState.value },
                    mirrorHorizontally = isFrontCamera,
                )
            } else if (handLandmarks != null) {
                SkeletonOverlay(
                    handLandmarks = handLandmarks,
                    inputWidth = analysisInputWidth,
                    inputHeight = analysisInputHeight,
                    rotationDegrees = analysisRotationDegrees,
                    cropLeft = analysisCropLeft,
                    cropTop = analysisCropTop,
                    cropRight = analysisCropRight,
                    cropBottom = analysisCropBottom,
                    mirrorHorizontally = isFrontCamera,
                )
            }
        }

        // Calm darkroom permission empty state
        if (!hasCameraPermission) {
            Column(
                modifier = Modifier
                    .align(Alignment.Center)
                    .padding(horizontal = 28.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Icon(
                    imageVector = Icons.Default.VideocamOff,
                    contentDescription = null,
                    tint = ViewfinderInk.copy(alpha = 0.72f),
                    modifier = Modifier.size(36.dp),
                )
                Text(
                    text = stringResource(R.string.viewfinder_permission_title),
                    style = SrtTypography.TitleMd,
                    color = ViewfinderInk,
                )
                Button(
                    onClick = onRequestCameraPermission,
                    shape = SrtShapes.TonalButton,
                    modifier = Modifier.heightIn(min = SrtDimens.MinTouchTarget),
                ) {
                    Text(stringResource(R.string.viewfinder_permission_cta))
                }
            }
        }

        // Top Floating Matte Chrome (statusBarsPadding + displayCutoutPadding for landscape punch-hole safety)
        Row(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .statusBarsPadding()
                .displayCutoutPadding()
                .padding(horizontal = 8.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            ViewfinderStatusPill(
                phase = phase,
                sentenceMode = sentenceMode,
                hasCameraPermission = hasCameraPermission,
                onClick = onConfigureSentences,
                modifier = Modifier.weight(1f, fill = false),
            )

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(0.dp),
            ) {
                SrtViewfinderPill(
                    onClick = onToggleSkeleton,
                    enabled = hasCameraPermission,
                    contentDescriptionText = stringResource(R.string.viewfinder_toggle_skeleton),
                    borderColor = if (hasCameraPermission && showSkeleton) SkeletonHand.copy(alpha = 0.45f) else CameraPillBorder,
                    contentPadding = PaddingValues(10.dp),
                    modifier = Modifier.graphicsLayer { alpha = if (hasCameraPermission) 1f else 0.38f },
                ) {
                    AnimatedContent(
                        targetState = showSkeleton,
                        transitionSpec = {
                            if (reducedMotion) {
                                fadeIn(tween(0)) togetherWith fadeOut(tween(0))
                            } else {
                                (fadeIn(tween(140)) + scaleIn(initialScale = 0.80f, animationSpec = SrtMotion.SnappySpring)) togetherWith
                                    fadeOut(tween(90))
                            }
                        },
                        label = "skeleton-icon",
                    ) { visible ->
                        Icon(
                            imageVector = if (visible) Icons.Default.Visibility else Icons.Default.VisibilityOff,
                            contentDescription = null,
                            tint = skeletonTint,
                            modifier = Modifier.size(18.dp),
                        )
                    }
                }

                SrtViewfinderPill(
                    onClick = {
                        flipTargetDegrees += 180f
                        flipScrimTick += 1
                        onFlipCamera()
                    },
                    enabled = hasCameraPermission,
                    contentDescriptionText = stringResource(R.string.flip_camera),
                    contentPadding = PaddingValues(10.dp),
                    modifier = Modifier.graphicsLayer { alpha = if (hasCameraPermission) 1f else 0.38f },
                ) {
                    Icon(
                        imageVector = Icons.Default.FlipCameraAndroid,
                        contentDescription = null,
                        tint = ViewfinderInk,
                        modifier = Modifier
                            .size(18.dp)
                            .graphicsLayer { rotationZ = flipRotationState.value },
                    )
                }

                SrtViewfinderPill(
                    onClick = onNavigateToProfile,
                    contentDescriptionText = stringResource(R.string.viewfinder_open_profile),
                    contentPadding = PaddingValues(10.dp),
                ) {
                    Icon(
                        imageVector = Icons.Default.Person,
                        contentDescription = null,
                        tint = ViewfinderInk,
                        modifier = Modifier.size(18.dp),
                    )
                }
            }
        }

        // Bottom-left Live Gloss Ticker (shown strictly during active tracking/decoding)
        val glossPulse = rememberPulseState(
            enabled = hasCameraPermission && liveGloss.isNotBlank(),
            durationMs = 950,
        )
        AnimatedVisibility(
            visible = hasCameraPermission && liveGloss.isNotBlank(),
            enter = if (reducedMotion) {
                EnterTransition.None
            } else {
                fadeIn(tween(160, easing = SrtMotion.EmphasizedDecelerateEasing)) +
                    slideInVertically(tween(180, easing = SrtMotion.EmphasizedDecelerateEasing)) { it / 3 }
            },
            exit = if (reducedMotion) {
                ExitTransition.None
            } else {
                fadeOut(tween(160, easing = SrtMotion.EmphasizedAccelerateEasing)) +
                    slideOutVertically(tween(160, easing = SrtMotion.EmphasizedAccelerateEasing)) { it / 4 }
            },
            modifier = Modifier
                .align(Alignment.BottomStart)
                .padding(horizontal = 16.dp, vertical = 14.dp),
        ) {
            Surface(
                shape = SrtShapes.Sm,
                color = CameraPillBg,
                border = BorderStroke(1.dp, SkeletonHand.copy(alpha = 0.42f)),
                modifier = Modifier.animateContentSize(animationSpec = SrtMotion.SizeSpring),
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(7.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .size(8.dp)
                            .drawBehind {
                                val p = glossPulse.value
                                if (p > 0.01f) {
                                    drawCircle(
                                        color = SkeletonHand.copy(alpha = 0.36f * (1f - p * 0.55f)),
                                        radius = (3.dp + 2.dp * p).toPx(),
                                    )
                                }
                                drawCircle(color = SkeletonHand, radius = 3.dp.toPx())
                            },
                    )
                    Text(
                        text = liveGloss,
                        style = SrtTypography.GlossTicker,
                        color = ViewfinderInk,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                    )
                }
            }
        }
    }
}

@Composable
private fun ViewfinderStatusPill(
    phase: RecognitionPhase,
    sentenceMode: SentenceGenerationMode,
    hasCameraPermission: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val modeLabel = stringResource(
        if (sentenceMode == SentenceGenerationMode.Offline) {
            R.string.viewfinder_status_offline
        } else {
            R.string.viewfinder_status_online
        },
    )
    val phaseLabel = if (!hasCameraPermission) {
        stringResource(R.string.viewfinder_status_no_cam)
    } else {
        when (phase) {
            RecognitionPhase.WaitingForHand -> stringResource(R.string.viewfinder_status_waiting)
            RecognitionPhase.Recognizing -> stringResource(R.string.sign_tracking_active)
            RecognitionPhase.Translated -> stringResource(R.string.viewfinder_status_ready)
            RecognitionPhase.NoMatch -> stringResource(R.string.recognition_no_match)
            RecognitionPhase.Generating -> stringResource(R.string.viewfinder_status_generating)
            RecognitionPhase.TranslationError -> stringResource(R.string.viewfinder_status_retry)
        }
    }

    val dotColorState = animateColorAsState(
        targetValue = when {
            !hasCameraPermission -> Color(0xFFF28B7D)
            phase == RecognitionPhase.Recognizing -> SkeletonHand
            phase == RecognitionPhase.Generating -> SkeletonActive
            phase == RecognitionPhase.Translated -> SkeletonHand
            phase == RecognitionPhase.NoMatch || phase == RecognitionPhase.TranslationError -> SkeletonActive
            else -> ViewfinderInk.copy(alpha = 0.55f)
        },
        animationSpec = tween(220),
        label = "vf-status-dot",
    )

    val dotPulse = rememberPulseState(
        enabled = hasCameraPermission && (phase == RecognitionPhase.Recognizing || phase == RecognitionPhase.Generating),
        durationMs = 1100,
    )

    SrtViewfinderPill(
        modifier = modifier
            .animateContentSize(animationSpec = SrtMotion.SizeSpring)
            .semantics { liveRegion = LiveRegionMode.Polite },
        onClick = onClick,
        contentDescriptionText = "$modeLabel · $phaseLabel",
        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 7.dp),
        borderColor = when {
            phase == RecognitionPhase.Recognizing -> SkeletonHand.copy(alpha = 0.45f)
            phase == RecognitionPhase.NoMatch || phase == RecognitionPhase.TranslationError -> SkeletonActive.copy(alpha = 0.45f)
            else -> CameraPillBorder
        },
    ) {
        Box(modifier = Modifier.size(10.dp), contentAlignment = Alignment.Center) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val dotColor = dotColorState.value
                val p = dotPulse.value
                if (p > 0.01f) {
                    drawCircle(
                        color = dotColor.copy(alpha = 0.35f * (1f - p * 0.5f)),
                        radius = (3.5.dp + 2.dp * p).toPx(),
                    )
                }
                drawCircle(color = dotColor, radius = 3.2.dp.toPx())
            }
        }
        Text(
            text = modeLabel,
            style = SrtTypography.LabelSm,
            color = ViewfinderInk.copy(alpha = 0.72f),
            maxLines = 1,
        )
        Text(
            text = "·",
            style = SrtTypography.LabelSm,
            color = ViewfinderInk.copy(alpha = 0.4f),
        )
        AnimatedContent(
            targetState = phaseLabel,
            transitionSpec = {
                (fadeIn(tween(160)) + scaleIn(initialScale = 0.96f, animationSpec = tween(160))) togetherWith
                    fadeOut(tween(100))
            },
            label = "vf-phase-label",
        ) { labelText ->
            Text(
                text = labelText,
                style = SrtTypography.LabelSm,
                color = ViewfinderInk,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@Composable
private fun ReactiveViewfinderOverlay(
    phase: RecognitionPhase,
    showHint: Boolean,
    framingHint: LiveFramingHint = LiveFramingHint.GOOD,
    suppressHintBanner: Boolean = false,
    modifier: Modifier = Modifier,
) {
    val hasFramingWarning = framingHint != LiveFramingHint.GOOD
    val isActiveTracking = phase == RecognitionPhase.Recognizing || phase == RecognitionPhase.Generating
    val isTranslated = phase == RecognitionPhase.Translated
    val isWarning = phase == RecognitionPhase.NoMatch || phase == RecognitionPhase.TranslationError || hasFramingWarning

    val bracketColorState = animateColorAsState(
        targetValue = when {
            hasFramingWarning -> SkeletonActive
            isActiveTracking || isTranslated -> SkeletonHand
            isWarning -> SkeletonActive
            else -> Color.White.copy(alpha = 0.56f)
        },
        animationSpec = tween(240),
        label = "viewfinder-color",
    )

    val lockOnProgressState = animateFloatAsState(
        targetValue = when {
            isActiveTracking -> 1f
            isTranslated -> 0.45f
            else -> 0f
        },
        animationSpec = SrtMotion.SpatialSpring,
        label = "viewfinder-lock",
    )

    val reducedMotion = rememberReducedMotion()
    val completionRipple = remember { Animatable(0f) }
    LaunchedEffect(phase, reducedMotion) {
        if (phase == RecognitionPhase.Translated && !reducedMotion) {
            completionRipple.snapTo(0f)
            completionRipple.animateTo(1f, tween(480, easing = SrtMotion.EmphasizedDecelerateEasing))
        } else {
            completionRipple.snapTo(0f)
        }
    }

    val cornersPath = remember { Path() }

    Box(
        modifier = modifier
            .statusBarsPadding()
            .padding(top = 64.dp, bottom = 46.dp, start = 26.dp, end = 26.dp),
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .drawWithCache {
                    val rippleStroke = Stroke(width = 2.dp.toPx())
                    val activeStrokePx = 2.6.dp.toPx()
                    val idleStrokePx = 2.dp.toPx()
                    val activeOuterStroke = Stroke(
                        width = activeStrokePx + 2.4.dp.toPx(),
                        cap = StrokeCap.Round,
                        join = StrokeJoin.Round,
                    )
                    val activeInnerStroke = Stroke(
                        width = activeStrokePx,
                        cap = StrokeCap.Round,
                        join = StrokeJoin.Round,
                    )
                    val idleOuterStroke = Stroke(
                        width = idleStrokePx + 2.4.dp.toPx(),
                        cap = StrokeCap.Round,
                        join = StrokeJoin.Round,
                    )
                    val idleInnerStroke = Stroke(
                        width = idleStrokePx,
                        cap = StrokeCap.Round,
                        join = StrokeJoin.Round,
                    )
                    val maxInsetPx = 8.dp.toPx()
                    val minSpanPx = 64.dp.toPx()
                    val maxCornerLenPx = 26.dp.toPx()
                    val cornerRadiusPx = 12.dp.toPx()
                    val maxExpandPx = 10.dp.toPx()

                    onDrawBehind {
                        val insetBoost = maxInsetPx * lockOnProgressState.value
                        val left = insetBoost
                        val top = insetBoost
                        val right = (size.width - left).coerceAtLeast(left + minSpanPx)
                        val bottom = (size.height - top).coerceAtLeast(top + minSpanPx)
                        val boxWidth = right - left
                        val boxHeight = bottom - top

                        val cornerLength = minOf(maxCornerLenPx, boxWidth * 0.18f, boxHeight * 0.18f)

                        val rippleVal = completionRipple.value
                        if (isTranslated && rippleVal in 0.01f..0.99f) {
                            val expand = maxExpandPx * rippleVal
                            drawRoundRect(
                                color = SkeletonHand.copy(alpha = (1f - rippleVal) * 0.42f),
                                topLeft = Offset(left - expand, top - expand),
                                size = Size(boxWidth + expand * 2f, boxHeight + expand * 2f),
                                cornerRadius = CornerRadius(
                                    cornerRadiusPx + expand * 0.35f,
                                    cornerRadiusPx + expand * 0.35f,
                                ),
                                style = rippleStroke,
                            )
                        }

                        cornersPath.rewind()
                        cornersPath.moveTo(left, top + cornerLength)
                        cornersPath.lineTo(left, top + cornerRadiusPx)
                        cornersPath.quadraticTo(left, top, left + cornerRadiusPx, top)
                        cornersPath.lineTo(left + cornerLength, top)

                        cornersPath.moveTo(right - cornerLength, top)
                        cornersPath.lineTo(right - cornerRadiusPx, top)
                        cornersPath.quadraticTo(right, top, right, top + cornerRadiusPx)
                        cornersPath.lineTo(right, top + cornerLength)

                        cornersPath.moveTo(right, bottom - cornerLength)
                        cornersPath.lineTo(right, bottom - cornerRadiusPx)
                        cornersPath.quadraticTo(right, bottom, right - cornerRadiusPx, bottom)
                        cornersPath.lineTo(right - cornerLength, bottom)

                        cornersPath.moveTo(left + cornerLength, bottom)
                        cornersPath.lineTo(left + cornerRadiusPx, bottom)
                        cornersPath.quadraticTo(left, bottom, left, bottom - cornerRadiusPx)
                        cornersPath.lineTo(left, bottom - cornerLength)

                        val emphasized = isActiveTracking || isTranslated
                        // Dual-stroke outer darkroom shadow for sunlit visibility
                        drawPath(
                            path = cornersPath,
                            color = ViewfinderShadowColor,
                            style = if (emphasized) activeOuterStroke else idleOuterStroke,
                        )
                        drawPath(
                            path = cornersPath,
                            color = bracketColorState.value,
                            style = if (emphasized) activeInnerStroke else idleInnerStroke,
                        )
                    }
                },
        )

        val bannerVisible = !suppressHintBanner && (hasFramingWarning || showHint)
        val bannerTextRes = when (framingHint) {
            LiveFramingHint.SHOW_SHOULDERS -> R.string.framing_hint_show_shoulders
            LiveFramingHint.TOO_CLOSE -> R.string.framing_hint_too_close
            LiveFramingHint.TOO_FAR -> R.string.framing_hint_too_far
            LiveFramingHint.CENTER_TORSO -> R.string.framing_hint_center_torso
            LiveFramingHint.HANDS_NEAR_EDGE -> R.string.framing_hint_hands_near_edge
            LiveFramingHint.GOOD -> R.string.hand_guide
        }
        val bannerAccent = if (hasFramingWarning) SkeletonActive else SkeletonHand

        AnimatedVisibility(
            visible = bannerVisible,
            enter = fadeIn(tween(220)),
            exit = fadeOut(tween(150)),
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 8.dp),
        ) {
            Surface(
                color = CameraPillBg,
                shape = SrtShapes.Pill,
                border = BorderStroke(
                    1.dp,
                    if (hasFramingWarning) SkeletonActive.copy(alpha = 0.55f) else CameraPillBorder,
                ),
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Icon(
                        imageVector = Icons.Default.PanTool,
                        contentDescription = null,
                        tint = bannerAccent,
                        modifier = Modifier.size(14.dp),
                    )
                    Text(
                        text = stringResource(bannerTextRes),
                        color = ViewfinderInk.copy(alpha = 0.92f),
                        style = SrtTypography.LabelSm,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
        }
    }
}

@Composable
private fun OpticalFocusRing(
    indicator: FocusTapIndicator,
    modifier: Modifier = Modifier,
) {
    val reducedMotion = rememberReducedMotion()
    val scale = remember { Animatable(1f) }
    val alpha = remember { Animatable(0f) }

    LaunchedEffect(indicator.id, reducedMotion) {
        if (reducedMotion) {
            scale.snapTo(1f)
            alpha.snapTo(0.9f)
            delay(550)
            alpha.snapTo(0f)
        } else {
            scale.snapTo(1.45f)
            alpha.snapTo(0.95f)
            scale.animateTo(1f, SrtMotion.SnappySpring)
            delay(520)
            alpha.animateTo(0f, tween(220, easing = SrtMotion.StandardEasing))
        }
    }

    Box(
        modifier = modifier.drawWithCache {
            val baseSize = 54.dp.toPx()
            val corner = 10.dp.toPx()
            val outerStroke = Stroke(width = 3.8.dp.toPx(), cap = StrokeCap.Round)
            val innerStroke = Stroke(width = 1.8.dp.toPx(), cap = StrokeCap.Round)
            onDrawBehind {
                val a = alpha.value
                if (a > 0.01f) {
                    val boxSize = baseSize * scale.value
                    val half = boxSize * 0.5f
                    val topLeft = Offset(indicator.xPx - half, indicator.yPx - half)
                    val dim = Size(boxSize, boxSize)
                    val cr = CornerRadius(corner, corner)
                    drawRoundRect(
                        color = ViewfinderShadowColor.copy(alpha = 0.65f * a),
                        topLeft = topLeft,
                        size = dim,
                        cornerRadius = cr,
                        style = outerStroke,
                    )
                    drawRoundRect(
                        color = SkeletonHand.copy(alpha = a),
                        topLeft = topLeft,
                        size = dim,
                        cornerRadius = cr,
                        style = innerStroke,
                    )
                }
            }
        },
    )
}

@Composable
fun CameraPreview(onStartCamera: (PreviewView) -> Unit) {
    AndroidView(
        factory = { context ->
            PreviewView(context).apply {
                // Strictly PERFORMANCE (SurfaceView) for minimal camera latency & ML headroom
                implementationMode = PreviewView.ImplementationMode.PERFORMANCE
                scaleType = PreviewView.ScaleType.FILL_CENTER
                doOnLayout { onStartCamera(this) }
            }
        },
        modifier = Modifier.fillMaxSize(),
    )
}

@Composable
fun SkeletonOverlay(
    frameProvider: () -> SkeletonOverlayFrame,
    mirrorHorizontally: Boolean,
) {
    val reducedMotion = rememberReducedMotion()
    val smoother = remember { SkeletonOverlaySmoother() }
    val renderTick = remember { mutableLongStateOf(0L) }
    val latestFrameProvider by rememberUpdatedState(frameProvider)

    // Persistent frame loop: never restarts on incoming camera frames, keeping true vsync dt on
    // 60/90/120Hz displays and avoiding redundant pre-step redraws while idling at zero CPU when settled.
    LaunchedEffect(mirrorHorizontally, reducedMotion) {
        val pendingFrames = Channel<SkeletonOverlayFrame>(Channel.CONFLATED)
        val producer = launch {
            snapshotFlow { latestFrameProvider() }.collect { frame ->
                pendingFrames.trySend(frame)
            }
        }
        try {
            var lastNanos = 0L
            while (true) {
                if (!smoother.hasPendingMotion) {
                    lastNanos = 0L
                    val nextFrame = pendingFrames.receive()
                    smoother.updateTarget(
                        frame = nextFrame,
                        mirrorHorizontally = mirrorHorizontally,
                        immediate = reducedMotion,
                    )
                    if (reducedMotion || !smoother.hasPendingMotion) {
                        renderTick.longValue += 1L
                        continue
                    }
                }

                withFrameNanos { frameNanos ->
                    // Drain any newer camera frame before advancing by the real display frame delta.
                    var latest: SkeletonOverlayFrame? = null
                    while (true) {
                        val polled = pendingFrames.tryReceive().getOrNull() ?: break
                        latest = polled
                    }
                    if (latest != null) {
                        smoother.updateTarget(
                            frame = latest,
                            mirrorHorizontally = mirrorHorizontally,
                            immediate = reducedMotion,
                        )
                    }
                    val dtSec = if (lastNanos == 0L) {
                        1f / 120f
                    } else {
                        ((frameNanos - lastNanos) * 1e-9f).coerceIn(0.0005f, 0.05f)
                    }
                    lastNanos = frameNanos
                    if (!reducedMotion && smoother.hasPendingMotion) {
                        smoother.step(dtSec)
                    }
                    renderTick.longValue += 1L
                }
            }
        } finally {
            producer.cancel()
            pendingFrames.close()
        }
    }

    Canvas(modifier = Modifier.fillMaxSize()) {
        // Subscribe strictly in DrawScope so 60/120Hz skeleton smoothing causes zero recompositions.
        renderTick.longValue
        drawSmoothedSkeleton(smoother)
    }
}

@Composable
fun SkeletonOverlay(
    handLandmarks: List<List<NormalizedPoint>>,
    inputWidth: Int,
    inputHeight: Int,
    rotationDegrees: Int,
    cropLeft: Int,
    cropTop: Int,
    cropRight: Int,
    cropBottom: Int,
    mirrorHorizontally: Boolean,
) {
    val smoother = remember { SkeletonOverlaySmoother() }
    val frame = SkeletonOverlayFrame(
        handLandmarks = handLandmarks,
        inputWidth = inputWidth,
        inputHeight = inputHeight,
        rotationDegrees = rotationDegrees,
        cropLeft = cropLeft,
        cropTop = cropTop,
        cropRight = cropRight,
        cropBottom = cropBottom,
    )
    smoother.updateTarget(frame = frame, mirrorHorizontally = mirrorHorizontally, immediate = true)
    Canvas(modifier = Modifier.fillMaxSize()) {
        drawSmoothedSkeleton(smoother)
    }
}

/**
 * Zero-allocation dual-stroke optical hand landmarks (dark ink halo + luminous #38D6BA bones +
 * #F0B34A active fingertips) rendered from display-normalized smoothed coordinates.
 */
private fun DrawScope.drawSmoothedSkeleton(smoother: SkeletonOverlaySmoother) {
    val handCount = smoother.activeHandCount
    if (handCount == 0 || size.width <= 0f || size.height <= 0f) return

    val width = size.width
    val height = size.height
    val outlineStroke = 4.4.dp.toPx()
    val boneStroke = 2.2.dp.toPx()
    val tipOutlineRadius = 5.4.dp.toPx()
    val tipCoreRadius = 3.4.dp.toPx()
    val wristOutlineRadius = 5.6.dp.toPx()
    val wristCoreRadius = 3.4.dp.toPx()
    val jointOutlineRadius = 3.8.dp.toPx()
    val jointCoreRadius = 2.2.dp.toPx()
    val pairs = HandConnectionPairs
    val pairCount = pairs.size

    for (h in 0 until handCount) {
        val ptCount = smoother.pointCount(h)
        if (ptCount <= 0) continue
        val coords = smoother.normalizedCoords(h)

        // Pass 1: dark ink contrast halo
        var p = 0
        while (p < pairCount) {
            val s = pairs[p]
            val e = pairs[p + 1]
            p += 2
            if (s >= ptCount || e >= ptCount) continue
            val sx = coords[s * 2] * width
            val sy = coords[s * 2 + 1] * height
            val ex = coords[e * 2] * width
            val ey = coords[e * 2 + 1] * height
            drawLine(
                color = SkeletonHaloColor,
                start = Offset(sx, sy),
                end = Offset(ex, ey),
                strokeWidth = outlineStroke,
                cap = StrokeCap.Round,
            )
        }

        // Pass 2: crisp #38D6BA cyan bones
        p = 0
        while (p < pairCount) {
            val s = pairs[p]
            val e = pairs[p + 1]
            p += 2
            if (s >= ptCount || e >= ptCount) continue
            val sx = coords[s * 2] * width
            val sy = coords[s * 2 + 1] * height
            val ex = coords[e * 2] * width
            val ey = coords[e * 2 + 1] * height
            drawLine(
                color = SkeletonBoneColor,
                start = Offset(sx, sy),
                end = Offset(ex, ey),
                strokeWidth = boneStroke,
                cap = StrokeCap.Round,
            )
        }

        // Pass 3: hierarchical dual-stroke joints (amber fingertips > white wrist > cyan knuckles)
        for (idx in 0 until ptCount) {
            val center = Offset(coords[idx * 2] * width, coords[idx * 2 + 1] * height)
            when {
                isFingertip(idx) -> {
                    drawCircle(color = SkeletonTipHaloColor, radius = tipOutlineRadius, center = center)
                    drawCircle(color = SkeletonActive, radius = tipCoreRadius, center = center)
                }
                idx == 0 -> {
                    drawCircle(color = SkeletonTipHaloColor, radius = wristOutlineRadius, center = center)
                    drawCircle(color = Color.White, radius = wristCoreRadius, center = center)
                }
                else -> {
                    drawCircle(color = SkeletonJointHaloColor, radius = jointOutlineRadius, center = center)
                    drawCircle(color = SkeletonHand, radius = jointCoreRadius, center = center)
                }
            }
        }
    }
}
