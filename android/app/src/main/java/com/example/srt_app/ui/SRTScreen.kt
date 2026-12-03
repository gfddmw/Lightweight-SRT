package com.example.srt_app.ui

import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CloudQueue
import androidx.compose.material.icons.filled.FlipCameraAndroid
import androidx.compose.material.icons.filled.PanTool
import androidx.compose.material.icons.filled.PhoneAndroid
import androidx.compose.material.icons.filled.Translate
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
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
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.view.doOnLayout
import com.example.srt_app.R
import com.example.srt_app.ml.DEPLOYED_OUTPUT_LANGUAGE
import com.example.srt_app.ml.DEPLOYED_SIGN_LANGUAGE
import com.example.srt_app.ml.NormalizedPoint
import com.example.srt_app.ml.SentenceEntry
import com.example.srt_app.ml.SentenceGenerationMode
import com.example.srt_app.ml.SentenceStatus
import com.example.srt_app.ui.theme.BrandBlue
import com.example.srt_app.ui.theme.BrandBlueLight
import com.example.srt_app.ui.theme.CameraPillBg
import com.example.srt_app.ui.theme.CameraPillBorder
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.ui.theme.SuccessColor
import com.example.srt_app.ui.theme.WarningColor
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker

private val TrackingCyan = Color(0xFF5CC8FF)
private val CompletedEmerald = Color(0xFF38D39F)
private val FingertipIndices = setOf(4, 8, 12, 16, 20)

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
) {
    val hasHand by remember(skeletonOverlayState, handLandmarks) {
        derivedStateOf {
            val activeLandmarks = skeletonOverlayState?.value?.handLandmarks ?: handLandmarks
            activeLandmarks?.isNotEmpty() == true
        }
    }
    val uiModel = translatorUiModel(
        hasHand = hasHand,
        translation = translationResult,
        candidate = translationCandidate,
        notice = translationNotice,
        isGenerating = isDecoding || sentenceEntries.any {
            it.status == SentenceStatus.Queued || it.status == SentenceStatus.Translating
        },
        hasFailure = sentenceEntries.any { it.status == SentenceStatus.Failed },
    )
    val signLanguageLabel = when (signLanguage.uppercase()) {
        "CSL" -> stringResource(R.string.std_csl)
        "ASL" -> stringResource(R.string.std_asl)
        "BSL" -> stringResource(R.string.std_bsl)
        "ISL" -> stringResource(R.string.std_isl)
        else -> stringResource(R.string.std_csl)
    }
    val outputShort = if (outputLanguage == "en") stringResource(R.string.lang_english) else stringResource(R.string.lang_chinese)

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black),
    ) {
        val density = LocalDensity.current
        val screenHeight = maxHeight
        val landscape = maxWidth > screenHeight && maxWidth >= 600.dp
        val chromeWidth = if (landscape) maxWidth * 0.45f else maxWidth
        val panelWidth = if (landscape) maxWidth * 0.55f else maxWidth
        val transcriptHeight = screenHeight * if (screenHeight < 600.dp) 0.72f else 0.54f
        var bottomContainerHeightPx by remember { mutableIntStateOf(0) }
        val measuredBottomDp = with(density) { bottomContainerHeightPx.toDp() }
        val targetBottomClearance = if (landscape) {
            24.dp
        } else if (bottomContainerHeightPx > 0) {
            measuredBottomDp + 14.dp
        } else {
            screenHeight * 0.52f
        }
        val animatedBottomClearance by animateDpAsState(
            targetValue = targetBottomClearance,
            animationSpec = spring(
                dampingRatio = 0.76f,
                stiffness = Spring.StiffnessMediumLow,
            ),
            label = "viewfinder-bottom-clearance",
        )
        val availableViewfinderHeight = screenHeight - animatedBottomClearance - 112.dp
        val showViewfinderGuide = screenHeight >= 520.dp && availableViewfinderHeight >= 110.dp

        // Camera viewfinder surface
        Box(
            modifier = Modifier
                .width(chromeWidth)
                .fillMaxHeight(),
        ) {
            CameraPreview(onStartCamera)
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(
                        Brush.verticalGradient(
                            colorStops = arrayOf(
                                0.0f to Color.Black.copy(alpha = 0.62f),
                                0.22f to Color.Black.copy(alpha = 0.14f),
                                0.55f to Color.Transparent,
                                1.0f to Color.Black.copy(alpha = 0.45f),
                            ),
                        ),
                    ),
            )

            if (showViewfinderGuide) {
                ReactiveViewfinderOverlay(
                    phase = uiModel.phase,
                    showHint = uiModel.phase == RecognitionPhase.WaitingForHand &&
                        sentenceEntries.isEmpty() &&
                        !landscape,
                    bottomClearance = animatedBottomClearance,
                    modifier = Modifier.fillMaxSize(),
                )
            }

            if (showSkeleton) {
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
        }

        // Top translucent camera chrome
        Column(
            modifier = Modifier
                .align(Alignment.TopStart)
                .width(chromeWidth),
        ) {
            TranslatorTopBar(
                signLanguage = signLanguageLabel,
                outputLanguage = outputShort,
                onFlipCamera = onFlipCamera,
                modifier = Modifier.fillMaxWidth(),
            )

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                RecognitionStatus(
                    phase = uiModel.phase,
                    modifier = Modifier.weight(1f, fill = false),
                )
                ModeBadgePill(
                    mode = sentenceMode,
                    modifier = Modifier.padding(start = 8.dp),
                )
            }

            AnimatedVisibility(
                visible = translationCandidate.isNotBlank(),
                enter = fadeIn(tween(150)),
                exit = fadeOut(tween(180)),
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 6.dp),
            ) {
                Surface(
                    shape = SrtShapes.Pill,
                    color = CameraPillBg.copy(alpha = 0.88f),
                    border = BorderStroke(1.dp, TrackingCyan.copy(alpha = 0.55f)),
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Box(
                            modifier = Modifier
                                .size(7.dp)
                                .background(TrackingCyan, CircleShape),
                        )
                        Text(
                            text = translationCandidate,
                            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                            color = Color.White,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                        )
                    }
                }
            }
        }

        // Unified bottom sheet + bottom navigation container
        if (landscape) {
            Surface(
                modifier = Modifier
                    .align(Alignment.BottomEnd)
                    .width(panelWidth)
                    .fillMaxHeight(),
                color = MaterialTheme.colorScheme.surface,
                shadowElevation = 12.dp,
            ) {
                Column(modifier = Modifier.fillMaxSize()) {
                    SentenceTranscriptPanel(
                        entries = sentenceEntries,
                        notice = translationNotice,
                        configured = sentenceConfigured,
                        textSize = textSize,
                        canFinish = canFinishSentence,
                        canClear = isDecoding || hasHand,
                        onFinish = onFinishSentence,
                        onRetry = onRetrySentences,
                        onClear = onClearConversation,
                        onConfigure = onConfigureSentences,
                        embedded = true,
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth(),
                    )
                    SenseBottomNavBar(
                        selectedTab = 1,
                        onNavigateToProfile = onNavigateToProfile,
                        onNavigateToTranslator = {},
                        showTopDivider = true,
                        containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
                    )
                }
            }
        } else {
            Surface(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .onSizeChanged { bottomContainerHeightPx = it.height },
                shape = SrtShapes.SheetTop,
                color = MaterialTheme.colorScheme.surface,
                shadowElevation = 18.dp,
                border = BorderStroke(
                    width = 1.dp,
                    color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f),
                ),
            ) {
                Column(modifier = Modifier.fillMaxWidth()) {
                    SentenceTranscriptPanel(
                        entries = sentenceEntries,
                        notice = translationNotice,
                        configured = sentenceConfigured,
                        textSize = textSize,
                        canFinish = canFinishSentence,
                        canClear = isDecoding || hasHand,
                        onFinish = onFinishSentence,
                        onRetry = onRetrySentences,
                        onClear = onClearConversation,
                        onConfigure = onConfigureSentences,
                        embedded = true,
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(max = transcriptHeight),
                    )
                    SenseBottomNavBar(
                        selectedTab = 1,
                        onNavigateToProfile = onNavigateToProfile,
                        onNavigateToTranslator = {},
                        showTopDivider = true,
                        containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
                    )
                }
            }
        }
    }
}

@Composable
private fun ReactiveViewfinderOverlay(
    phase: RecognitionPhase,
    showHint: Boolean,
    bottomClearance: Dp,
    modifier: Modifier = Modifier,
) {
    val isActiveTracking = phase == RecognitionPhase.Recognizing || phase == RecognitionPhase.Generating
    val isTranslated = phase == RecognitionPhase.Translated
    val isWarning = phase == RecognitionPhase.NoMatch || phase == RecognitionPhase.TranslationError

    val bracketColor by animateColorAsState(
        targetValue = when {
            isActiveTracking -> TrackingCyan
            isTranslated -> CompletedEmerald
            isWarning -> WarningColor
            else -> Color.White.copy(alpha = 0.52f)
        },
        animationSpec = tween(260),
        label = "viewfinder-color",
    )

    // Spring-contract brackets inward when hands are locked on for unmistakable recognition feedback
    val lockOnProgress by animateFloatAsState(
        targetValue = when {
            isActiveTracking -> 1f
            isTranslated -> 0.45f
            else -> 0f
        },
        animationSpec = SrtMotion.SpatialSpring,
        label = "viewfinder-lock",
    )

    val pulseState = rememberPulseState(
        enabled = isActiveTracking || phase == RecognitionPhase.WaitingForHand,
        durationMs = if (isActiveTracking) 950 else 1700,
    )

    // One-shot outward completion pulse when a sentence finishes translating
    val completionRipple = remember { Animatable(0f) }
    LaunchedEffect(phase) {
        if (phase == RecognitionPhase.Translated) {
            completionRipple.snapTo(0f)
            completionRipple.animateTo(
                targetValue = 1f,
                animationSpec = tween(durationMillis = 560, easing = FastOutSlowInEasing),
            )
        } else {
            completionRipple.snapTo(0f)
        }
    }

    Box(
        modifier = modifier
            .statusBarsPadding()
            .padding(top = 112.dp, bottom = bottomClearance, start = 26.dp, end = 26.dp),
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val pulse = pulseState.value
            val insetBoost = 10.dp.toPx() * lockOnProgress
            val breathOffset = if (phase == RecognitionPhase.WaitingForHand) {
                3.5.dp.toPx() * pulse
            } else {
                0f
            }
            val left = insetBoost + breathOffset
            val top = insetBoost + breathOffset
            val right = (size.width - left).coerceAtLeast(left + 64.dp.toPx())
            val bottom = (size.height - top).coerceAtLeast(top + 64.dp.toPx())
            val boxWidth = right - left
            val boxHeight = bottom - top

            val cornerLength = minOf(30.dp.toPx(), boxWidth * 0.22f, boxHeight * 0.22f)
            val cornerRadius = 14.dp.toPx()
            val strokePx = if (isActiveTracking || isTranslated) 3.dp.toPx() else 2.2.dp.toPx()

            // Subtle scanning beam gliding vertically while actively recognizing or generating
            if (isActiveTracking && boxHeight > 80.dp.toPx()) {
                val beamHeight = 36.dp.toPx()
                val beamY = top + (boxHeight - beamHeight) * pulse
                drawRoundRect(
                    brush = Brush.verticalGradient(
                        colors = listOf(
                            Color.Transparent,
                            TrackingCyan.copy(alpha = 0.22f),
                            Color.Transparent,
                        ),
                        startY = beamY,
                        endY = beamY + beamHeight,
                    ),
                    topLeft = Offset(left + 4.dp.toPx(), beamY),
                    size = Size(boxWidth - 8.dp.toPx(), beamHeight),
                    cornerRadius = CornerRadius(8.dp.toPx(), 8.dp.toPx()),
                )
            }

            // One-shot emerald completion frame expansion ripple
            val rippleVal = completionRipple.value
            if (isTranslated && rippleVal in 0.01f..0.99f) {
                val expand = 14.dp.toPx() * rippleVal
                drawRoundRect(
                    color = CompletedEmerald.copy(alpha = (1f - rippleVal) * 0.55f),
                    topLeft = Offset(left - expand, top - expand),
                    size = Size(boxWidth + expand * 2f, boxHeight + expand * 2f),
                    cornerRadius = CornerRadius(cornerRadius + expand * 0.4f, cornerRadius + expand * 0.4f),
                    style = Stroke(width = 2.5.dp.toPx()),
                )
            }

            // Build 4 sleek L-shaped rounded corner brackets
            val cornersPath = Path().apply {
                // Top-left
                moveTo(left, top + cornerLength)
                lineTo(left, top + cornerRadius)
                quadraticTo(left, top, left + cornerRadius, top)
                lineTo(left + cornerLength, top)

                // Top-right
                moveTo(right - cornerLength, top)
                lineTo(right - cornerRadius, top)
                quadraticTo(right, top, right, top + cornerRadius)
                lineTo(right, top + cornerLength)

                // Bottom-right
                moveTo(right, bottom - cornerLength)
                lineTo(right, bottom - cornerRadius)
                quadraticTo(right, bottom, right - cornerRadius, bottom)
                lineTo(right - cornerLength, bottom)

                // Bottom-left
                moveTo(left + cornerLength, bottom)
                lineTo(left + cornerRadius, bottom)
                quadraticTo(left, bottom, left, bottom - cornerRadius)
                lineTo(left, bottom - cornerLength)
            }

            // Outer soft glow aura when active or completed
            if (isActiveTracking || isTranslated) {
                val glowAlpha = if (isActiveTracking) 0.22f + 0.16f * pulse else 0.30f
                drawPath(
                    path = cornersPath,
                    color = bracketColor.copy(alpha = glowAlpha),
                    style = Stroke(
                        width = strokePx * 3.2f,
                        cap = StrokeCap.Round,
                        join = StrokeJoin.Round,
                    ),
                )
            }

            drawPath(
                path = cornersPath,
                color = bracketColor,
                style = Stroke(
                    width = strokePx,
                    cap = StrokeCap.Round,
                    join = StrokeJoin.Round,
                ),
            )
        }

        AnimatedVisibility(
            visible = showHint,
            enter = fadeIn(tween(240)),
            exit = fadeOut(tween(160)),
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 14.dp),
        ) {
            Surface(
                color = CameraPillBg,
                shape = SrtShapes.Pill,
                border = BorderStroke(1.dp, CameraPillBorder),
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Icon(
                        imageVector = Icons.Default.PanTool,
                        contentDescription = null,
                        tint = BrandBlueLight,
                        modifier = Modifier.size(14.dp),
                    )
                    Text(
                        text = stringResource(R.string.hand_guide),
                        color = Color.White.copy(alpha = 0.9f),
                        style = MaterialTheme.typography.labelSmall,
                    )
                }
            }
        }
    }
}

@Composable
private fun TranslatorTopBar(
    signLanguage: String,
    outputLanguage: String,
    onFlipCamera: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val haptic = LocalHapticFeedback.current
    val flipInteraction = remember { MutableInteractionSource() }
    var flipTargetDegrees by remember { mutableFloatStateOf(0f) }
    val flipRotation by animateFloatAsState(
        targetValue = flipTargetDegrees,
        animationSpec = SrtMotion.SnappySpring,
        label = "flip-camera-rotation",
    )

    Row(
        modifier = modifier
            .statusBarsPadding()
            .padding(start = 16.dp, end = 16.dp, top = 10.dp, bottom = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Surface(
            color = CameraPillBg,
            shape = CircleShape,
            border = BorderStroke(1.dp, CameraPillBorder),
            modifier = Modifier.size(38.dp),
        ) {
            Box(contentAlignment = Alignment.Center) {
                Icon(
                    imageVector = Icons.Default.Translate,
                    contentDescription = null,
                    tint = Color.White,
                    modifier = Modifier.size(19.dp),
                )
            }
        }
        Text(
            text = stringResource(R.string.app_name),
            modifier = Modifier.weight(1f),
            color = Color.White,
            style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.SemiBold,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        Surface(
            color = CameraPillBg,
            shape = SrtShapes.Pill,
            border = BorderStroke(1.dp, CameraPillBorder),
        ) {
            Text(
                text = "$signLanguage → $outputLanguage",
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                color = Color.White,
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
        FilledIconButton(
            onClick = {
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                flipTargetDegrees += 180f
                onFlipCamera()
            },
            interactionSource = flipInteraction,
            modifier = Modifier
                .size(44.dp)
                .pressBounce(flipInteraction, pressedScale = 0.88f),
            colors = IconButtonDefaults.filledIconButtonColors(
                containerColor = CameraPillBg,
                contentColor = Color.White,
            ),
        ) {
            Icon(
                imageVector = Icons.Default.FlipCameraAndroid,
                contentDescription = stringResource(R.string.flip_camera),
                modifier = Modifier
                    .size(20.dp)
                    .graphicsLayer { rotationZ = flipRotation },
            )
        }
    }
}

@Composable
private fun ModeBadgePill(
    mode: SentenceGenerationMode,
    modifier: Modifier = Modifier,
) {
    val isOffline = mode == SentenceGenerationMode.Offline
    Surface(
        modifier = modifier,
        color = CameraPillBg,
        shape = SrtShapes.Pill,
        border = BorderStroke(1.dp, CameraPillBorder),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp),
        ) {
            Icon(
                imageVector = if (isOffline) Icons.Default.PhoneAndroid else Icons.Default.CloudQueue,
                contentDescription = null,
                tint = BrandBlueLight,
                modifier = Modifier.size(14.dp),
            )
            Text(
                text = stringResource(if (isOffline) R.string.mode_badge_offline else R.string.mode_badge_online),
                color = Color.White.copy(alpha = 0.92f),
                style = MaterialTheme.typography.labelSmall,
                maxLines = 1,
            )
        }
    }
}

@Composable
private fun RecognitionStatus(
    phase: RecognitionPhase,
    modifier: Modifier = Modifier,
) {
    val label = when (phase) {
        RecognitionPhase.WaitingForHand -> stringResource(R.string.recognition_waiting)
        RecognitionPhase.Recognizing -> stringResource(R.string.recognition_in_progress)
        RecognitionPhase.Translated -> stringResource(R.string.recognition_complete)
        RecognitionPhase.NoMatch -> stringResource(R.string.recognition_no_match)
        RecognitionPhase.Generating -> stringResource(R.string.sentence_processing)
        RecognitionPhase.TranslationError -> stringResource(R.string.sentence_needs_retry)
    }
    val statusColor by animateColorAsState(
        targetValue = when (phase) {
            RecognitionPhase.WaitingForHand -> WarningColor
            RecognitionPhase.Recognizing -> TrackingCyan
            RecognitionPhase.Translated -> CompletedEmerald
            RecognitionPhase.NoMatch -> WarningColor
            RecognitionPhase.Generating -> TrackingCyan
            RecognitionPhase.TranslationError -> WarningColor
        },
        animationSpec = tween(240),
        label = "recognition-color",
    )
    val borderColor by animateColorAsState(
        targetValue = when (phase) {
            RecognitionPhase.Recognizing, RecognitionPhase.Generating -> TrackingCyan.copy(alpha = 0.58f)
            RecognitionPhase.Translated -> CompletedEmerald.copy(alpha = 0.62f)
            RecognitionPhase.TranslationError, RecognitionPhase.NoMatch -> WarningColor.copy(alpha = 0.55f)
            RecognitionPhase.WaitingForHand -> CameraPillBorder
        },
        animationSpec = tween(240),
        label = "recognition-border",
    )
    val dotPulse = rememberPulseState(
        enabled = phase == RecognitionPhase.WaitingForHand ||
            phase == RecognitionPhase.NoMatch ||
            phase == RecognitionPhase.TranslationError,
        durationMs = 1200,
    )

    Surface(
        modifier = modifier
            .animateContentSize(animationSpec = SrtMotion.SizeSpring)
            .semantics { liveRegion = LiveRegionMode.Polite },
        color = CameraPillBg,
        shape = RoundedCornerShape(18.dp),
        border = BorderStroke(1.dp, borderColor),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            if (phase == RecognitionPhase.Generating || phase == RecognitionPhase.Recognizing) {
                Surface(
                    color = Color.White.copy(alpha = 0.94f),
                    shape = RoundedCornerShape(10.dp),
                ) {
                    TranslationMotion(TranslationMotion.Waveform, Modifier.size(26.dp), loop = true)
                }
            } else if (phase == RecognitionPhase.Translated) {
                TranslationMotion(TranslationMotion.Complete, Modifier.size(26.dp))
            } else {
                Box(
                    modifier = Modifier.size(16.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        val pulse = dotPulse.value
                        drawCircle(
                            color = statusColor.copy(alpha = 0.36f * (1f - pulse * 0.55f)),
                            radius = (5.dp + 3.dp * pulse).toPx(),
                        )
                        drawCircle(
                            color = statusColor,
                            radius = 4.dp.toPx(),
                        )
                    }
                }
            }
            AnimatedContent(
                targetState = label,
                transitionSpec = {
                    (fadeIn(tween(180)) + scaleIn(initialScale = 0.94f, animationSpec = tween(180))) togetherWith
                        fadeOut(tween(110))
                },
                label = "recognition-label",
            ) { text ->
                Text(
                    text = text,
                    color = Color.White,
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

@Composable
fun CameraPreview(onStartCamera: (PreviewView) -> Unit) {
    AndroidView(
        factory = { context ->
            PreviewView(context).apply {
                implementationMode = PreviewView.ImplementationMode.COMPATIBLE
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
    Canvas(modifier = Modifier.fillMaxSize()) {
        val frame = frameProvider()
        val landmarks = frame.handLandmarks
        if (landmarks.isNullOrEmpty()) return@Canvas
        drawSkeletonLandmarks(
            handLandmarks = landmarks,
            inputWidth = frame.inputWidth,
            inputHeight = frame.inputHeight,
            rotationDegrees = frame.rotationDegrees,
            cropLeft = frame.cropLeft,
            cropTop = frame.cropTop,
            cropRight = frame.cropRight,
            cropBottom = frame.cropBottom,
            mirrorHorizontally = mirrorHorizontally,
        )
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
    Canvas(modifier = Modifier.fillMaxSize()) {
        drawSkeletonLandmarks(
            handLandmarks = handLandmarks,
            inputWidth = inputWidth,
            inputHeight = inputHeight,
            rotationDegrees = rotationDegrees,
            cropLeft = cropLeft,
            cropTop = cropTop,
            cropRight = cropRight,
            cropBottom = cropBottom,
            mirrorHorizontally = mirrorHorizontally,
        )
    }
}

private fun androidx.compose.ui.graphics.drawscope.DrawScope.drawSkeletonLandmarks(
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
        val glowStroke = 6.5.dp.toPx()
        val lineStroke = 2.6.dp.toPx()
        val tipHaloRadius = 8.5.dp.toPx()
        val tipRingRadius = 4.8.dp.toPx()
        val tipCoreRadius = 3.0.dp.toPx()
        val wristHaloRadius = 7.5.dp.toPx()
        val wristRingRadius = 5.2.dp.toPx()
        val wristCoreRadius = 3.2.dp.toPx()
        val jointRingRadius = 4.2.dp.toPx()
        val jointCoreRadius = 2.5.dp.toPx()

        handLandmarks.forEach { handLandmark ->
            val projected = handLandmark.map { pt ->
                val dpPoint = landmarkDisplayPoint(
                    x = pt.x,
                    y = pt.y,
                    inputWidth = inputWidth,
                    inputHeight = inputHeight,
                    rotationDegrees = rotationDegrees,
                    cropLeft = cropLeft,
                    cropTop = cropTop,
                    cropRight = cropRight,
                    cropBottom = cropBottom,
                    mirrorHorizontally = mirrorHorizontally,
                    viewportWidth = size.width,
                    viewportHeight = size.height,
                )
                Offset(dpPoint.x, dpPoint.y)
            }

            // Pass 1: luminous outer cyan glow under bones
            HandLandmarker.HAND_CONNECTIONS.forEach { connection ->
                val start = projected[connection.start()]
                val end = projected[connection.end()]
                drawLine(
                    color = TrackingCyan.copy(alpha = 0.30f),
                    start = start,
                    end = end,
                    strokeWidth = glowStroke,
                    cap = StrokeCap.Round,
                )
            }

            // Pass 2: crisp inner bones
            HandLandmarker.HAND_CONNECTIONS.forEach { connection ->
                val start = projected[connection.start()]
                val end = projected[connection.end()]
                drawLine(
                    color = Color.White.copy(alpha = 0.94f),
                    start = start,
                    end = end,
                    strokeWidth = lineStroke,
                    cap = StrokeCap.Round,
                )
            }

            // Pass 3: hierarchical luminous joints (fingertips > wrist > knuckles)
            projected.forEachIndexed { idx, center ->
                when {
                    idx in FingertipIndices -> {
                        drawCircle(
                            color = TrackingCyan.copy(alpha = 0.38f),
                            radius = tipHaloRadius,
                            center = center,
                        )
                        drawCircle(
                            color = Color.White,
                            radius = tipRingRadius,
                            center = center,
                        )
                        drawCircle(
                            color = TrackingCyan,
                            radius = tipCoreRadius,
                            center = center,
                        )
                    }
                    idx == 0 -> {
                        drawCircle(
                            color = BrandBlueLight.copy(alpha = 0.35f),
                            radius = wristHaloRadius,
                            center = center,
                        )
                        drawCircle(
                            color = Color.White,
                            radius = wristRingRadius,
                            center = center,
                        )
                        drawCircle(
                            color = BrandBlue,
                            radius = wristCoreRadius,
                            center = center,
                        )
                    }
                    else -> {
                        drawCircle(
                            color = Color.White.copy(alpha = 0.94f),
                            radius = jointRingRadius,
                            center = center,
                        )
                        drawCircle(
                            color = BrandBlueLight,
                            radius = jointCoreRadius,
                            center = center,
                        )
                    }
                }
            }
        }
}
