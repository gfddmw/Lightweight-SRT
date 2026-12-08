package com.example.srt_app.ui

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.pm.ActivityInfo
import android.os.Build
import android.view.Surface
import androidx.activity.compose.BackHandler
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.displayCutout
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.isImeVisible
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.union
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.automirrored.filled.VolumeUp
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.ScreenRotation
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.view.WindowCompat
import com.example.srt_app.R
import com.example.srt_app.ml.SentenceEntry
import com.example.srt_app.ml.SentenceStatus
import com.example.srt_app.ui.components.SrtMonogramAvatar
import com.example.srt_app.ui.theme.SrtDimens
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.ui.theme.SrtTheme
import com.example.srt_app.ui.theme.SrtTypography
import com.example.srt_app.utils.CommunicationCardData
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

enum class FaceToFaceTab {
    Translation,
    Card,
}

/**
 * UI-layer isolated representation of a typed/quick-reply chat message.
 * Strictly decoupled from SentenceTranslationController.previousSentences.
 * [afterEntryId] anchors the turn chronologically right after the latest SentenceEntry at send time.
 * [fromFlippedSide] records whether the message was sent while the sheet was flipped 180°.
 */
data class PartnerReplyTurn(
    val id: Long,
    val text: String,
    val afterEntryId: Long? = null,
    val fromFlippedSide: Boolean = false,
)

private sealed interface FaceToFaceChatItem {
    val key: String
    val text: String

    data class Translation(val id: Long, override val text: String) : FaceToFaceChatItem {
        override val key: String = "tr_$id"
    }

    data class Chat(val turn: PartnerReplyTurn) : FaceToFaceChatItem {
        override val key: String = "chat_${turn.id}"
        override val text: String = turn.text
    }
}

private fun buildFaceToFaceChatFeed(
    sentenceEntries: List<SentenceEntry>,
    fallbackTranslation: String,
    chatMessages: List<PartnerReplyTurn>,
): List<FaceToFaceChatItem> {
    val completedEntries = sentenceEntries.filter { it.status == SentenceStatus.Complete && it.text.isNotBlank() }
    val result = ArrayList<FaceToFaceChatItem>(completedEntries.size + chatMessages.size + 1)

    if (completedEntries.isEmpty()) {
        if (fallbackTranslation.isNotBlank()) {
            result.add(FaceToFaceChatItem.Translation(id = 0L, text = fallbackTranslation))
        }
        chatMessages.forEach { result.add(FaceToFaceChatItem.Chat(it)) }
        return result
    }

    val entryIds = completedEntries.mapTo(HashSet()) { it.id }
    val messagesByAnchor = chatMessages.groupBy { it.afterEntryId }

    // Messages sent before any completed translation existed
    messagesByAnchor[null]?.forEach { result.add(FaceToFaceChatItem.Chat(it)) }

    completedEntries.forEach { entry ->
        result.add(FaceToFaceChatItem.Translation(id = entry.id, text = entry.text))
        messagesByAnchor[entry.id]?.forEach { result.add(FaceToFaceChatItem.Chat(it)) }
    }

    // Any messages anchored to a non-completed or removed entry appear chronologically at the bottom
    chatMessages.forEach { msg ->
        val anchor = msg.afterEntryId
        if (anchor != null && anchor !in entryIds) {
            result.add(FaceToFaceChatItem.Chat(msg))
        }
    }
    return result
}

private tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}

private fun Activity.currentSurfaceRotation(fallbackView: android.view.View): Int {
    val display = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
        this.display ?: fallbackView.display
    } else {
        @Suppress("DEPRECATION")
        fallbackView.display ?: windowManager.defaultDisplay
    }
    return display?.rotation ?: Surface.ROTATION_0
}

private fun oppositeScreenOrientation(baseRotation: Int): Int = when (baseRotation) {
    Surface.ROTATION_0 -> ActivityInfo.SCREEN_ORIENTATION_REVERSE_PORTRAIT
    Surface.ROTATION_180 -> ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
    Surface.ROTATION_90 -> ActivityInfo.SCREEN_ORIENTATION_REVERSE_LANDSCAPE
    Surface.ROTATION_270 -> ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE
    else -> ActivityInfo.SCREEN_ORIENTATION_REVERSE_PORTRAIT
}

private fun oppositeSurfaceRotation(baseRotation: Int): Int = (baseRotation + 2) % 4

/**
 * 100% opaque top-level Face-to-Face sheet with two strictly separated modes:
 * - [FaceToFaceTab.Translation] (opened from main translator screen):
 *   Mutual text-chat interface showing current sign translations + live typed/quick-reply messages
 *   rendered directly on screen, with "快捷回复" chips, text input, 180° flip, and TTS playback.
 * - [FaceToFaceTab.Card] (opened only from ProfileScreen):
 *   Pure Personal Communication Card display with 180° flip and TTS playback — no reply/input UI.
 */
@OptIn(ExperimentalLayoutApi::class, ExperimentalFoundationApi::class)
@Composable
fun FaceToFaceSheet(
    translationText: String = "",
    communicationCard: CommunicationCardData = CommunicationCardData("", "", ""),
    initialTab: FaceToFaceTab = FaceToFaceTab.Translation,
    onDismiss: () -> Unit,
    onSpeak: (String) -> Unit,
    onPartnerReply: (String) -> Unit = {},
    modifier: Modifier = Modifier,
    sentenceEntries: List<SentenceEntry> = emptyList(),
    chatMessages: List<PartnerReplyTurn>? = null,
    onSendMessage: ((text: String, fromFlippedSide: Boolean) -> Unit)? = null,
) {
    val haptic = LocalHapticFeedback.current
    val focusManager = LocalFocusManager.current
    val keyboardController = LocalSoftwareKeyboardController.current
    val view = LocalView.current
    val activity = remember(view) { view.context.findActivity() }
    val extended = SrtTheme.colors
    val inputFocusRequester = remember { FocusRequester() }
    val backdropInteraction = remember { MutableInteractionSource() }
    val inputSurfaceInteraction = remember { MutableInteractionSource() }

    val isCardOnly = initialTab == FaceToFaceTab.Card

    var isFlipped by rememberSaveable { mutableStateOf(false) }
    var useSoftwareFlip by remember { mutableStateOf(false) }
    var baseRotation by rememberSaveable { mutableIntStateOf(Surface.ROTATION_0) }
    var savedOriginalOrientation by rememberSaveable {
        mutableIntStateOf(activity?.requestedOrientation ?: ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED)
    }
    var replyDraft by rememberSaveable { mutableStateOf("") }
    var isInputFocused by remember { mutableStateOf(false) }
    var localMessages by remember { mutableStateOf<List<PartnerReplyTurn>>(emptyList()) }
    var nextLocalId by remember { mutableStateOf(1L) }

    val effectiveMessages = chatMessages ?: localMessages
    val chatFeed = remember(sentenceEntries, translationText, effectiveMessages) {
        buildFaceToFaceChatFeed(
            sentenceEntries = sentenceEntries,
            fallbackTranslation = translationText,
            chatMessages = effectiveMessages,
        )
    }
    val chatListState = rememberLazyListState()
    val scope = rememberCoroutineScope()
    var lastChatViewportHeight by remember { mutableIntStateOf(0) }

    LaunchedEffect(chatFeed.size) {
        if (!isCardOnly && chatFeed.isNotEmpty()) {
            chatListState.animateScrollToItem(chatFeed.lastIndex)
        }
    }

    // Ensure status bar clock & icons switch to dark ink over the light Face-to-Face sheet, and restore on close
    DisposableEffect(view, extended.isDark) {
        val window = activity?.window
        val controller = window?.let { WindowCompat.getInsetsController(it, view) }
        val previousLightStatus = controller?.isAppearanceLightStatusBars
        controller?.isAppearanceLightStatusBars = !extended.isDark
        onDispose {
            if (previousLightStatus != null) {
                controller.isAppearanceLightStatusBars = previousLightStatus
            }
        }
    }

    // Guarantee original orientation is restored when sheet closes
    DisposableEffect(activity) {
        onDispose {
            if (isFlipped && activity != null && !activity.isChangingConfigurations) {
                activity.requestedOrientation = savedOriginalOrientation
            }
        }
    }

    // Verify OS 180° rotation took effect; fall back to software rotation only if OS/window blocks it
    LaunchedEffect(isFlipped, activity) {
        val act = activity
        if (isFlipped) {
            if (act == null) {
                useSoftwareFlip = true
                return@LaunchedEffect
            }
            val targetOrientation = oppositeScreenOrientation(baseRotation)
            val targetRotation = oppositeSurfaceRotation(baseRotation)
            if (act.requestedOrientation != targetOrientation) {
                act.requestedOrientation = targetOrientation
            }

            val deadlineMs = System.currentTimeMillis() + 360L
            while (System.currentTimeMillis() < deadlineMs) {
                if (act.currentSurfaceRotation(view) == targetRotation) {
                    useSoftwareFlip = false
                    return@LaunchedEffect
                }
                delay(40)
            }
            if (act.currentSurfaceRotation(view) != targetRotation) {
                act.requestedOrientation = savedOriginalOrientation
                useSoftwareFlip = true
            }
        } else {
            useSoftwareFlip = false
            if (act != null && act.requestedOrientation != savedOriginalOrientation) {
                act.requestedOrientation = savedOriginalOrientation
            }
        }
    }

    BackHandler(onBack = {
        if (isFlipped && activity != null) {
            activity.requestedOrientation = savedOriginalOrientation
        }
        onDismiss()
    })

    // Show IME reliably after focus commits. Only un-flip in software-fallback mode where OS IME cannot rotate 180°.
    LaunchedEffect(isInputFocused, useSoftwareFlip) {
        if (isInputFocused && !isCardOnly) {
            if (isFlipped && useSoftwareFlip) {
                isFlipped = false
            }
            keyboardController?.show()
        }
    }

    val reducedMotion = rememberReducedMotion()
    val softwareFlipDegreesState = animateFloatAsState(
        targetValue = if (isFlipped && useSoftwareFlip) 180f else 0f,
        animationSpec = SrtMotion.SpatialSpring,
        label = "f2f-flip-degrees",
    )

    val resolvedName = communicationCard.name.ifBlank { stringResource(R.string.comm_card_default_name) }
    val resolvedHabit = communicationCard.habit.ifBlank { stringResource(R.string.comm_card_default_habit) }
    val resolvedBio = communicationCard.bio.ifBlank { stringResource(R.string.comm_card_default_bio) }
    val activeSpeechText = if (isCardOnly) {
        "$resolvedName，$resolvedBio"
    } else {
        chatFeed.lastOrNull()?.text.orEmpty()
    }

    val quickReplies = listOf(
        stringResource(R.string.f2f_quick_reply_1),
        stringResource(R.string.f2f_quick_reply_2),
        stringResource(R.string.f2f_quick_reply_3),
        stringResource(R.string.f2f_quick_reply_4),
    )

    fun dismissIme() {
        if (isInputFocused) {
            focusManager.clearFocus()
        } else {
            keyboardController?.hide()
        }
    }

    fun toggleFlip() {
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        dismissIme()
        if (!isFlipped) {
            activity?.let { act ->
                savedOriginalOrientation = act.requestedOrientation
                val currentRot = act.currentSurfaceRotation(view)
                baseRotation = currentRot
                useSoftwareFlip = false
                act.requestedOrientation = oppositeScreenOrientation(currentRot)
            }
            isFlipped = true
        } else {
            useSoftwareFlip = false
            activity?.let { act ->
                act.requestedOrientation = savedOriginalOrientation
            }
            isFlipped = false
        }
    }

    fun sendChatMessage(raw: String) {
        val cleaned = raw.trim()
        if (cleaned.isEmpty()) return
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        val sentFromFlipped = isFlipped
        if (chatMessages == null) {
            val anchorId = sentenceEntries.lastOrNull()?.id
            localMessages = localMessages + PartnerReplyTurn(
                id = nextLocalId++,
                text = cleaned,
                afterEntryId = anchorId,
                fromFlippedSide = sentFromFlipped,
            )
        }
        if (onSendMessage != null) {
            onSendMessage(cleaned, sentFromFlipped)
        } else {
            onPartnerReply(cleaned)
        }
        replyDraft = ""
    }

    // 100% opaque top-level surface — consumes stray taps so nothing bleeds through to underlying viewfinder
    Surface(
        modifier = modifier
            .fillMaxSize()
            .clickable(
                interactionSource = backdropInteraction,
                indication = null,
                onClick = { dismissIme() },
            ),
        color = extended.paperElevated,
        contentColor = MaterialTheme.colorScheme.onSurface,
    ) {
        BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
            val isCompactHeight = maxHeight < 500.dp
            // Only observe isImeVisible in compact landscape so portrait IME open/close causes ZERO recompositions.
            val hideChromeForCompactIme = !isCardOnly && isCompactHeight && WindowInsets.isImeVisible

            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .windowInsetsPadding(
                        WindowInsets.statusBars
                            .union(WindowInsets.displayCutout)
                            .only(WindowInsetsSides.Top + WindowInsetsSides.Horizontal),
                    ),
            ) {
                // Single-mode clean header (no cross-tab switcher)
                if (!hideChromeForCompactIme) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(
                                start = SrtDimens.Xl,
                                end = SrtDimens.Sm,
                                top = if (isCompactHeight) 4.dp else SrtDimens.Sm,
                                bottom = if (isCompactHeight) 4.dp else SrtDimens.Sm,
                            ),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            Box(
                                modifier = Modifier
                                    .width(4.dp)
                                    .height(18.dp)
                                    .background(MaterialTheme.colorScheme.primary, SrtShapes.Full),
                            )
                            Text(
                                text = stringResource(
                                    if (isCardOnly) R.string.f2f_tab_card else R.string.f2f_tab_translation,
                                ),
                                style = SrtTypography.TitleMd,
                                fontWeight = FontWeight.SemiBold,
                                color = MaterialTheme.colorScheme.onSurface,
                            )
                        }
                        IconButton(
                            onClick = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                dismissIme()
                                if (isFlipped && activity != null) {
                                    activity.requestedOrientation = savedOriginalOrientation
                                }
                                onDismiss()
                            },
                            modifier = Modifier.defaultMinSize(
                                minWidth = SrtDimens.MinTouchTarget,
                                minHeight = SrtDimens.MinTouchTarget,
                            ),
                        ) {
                            Icon(
                                imageVector = Icons.Default.Close,
                                contentDescription = stringResource(R.string.f2f_close),
                                tint = MaterialTheme.colorScheme.onSurface,
                            )
                        }
                    }

                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
                }

                if (isCardOnly) {
                    // Pure Personal Communication Card showcase (no reply/chat controls)
                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth()
                            .graphicsLayer {
                                rotationZ = if (reducedMotion) {
                                    if (isFlipped && useSoftwareFlip) 180f else 0f
                                } else {
                                    softwareFlipDegreesState.value
                                }
                                clip = true
                            }
                            .verticalScroll(rememberScrollState())
                            .padding(
                                horizontal = SrtDimens.Xxl,
                                vertical = if (isCompactHeight) SrtDimens.Lg else SrtDimens.Xxl,
                            ),
                        verticalArrangement = Arrangement.spacedBy(if (isCompactHeight) 14.dp else 20.dp),
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(14.dp),
                        ) {
                            SrtMonogramAvatar(
                                name = resolvedName,
                                avatarUrl = communicationCard.avatarUrl,
                                size = if (isCompactHeight) 48.dp else 60.dp,
                            )
                            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                Text(
                                    text = resolvedName,
                                    style = SrtTypography.HeadlineLg,
                                    color = MaterialTheme.colorScheme.onSurface,
                                )
                                Surface(
                                    color = MaterialTheme.colorScheme.primaryContainer,
                                    shape = SrtShapes.Pill,
                                ) {
                                    Text(
                                        text = resolvedHabit,
                                        style = SrtTypography.LabelSm,
                                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                                    )
                                }
                            }
                        }
                        SelectionContainer {
                            Text(
                                text = resolvedBio,
                                style = if (isCompactHeight) {
                                    SrtTypography.FaceToFaceDisplay.copy(fontSize = 22.sp, lineHeight = 32.sp)
                                } else {
                                    SrtTypography.FaceToFaceDisplay.copy(fontSize = 28.sp, lineHeight = 40.sp)
                                },
                                color = MaterialTheme.colorScheme.onSurface,
                            )
                        }
                    }

                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)

                    // Card-only bottom action bar: Flip 180° + Speak
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(extended.paperStage)
                            .windowInsetsPadding(
                                WindowInsets.navigationBars
                                    .union(WindowInsets.displayCutout)
                                    .only(WindowInsetsSides.Bottom),
                            )
                            .padding(horizontal = SrtDimens.Lg, vertical = SrtDimens.Md),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        FlipOrientationButton(
                            isFlipped = isFlipped,
                            onClick = { toggleFlip() },
                            modifier = Modifier.weight(1f),
                        )
                        SpeakActionButton(
                            enabled = activeSpeechText.isNotBlank(),
                            onClick = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                if (activeSpeechText.isNotBlank()) onSpeak(activeSpeechText)
                            },
                            modifier = Modifier.weight(1f),
                        )
                    }
                } else {
                    // Translation + Mutual Chat view
                    if (hideChromeForCompactIme) {
                        val contextPreview = chatFeed.lastOrNull()?.text
                            ?: stringResource(R.string.f2f_empty_translation)
                        Row(
                            modifier = Modifier
                                .weight(1f)
                                .fillMaxWidth()
                                .padding(horizontal = SrtDimens.Lg, vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            Box(
                                modifier = Modifier
                                    .width(3.dp)
                                    .height(20.dp)
                                    .background(MaterialTheme.colorScheme.primary, SrtShapes.Full),
                            )
                            Text(
                                text = contextPreview,
                                style = SrtTypography.TitleMd,
                                color = MaterialTheme.colorScheme.onSurface,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f),
                            )
                        }
                    } else {
                        Column(
                            modifier = Modifier
                                .weight(1f)
                                .fillMaxWidth()
                                .graphicsLayer {
                                    rotationZ = if (reducedMotion) {
                                        if (isFlipped && useSoftwareFlip) 180f else 0f
                                    } else {
                                        softwareFlipDegreesState.value
                                    }
                                    clip = true
                                },
                        ) {
                            // Live scrollable mutual conversation feed (sign translations + typed messages)
                            LazyColumn(
                                state = chatListState,
                                modifier = Modifier
                                    .weight(1f)
                                    .fillMaxWidth()
                                    .onSizeChanged { newSize ->
                                        val prev = lastChatViewportHeight
                                        lastChatViewportHeight = newSize.height
                                        // When IME rises and compresses viewport height, keep the latest turn visible
                                        // without subscribing to WindowInsets.isImeVisible in portrait.
                                        if (prev > 0 && newSize.height < prev && chatFeed.isNotEmpty()) {
                                            scope.launch {
                                                chatListState.animateScrollToItem(chatFeed.lastIndex)
                                            }
                                        }
                                    },
                                contentPadding = PaddingValues(
                                    horizontal = SrtDimens.Xl,
                                    vertical = if (isCompactHeight) SrtDimens.Md else SrtDimens.Lg,
                                ),
                                verticalArrangement = Arrangement.spacedBy(14.dp),
                            ) {
                                if (chatFeed.isEmpty()) {
                                    item(key = "empty") {
                                        Column(
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .padding(top = 8.dp),
                                            verticalArrangement = Arrangement.spacedBy(12.dp),
                                        ) {
                                            Box(
                                                modifier = Modifier
                                                    .width(36.dp)
                                                    .height(3.dp)
                                                    .background(MaterialTheme.colorScheme.primary, SrtShapes.Full),
                                            )
                                            Text(
                                                text = stringResource(R.string.f2f_empty_translation),
                                                style = SrtTypography.TranscriptHero,
                                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                            )
                                        }
                                    }
                                } else {
                                    itemsIndexed(chatFeed, key = { _, item -> item.key }) { index, item ->
                                        val isLatest = index == chatFeed.lastIndex
                                        when (item) {
                                            is FaceToFaceChatItem.Translation -> {
                                                val ruleColor = if (isLatest) {
                                                    MaterialTheme.colorScheme.primary
                                                } else {
                                                    MaterialTheme.colorScheme.outlineVariant
                                                }
                                                Box(
                                                    modifier = Modifier
                                                        .fillMaxWidth()
                                                        .animateItem(
                                                            fadeInSpec = tween(180, easing = SrtMotion.EmphasizedDecelerateEasing),
                                                            placementSpec = SrtMotion.PlacementSpring,
                                                            fadeOutSpec = tween(140),
                                                        )
                                                        .drawBehind {
                                                            val ruleWidth = 3.dp.toPx()
                                                            val padY = 4.dp.toPx()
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
                                                    SelectionContainer(modifier = Modifier.fillMaxWidth()) {
                                                        Text(
                                                            text = item.text,
                                                            style = when {
                                                                isLatest && isCompactHeight ->
                                                                    SrtTypography.FaceToFaceDisplay.copy(
                                                                        fontSize = 22.sp,
                                                                        lineHeight = 30.sp,
                                                                    )
                                                                isLatest ->
                                                                    SrtTypography.FaceToFaceDisplay.copy(
                                                                        fontSize = 28.sp,
                                                                        lineHeight = 38.sp,
                                                                    )
                                                                else -> SrtTypography.TranscriptHero
                                                            },
                                                            color = if (isLatest) {
                                                                MaterialTheme.colorScheme.onSurface
                                                            } else {
                                                                MaterialTheme.colorScheme.onSurfaceVariant
                                                            },
                                                        )
                                                    }
                                                }
                                            }

                                            is FaceToFaceChatItem.Chat -> {
                                                val isFromCurrentSide = item.turn.fromFlippedSide == isFlipped
                                                Row(
                                                    modifier = Modifier
                                                        .fillMaxWidth()
                                                        .animateItem(
                                                            fadeInSpec = tween(180, easing = SrtMotion.EmphasizedDecelerateEasing),
                                                            placementSpec = SrtMotion.PlacementSpring,
                                                            fadeOutSpec = tween(140),
                                                        ),
                                                    horizontalArrangement = if (isFromCurrentSide) {
                                                        Arrangement.End
                                                    } else {
                                                        Arrangement.Start
                                                    },
                                                ) {
                                                    Surface(
                                                        color = if (isFromCurrentSide) {
                                                            MaterialTheme.colorScheme.primaryContainer
                                                        } else {
                                                            extended.partnerBubbleBg
                                                        },
                                                        shape = SrtShapes.Lg,
                                                        border = BorderStroke(
                                                            1.dp,
                                                            if (isFromCurrentSide) {
                                                                MaterialTheme.colorScheme.primary.copy(alpha = 0.22f)
                                                            } else {
                                                                MaterialTheme.colorScheme.outlineVariant
                                                            },
                                                        ),
                                                        modifier = Modifier.widthIn(max = 310.dp),
                                                    ) {
                                                        SelectionContainer {
                                                            Text(
                                                                text = item.text,
                                                                style = if (isLatest) {
                                                                    SrtTypography.TranscriptHero.copy(
                                                                        fontSize = if (isCompactHeight) 18.sp else 22.sp,
                                                                        lineHeight = if (isCompactHeight) 26.sp else 31.sp,
                                                                    )
                                                                } else {
                                                                    SrtTypography.BodyMd.copy(
                                                                        fontSize = 17.sp,
                                                                        lineHeight = 24.sp,
                                                                    )
                                                                },
                                                                color = if (isFromCurrentSide) {
                                                                    MaterialTheme.colorScheme.onPrimaryContainer
                                                                } else {
                                                                    extended.partnerBubbleInk
                                                                },
                                                                modifier = Modifier.padding(
                                                                    horizontal = 16.dp,
                                                                    vertical = 11.dp,
                                                                ),
                                                            )
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // Compact single-row quick replies ("快捷回复") — stays stably mounted in portrait for zero-jank IME transitions
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(
                                        top = 2.dp,
                                        bottom = SrtDimens.Sm,
                                    )
                                    .horizontalScroll(rememberScrollState())
                                    .padding(horizontal = SrtDimens.Xl),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Text(
                                    text = stringResource(R.string.f2f_partner_reply_heading),
                                    style = SrtTypography.LabelSm,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                                quickReplies.forEach { phrase ->
                                    val chipInteraction = remember(phrase) { MutableInteractionSource() }
                                    Surface(
                                        color = extended.partnerBubbleBg,
                                        shape = SrtShapes.Md,
                                        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                                        modifier = Modifier
                                            .heightIn(min = 40.dp)
                                            .pressBounce(chipInteraction, pressedScale = 0.94f)
                                            .clickable(
                                                interactionSource = chipInteraction,
                                                indication = null,
                                                role = Role.Button,
                                            ) { sendChatMessage(phrase) },
                                    ) {
                                        Box(
                                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                                            contentAlignment = Alignment.Center,
                                        ) {
                                            Text(
                                                text = phrase,
                                                style = SrtTypography.LabelMd,
                                                color = extended.partnerBubbleInk,
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }

                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)

                    // Mutual chat input + Flip / Replay toolbar
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(extended.paperStage)
                            .windowInsetsPadding(
                                WindowInsets.navigationBars
                                    .union(WindowInsets.ime)
                                    .union(WindowInsets.displayCutout)
                                    .only(WindowInsetsSides.Bottom),
                            )
                            .padding(
                                horizontal = SrtDimens.Lg,
                                vertical = if (hideChromeForCompactIme) 6.dp else SrtDimens.Md,
                            ),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        val inputBorderColor by animateColorAsState(
                            targetValue = if (isInputFocused) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                MaterialTheme.colorScheme.outlineVariant
                            },
                            animationSpec = tween(160, easing = SrtMotion.StandardEasing),
                            label = "f2f-input-border",
                        )
                        val canSend = replyDraft.isNotBlank()
                        val sendTint by animateColorAsState(
                            targetValue = if (canSend) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.4f)
                            },
                            animationSpec = tween(160, easing = SrtMotion.StandardEasing),
                            label = "f2f-send-tint",
                        )
                        val sendScaleState = animateFloatAsState(
                            targetValue = if (canSend) 1f else 0.88f,
                            animationSpec = SrtMotion.SnappySpring,
                            label = "f2f-send-scale",
                        )
                        val sendInteraction = remember { MutableInteractionSource() }
                        Surface(
                            color = if (extended.isDark) extended.paperSubtle else extended.paperElevated,
                            shape = SrtShapes.Input,
                            border = BorderStroke(
                                width = if (isInputFocused) 1.5.dp else 1.dp,
                                color = inputBorderColor,
                            ),
                            modifier = Modifier.clickable(
                                interactionSource = inputSurfaceInteraction,
                                indication = null,
                            ) {
                                inputFocusRequester.requestFocus()
                                keyboardController?.show()
                            },
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(min = SrtDimens.MinTouchTarget)
                                    .padding(start = 12.dp, end = 4.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                TextField(
                                    value = replyDraft,
                                    onValueChange = { replyDraft = it },
                                    modifier = Modifier
                                        .weight(1f)
                                        .focusRequester(inputFocusRequester)
                                        .onFocusChanged { focusState ->
                                            isInputFocused = focusState.hasFocus
                                        },
                                    placeholder = {
                                        Text(
                                            text = stringResource(R.string.f2f_partner_input_hint),
                                            style = SrtTypography.BodySm,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        )
                                    },
                                    singleLine = true,
                                    textStyle = SrtTypography.BodyMd,
                                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                                    keyboardActions = KeyboardActions(onSend = { sendChatMessage(replyDraft) }),
                                    colors = TextFieldDefaults.colors(
                                        focusedContainerColor = Color.Transparent,
                                        unfocusedContainerColor = Color.Transparent,
                                        focusedIndicatorColor = Color.Transparent,
                                        unfocusedIndicatorColor = Color.Transparent,
                                        cursorColor = MaterialTheme.colorScheme.primary,
                                        focusedTextColor = MaterialTheme.colorScheme.onSurface,
                                        unfocusedTextColor = MaterialTheme.colorScheme.onSurface,
                                    ),
                                )
                                IconButton(
                                    onClick = { sendChatMessage(replyDraft) },
                                    enabled = canSend,
                                    interactionSource = sendInteraction,
                                    modifier = Modifier
                                        .defaultMinSize(
                                            minWidth = SrtDimens.MinTouchTarget,
                                            minHeight = SrtDimens.MinTouchTarget,
                                        )
                                        .pressBounce(sendInteraction, pressedScale = 0.88f),
                                ) {
                                    Icon(
                                        imageVector = Icons.AutoMirrored.Filled.Send,
                                        contentDescription = stringResource(R.string.send_reply),
                                        tint = sendTint,
                                        modifier = Modifier.graphicsLayer {
                                            if (!reducedMotion) {
                                                val s = sendScaleState.value
                                                scaleX = s
                                                scaleY = s
                                            }
                                        },
                                    )
                                }
                            }
                        }

                        if (!hideChromeForCompactIme) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                FlipOrientationButton(
                                    isFlipped = isFlipped,
                                    onClick = { toggleFlip() },
                                    modifier = Modifier.weight(1f),
                                )
                                SpeakActionButton(
                                    enabled = activeSpeechText.isNotBlank(),
                                    onClick = {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        if (activeSpeechText.isNotBlank()) onSpeak(activeSpeechText)
                                    },
                                    modifier = Modifier.weight(1f),
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun FlipOrientationButton(
    isFlipped: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val interactionSource = remember { MutableInteractionSource() }
    val reducedMotion = rememberReducedMotion()
    val containerColor by animateColorAsState(
        targetValue = if (isFlipped) {
            MaterialTheme.colorScheme.primaryContainer
        } else {
            Color.Transparent
        },
        animationSpec = tween(180, easing = SrtMotion.StandardEasing),
        label = "f2f-flip-bg",
    )
    val contentColor by animateColorAsState(
        targetValue = if (isFlipped) {
            MaterialTheme.colorScheme.onPrimaryContainer
        } else {
            MaterialTheme.colorScheme.primary
        },
        animationSpec = tween(180, easing = SrtMotion.StandardEasing),
        label = "f2f-flip-fg",
    )
    val borderColor by animateColorAsState(
        targetValue = if (isFlipped) {
            Color.Transparent
        } else {
            MaterialTheme.colorScheme.outlineVariant
        },
        animationSpec = tween(180, easing = SrtMotion.StandardEasing),
        label = "f2f-flip-border",
    )
    val iconRotationState = animateFloatAsState(
        targetValue = if (isFlipped) 180f else 0f,
        animationSpec = SrtMotion.SpatialSpring,
        label = "f2f-flip-icon",
    )
    OutlinedButton(
        onClick = onClick,
        interactionSource = interactionSource,
        shape = SrtShapes.TonalButton,
        colors = ButtonDefaults.outlinedButtonColors(
            containerColor = containerColor,
            contentColor = contentColor,
        ),
        border = BorderStroke(1.dp, borderColor),
        modifier = modifier
            .heightIn(min = SrtDimens.MinTouchTarget)
            .pressBounce(interactionSource),
    ) {
        Icon(
            imageVector = Icons.Default.ScreenRotation,
            contentDescription = null,
            modifier = Modifier
                .size(18.dp)
                .graphicsLayer {
                    rotationZ = if (reducedMotion) {
                        if (isFlipped) 180f else 0f
                    } else {
                        iconRotationState.value
                    }
                },
        )
        Spacer(Modifier.width(6.dp))
        Text(
            text = stringResource(
                if (isFlipped) R.string.f2f_flip_restore else R.string.f2f_flip_180,
            ),
            style = SrtTypography.LabelMd,
            fontWeight = FontWeight.SemiBold,
        )
    }
}

@Composable
private fun SpeakActionButton(
    enabled: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val interactionSource = remember { MutableInteractionSource() }
    Button(
        onClick = onClick,
        enabled = enabled,
        interactionSource = interactionSource,
        shape = SrtShapes.TonalButton,
        elevation = ButtonDefaults.buttonElevation(0.dp, 0.dp),
        modifier = modifier
            .heightIn(min = SrtDimens.MinTouchTarget)
            .pressBounce(interactionSource),
    ) {
        Icon(
            imageVector = Icons.AutoMirrored.Filled.VolumeUp,
            contentDescription = null,
            modifier = Modifier.size(18.dp),
        )
        Spacer(Modifier.width(6.dp))
        Text(
            text = stringResource(R.string.f2f_replay_tts),
            style = SrtTypography.LabelMd,
            fontWeight = FontWeight.SemiBold,
        )
    }
}
