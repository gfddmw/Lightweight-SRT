package com.example.srt_app.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Login
import androidx.compose.material.icons.automirrored.filled.Logout
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.OpenInFull
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.srt_app.BuildConfig
import com.example.srt_app.R
import com.example.srt_app.ml.SentenceGenerationMode
import com.example.srt_app.ui.components.SrtCard
import com.example.srt_app.ui.components.SrtMonogramAvatar
import com.example.srt_app.ui.components.SrtTopBar
import com.example.srt_app.ui.theme.SrtDimens
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.ui.theme.SrtTheme
import com.example.srt_app.ui.theme.SrtTypography
import com.example.srt_app.utils.CommunicationCardData

@Composable
fun ProfileScreen(
    onNavigateToTranslator: () -> Unit,
    onNavigateToSettings: () -> Unit,
    onNavigateToLogin: () -> Unit,
    onNavigateToEditProfile: () -> Unit,
    onLogout: () -> Unit = {},
    userName: String,
    userRole: String,
    avatarUrl: String,
    totalTranslations: Int,
    accuracy: Float,
    onNavigateToSentenceSettings: () -> Unit = {},
    sentenceMode: SentenceGenerationMode = SentenceGenerationMode.Offline,
    communicationCard: CommunicationCardData? = null,
    onSpeak: (String) -> Unit = {},
    onPartnerReply: (String) -> Unit = {},
    cloudAccountEnabled: Boolean = BuildConfig.SRT_CLOUD_ACCOUNT_ENABLED && BuildConfig.SRT_CLOUD_API_BASE_URL.isNotBlank(),
) {
    val isLoggedIn = userName.isNotBlank() && userName != "Guest" && userName != "访客"
    val haptic = LocalHapticFeedback.current
    var showLogoutDialog by remember { mutableStateOf(false) }
    var showCardFaceToFace by rememberSaveable { mutableStateOf(false) }

    val defaultName = stringResource(R.string.comm_card_default_name)
    val defaultHabit = stringResource(R.string.comm_card_default_habit)
    val defaultBio = stringResource(R.string.comm_card_default_bio)

    val effectiveCard = remember(communicationCard, userName, avatarUrl, isLoggedIn, defaultName, defaultHabit, defaultBio) {
        val rawName = communicationCard?.name?.takeIf { it.isNotBlank() }
            ?: if (isLoggedIn) userName else defaultName
        val rawHabit = communicationCard?.habit?.takeIf { it.isNotBlank() } ?: defaultHabit
        val rawBio = communicationCard?.bio?.takeIf { it.isNotBlank() } ?: defaultBio
        CommunicationCardData(
            name = rawName,
            habit = rawHabit,
            bio = rawBio,
            avatarUrl = communicationCard?.avatarUrl?.ifBlank { avatarUrl } ?: avatarUrl,
        )
    }

    Box(modifier = Modifier.fillMaxSize()) {
        Scaffold(
            containerColor = MaterialTheme.colorScheme.background,
            topBar = {
                SrtTopBar(
                    title = stringResource(R.string.comm_card_title),
                    subtitle = stringResource(R.string.comm_card_subtitle),
                    onBack = onNavigateToTranslator,
                )
            },
        ) { paddingValues ->
            LazyColumn(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(paddingValues)
                    .navigationBarsPadding()
                    .padding(horizontal = SrtDimens.ScreenHorizontal),
                verticalArrangement = Arrangement.spacedBy(SrtDimens.SectionSpacing),
            ) {
                // Hero: Human-first Personal Communication Card (works offline for guests!)
                item {
                    CommunicationCardHero(
                        card = effectiveCard,
                        onShowNow = {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            showCardFaceToFace = true
                        },
                        onEdit = {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            onNavigateToEditProfile()
                        },
                        modifier = Modifier.staggeredEntrance(0),
                    )
                }

                // Engine & Preferences group
                item {
                    SrtCard(modifier = Modifier.staggeredEntrance(1)) {
                        AccountItem(
                            icon = Icons.Default.AutoAwesome,
                            label = stringResource(R.string.sentence_settings),
                            subtitle = stringResource(
                                if (sentenceMode == SentenceGenerationMode.Offline) {
                                    R.string.motion_offline_caption
                                } else {
                                    R.string.motion_online_caption
                                },
                            ),
                            onClick = onNavigateToSentenceSettings,
                        )
                        HorizontalDivider(
                            modifier = Modifier.padding(horizontal = 16.dp),
                            color = MaterialTheme.colorScheme.outlineVariant,
                        )
                        AccountItem(
                            icon = Icons.Default.Settings,
                            label = stringResource(R.string.settings),
                            onClick = onNavigateToSettings,
                        )
                    }
                }

                // Quiet optional cloud account sync footer (hidden in pure offline builds unless signed in)
                if (cloudAccountEnabled || isLoggedIn) {
                    item {
                        val extended = SrtTheme.colors
                        Surface(
                            modifier = Modifier
                                .fillMaxWidth()
                                .staggeredEntrance(2),
                            color = extended.paperSubtle,
                            shape = SrtShapes.Card,
                            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 16.dp, vertical = 14.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(12.dp),
                            ) {
                                Text(
                                    text = if (isLoggedIn) {
                                        stringResource(R.string.comm_card_cloud_footer_signed_in, userName)
                                    } else {
                                        stringResource(R.string.comm_card_cloud_footer_guest)
                                    },
                                    style = SrtTypography.BodySm,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    modifier = Modifier.weight(1f),
                                )
                                if (isLoggedIn) {
                                    TextButton(
                                        onClick = { showLogoutDialog = true },
                                        modifier = Modifier.heightIn(min = SrtDimens.MinTouchTarget),
                                    ) {
                                        Icon(
                                            imageVector = Icons.AutoMirrored.Filled.Logout,
                                            contentDescription = null,
                                            tint = MaterialTheme.colorScheme.error,
                                            modifier = Modifier.size(16.dp),
                                        )
                                        Spacer(Modifier.width(4.dp))
                                        Text(
                                            text = stringResource(R.string.logout),
                                            style = SrtTypography.LabelSm,
                                            color = MaterialTheme.colorScheme.error,
                                        )
                                    }
                                } else {
                                    OutlinedButton(
                                        onClick = onNavigateToLogin,
                                        shape = SrtShapes.TonalButton,
                                        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                                        modifier = Modifier.heightIn(min = SrtDimens.MinTouchTarget),
                                    ) {
                                        Icon(
                                            imageVector = Icons.AutoMirrored.Filled.Login,
                                            contentDescription = null,
                                            modifier = Modifier.size(16.dp),
                                        )
                                        Spacer(Modifier.width(5.dp))
                                        Text(
                                            text = stringResource(R.string.sign_in),
                                            style = SrtTypography.LabelSm,
                                        )
                                    }
                                }
                            }
                        }
                    }
                }

                item { Spacer(modifier = Modifier.height(16.dp)) }
            }
        }

        // Pure Communication Card showcase from Profile (no reply/chat controls)
        val reducedMotion = rememberReducedMotion()
        AnimatedVisibility(
            visible = showCardFaceToFace,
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
                communicationCard = effectiveCard,
                initialTab = FaceToFaceTab.Card,
                onDismiss = { showCardFaceToFace = false },
                onSpeak = onSpeak,
            )
        }
    }

    if (showLogoutDialog) {
        AlertDialog(
            onDismissRequest = { showLogoutDialog = false },
            title = { Text(stringResource(R.string.logout_confirm_title), style = SrtTypography.TitleMd) },
            text = { Text(stringResource(R.string.logout_confirm_desc), style = SrtTypography.BodyMd) },
            confirmButton = {
                TextButton(
                    onClick = {
                        showLogoutDialog = false
                        onLogout()
                    },
                ) {
                    Text(
                        text = stringResource(R.string.logout),
                        color = MaterialTheme.colorScheme.error,
                        fontWeight = FontWeight.SemiBold,
                    )
                }
            },
            dismissButton = {
                TextButton(onClick = { showLogoutDialog = false }) {
                    Text(stringResource(R.string.cancel))
                }
            },
        )
    }
}

@Composable
private fun CommunicationCardHero(
    card: CommunicationCardData,
    onShowNow: () -> Unit,
    onEdit: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val showInteraction = remember { MutableInteractionSource() }
    val editInteraction = remember { MutableInteractionSource() }

    SrtCard(modifier = modifier) {
        Column(
            modifier = Modifier.padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                SrtMonogramAvatar(
                    name = card.name,
                    avatarUrl = card.avatarUrl,
                    size = 52.dp,
                )
                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Text(
                        text = card.name,
                        style = SrtTypography.TitleMd,
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Surface(
                        color = MaterialTheme.colorScheme.primaryContainer,
                        shape = SrtShapes.Pill,
                    ) {
                        Text(
                            text = card.habit,
                            style = SrtTypography.LabelSm,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 3.dp),
                        )
                    }
                }
            }

            Text(
                text = card.bio,
                style = SrtTypography.BodyMd,
                color = MaterialTheme.colorScheme.onSurface,
            )

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Button(
                    onClick = onShowNow,
                    interactionSource = showInteraction,
                    shape = SrtShapes.Button,
                    elevation = ButtonDefaults.buttonElevation(0.dp, 0.dp),
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = SrtDimens.MinTouchTarget)
                        .pressBounce(showInteraction),
                ) {
                    Icon(Icons.Default.OpenInFull, contentDescription = null, modifier = Modifier.size(17.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = stringResource(R.string.comm_card_show_now),
                        style = SrtTypography.LabelMd,
                    )
                }

                OutlinedButton(
                    onClick = onEdit,
                    interactionSource = editInteraction,
                    shape = SrtShapes.TonalButton,
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                    modifier = Modifier
                        .heightIn(min = SrtDimens.MinTouchTarget)
                        .pressBounce(editInteraction),
                ) {
                    Icon(Icons.Default.Edit, contentDescription = null, modifier = Modifier.size(17.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = stringResource(R.string.comm_card_edit),
                        style = SrtTypography.LabelMd,
                    )
                }
            }
        }
    }
}

@Composable
fun AccountItem(
    icon: ImageVector,
    label: String,
    subtitle: String? = null,
    onClick: () -> Unit = {},
) {
    val extended = SrtTheme.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = SrtDimens.MinTouchTarget)
            .clickable(role = Role.Button, onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Surface(
            color = extended.paperSubtle,
            shape = SrtShapes.Md,
            modifier = Modifier.size(38.dp),
        ) {
            Box(contentAlignment = Alignment.Center) {
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(20.dp),
                )
            }
        }
        Column(
            modifier = Modifier
                .weight(1f)
                .padding(horizontal = 14.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            Text(
                text = label,
                style = SrtTypography.BodyMd,
                fontWeight = FontWeight.Medium,
            )
            if (subtitle != null) {
                Text(
                    text = subtitle,
                    style = SrtTypography.BodySm,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
        Icon(
            imageVector = Icons.Default.ChevronRight,
            contentDescription = null,
            tint = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}
