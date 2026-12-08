package com.example.srt_app.ui

import android.net.Uri
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Badge
import androidx.compose.material.icons.filled.Description
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.Person
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import coil.compose.AsyncImage
import com.example.srt_app.R
import com.example.srt_app.data.UserRepository
import com.example.srt_app.ui.components.SrtCard
import com.example.srt_app.ui.components.SrtMonogramAvatar
import com.example.srt_app.ui.components.SrtTopBar
import com.example.srt_app.ui.theme.SrtDimens
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.ui.theme.SrtTheme
import com.example.srt_app.ui.theme.SrtTypography
import com.example.srt_app.utils.CommunicationCardData
import com.example.srt_app.utils.OSSManager
import kotlinx.coroutines.launch

@Composable
fun EditProfileScreen(
    repository: UserRepository,
    onBack: () -> Unit,
    initialCard: CommunicationCardData? = null,
    isLoggedIn: Boolean = false,
    onSaveLocalCard: (name: String, habit: String, bio: String) -> Unit = { _, _, _ -> },
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val ossManager = remember(repository) { OSSManager(context, repository::fetchSTSToken) }
    val userProfile by repository.userProfile.collectAsState()

    val defaultName = stringResource(R.string.comm_card_default_name)
    val defaultHabit = stringResource(R.string.comm_card_default_habit)
    val defaultBio = stringResource(R.string.comm_card_default_bio)

    var name by rememberSaveable {
        mutableStateOf(
            initialCard?.name?.takeIf { it.isNotBlank() }
                ?: userProfile.nickname.takeIf {
                    it.isNotBlank() && it != "Guest" && it != "访客" && !it.equals("Offline User", ignoreCase = true)
                }
                ?: defaultName,
        )
    }
    var habit by rememberSaveable {
        mutableStateOf(initialCard?.habit?.takeIf { it.isNotBlank() } ?: defaultHabit)
    }
    var bio by rememberSaveable {
        mutableStateOf(
            initialCard?.bio?.takeIf { it.isNotBlank() }
                ?: userProfile.description.takeIf {
                    it.isNotBlank() && !it.equals("Offline User", ignoreCase = true) && !it.equals("Guest", ignoreCase = true)
                }
                ?: defaultBio,
        )
    }
    var selectedImageUri by remember { mutableStateOf<Uri?>(null) }
    var isSaving by remember { mutableStateOf(false) }

    val imagePickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent(),
    ) { uri: Uri? ->
        selectedImageUri = uri
    }

    val extended = SrtTheme.colors

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            SrtTopBar(
                title = stringResource(R.string.comm_card_edit),
                subtitle = stringResource(R.string.comm_card_subtitle),
                onBack = onBack,
            )
        },
        bottomBar = {
            Surface(color = extended.paperStage) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .navigationBarsPadding()
                        .imePadding(),
                ) {
                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = SrtDimens.ScreenHorizontal, vertical = 14.dp),
                    ) {
                        val saveInteraction = remember { MutableInteractionSource() }
                        Button(
                            onClick = {
                                scope.launch {
                                    isSaving = true
                                    try {
                                        // Always persist offline Communication Card locally first (works for guests)
                                        onSaveLocalCard(name, habit, bio)

                                        if (!isLoggedIn) {
                                            Toast.makeText(
                                                context,
                                                context.getString(R.string.comm_card_saved_local),
                                                Toast.LENGTH_SHORT,
                                            ).show()
                                            onBack()
                                            return@launch
                                        }

                                        val selectedUri = selectedImageUri
                                        if (selectedUri != null) {
                                            val uploadResult = ossManager.uploadImage(selectedUri)
                                            val url = uploadResult.getOrElse { ex ->
                                                Toast.makeText(
                                                    context,
                                                    context.getString(R.string.upload_failed, ex.message ?: "unknown"),
                                                    Toast.LENGTH_SHORT,
                                                ).show()
                                                return@launch
                                            }
                                            val updateResult = repository.updateUserProfile(name, bio, url)
                                            if (updateResult.isSuccess) {
                                                Toast.makeText(
                                                    context,
                                                    context.getString(R.string.profile_updated_avatar),
                                                    Toast.LENGTH_SHORT,
                                                ).show()
                                                onBack()
                                            } else {
                                                Toast.makeText(
                                                    context,
                                                    context.getString(R.string.comm_card_saved_local),
                                                    Toast.LENGTH_SHORT,
                                                ).show()
                                                onBack()
                                            }
                                        } else {
                                            val updateResult = repository.updateUserProfile(name, bio)
                                            Toast.makeText(
                                                context,
                                                context.getString(
                                                    if (updateResult.isSuccess) R.string.profile_updated else R.string.comm_card_saved_local,
                                                ),
                                                Toast.LENGTH_SHORT,
                                            ).show()
                                            onBack()
                                        }
                                    } finally {
                                        isSaving = false
                                    }
                                }
                            },
                            interactionSource = saveInteraction,
                            elevation = ButtonDefaults.buttonElevation(0.dp, 0.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = SrtDimens.MinTouchTarget)
                                .pressBounce(saveInteraction),
                            shape = SrtShapes.Button,
                            enabled = !isSaving,
                        ) {
                            AnimatedContent(
                                targetState = isSaving,
                                transitionSpec = {
                                    (fadeIn(tween(140)) + scaleIn(initialScale = 0.85f, animationSpec = SrtMotion.SnappySpring)) togetherWith
                                        fadeOut(tween(100))
                                },
                                label = "profile-save-state",
                            ) { saving ->
                                if (saving) {
                                    CircularProgressIndicator(
                                        color = MaterialTheme.colorScheme.onPrimary,
                                        strokeWidth = 2.dp,
                                        modifier = Modifier.size(20.dp),
                                    )
                                } else {
                                    Text(
                                        text = stringResource(R.string.save_changes),
                                        style = SrtTypography.LabelMd,
                                        fontWeight = FontWeight.SemiBold,
                                    )
                                }
                            }
                        }
                    }
                }
            }
        },
    ) { paddingValues ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = SrtDimens.ScreenHorizontal, vertical = 20.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(20.dp),
        ) {
            // Live-synced monogram / avatar preview
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                Box(
                    contentAlignment = Alignment.BottomEnd,
                    modifier = if (isLoggedIn) {
                        Modifier
                            .clip(SrtShapes.Md)
                            .clickable { imagePickerLauncher.launch("image/*") }
                    } else {
                        Modifier
                    },
                ) {
                    if (selectedImageUri != null) {
                        Surface(
                            modifier = Modifier.size(64.dp),
                            shape = SrtShapes.Md,
                            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                        ) {
                            AsyncImage(
                                model = selectedImageUri,
                                contentDescription = name,
                                contentScale = ContentScale.Crop,
                            )
                        }
                    } else {
                        SrtMonogramAvatar(
                            name = name,
                            avatarUrl = if (isLoggedIn) userProfile.avatarUrl else "",
                            size = 64.dp,
                        )
                    }

                    if (isLoggedIn) {
                        Surface(
                            color = MaterialTheme.colorScheme.primary,
                            shape = CircleShape,
                            border = BorderStroke(2.dp, MaterialTheme.colorScheme.background),
                            modifier = Modifier
                                .size(26.dp)
                                .offset(x = 4.dp, y = 4.dp),
                        ) {
                            Box(contentAlignment = Alignment.Center) {
                                Icon(
                                    imageVector = Icons.Default.Edit,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.onPrimary,
                                    modifier = Modifier.size(13.dp),
                                )
                            }
                        }
                    }
                }

                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(
                        text = name.ifBlank { defaultName },
                        style = SrtTypography.TitleMd,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    Surface(
                        color = MaterialTheme.colorScheme.primaryContainer,
                        shape = SrtShapes.Pill,
                    ) {
                        Text(
                            text = habit.ifBlank { defaultHabit },
                            style = SrtTypography.LabelSm,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 3.dp),
                        )
                    }
                }
            }

            // Form card
            SrtCard {
                Column(
                    modifier = Modifier.padding(18.dp),
                    verticalArrangement = Arrangement.spacedBy(16.dp),
                ) {
                    SenseInputField(
                        value = name,
                        onValueChange = { name = it },
                        label = stringResource(R.string.comm_card_name_label),
                        icon = Icons.Default.Person,
                    )
                    SenseInputField(
                        value = habit,
                        onValueChange = { habit = it },
                        label = stringResource(R.string.comm_card_habit_label),
                        icon = Icons.Default.Badge,
                    )
                    SenseInputField(
                        value = bio,
                        onValueChange = { bio = it },
                        label = stringResource(R.string.comm_card_bio_label),
                        icon = Icons.Default.Description,
                        singleLine = false,
                        maxLines = 4,
                    )
                }
            }
        }
    }
}
