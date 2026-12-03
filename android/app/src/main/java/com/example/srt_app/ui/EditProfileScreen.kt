package com.example.srt_app.ui

import android.net.Uri
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.AddAPhoto
import androidx.compose.material.icons.filled.Description
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.Person
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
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
import com.example.srt_app.ui.theme.SrtDimens
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.utils.OSSManager
import kotlinx.coroutines.launch

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun EditProfileScreen(
    repository: UserRepository,
    onBack: () -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val ossManager = remember(repository) { OSSManager(context, repository::fetchSTSToken) }

    val userProfile by repository.userProfile.collectAsState()

    var nickname by remember { mutableStateOf(userProfile.nickname) }
    var description by remember { mutableStateOf(userProfile.description) }
    var selectedImageUri by remember { mutableStateOf<Uri?>(null) }
    var isUploading by remember { mutableStateOf(false) }

    val imagePickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent(),
    ) { uri: Uri? ->
        selectedImageUri = uri
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Text(
                        text = stringResource(R.string.edit_profile),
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
        bottomBar = {
            Surface(
                color = MaterialTheme.colorScheme.surfaceContainerLow,
                tonalElevation = 2.dp,
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .navigationBarsPadding()
                        .imePadding(),
                ) {
                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f))
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = SrtDimens.ScreenHorizontal, vertical = 14.dp),
                    ) {
                        Button(
                            onClick = {
                                scope.launch {
                                    isUploading = true
                                    try {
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
                                            val updateResult = repository.updateUserProfile(nickname, description, url)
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
                                                    context.getString(
                                                        R.string.upload_failed,
                                                        updateResult.exceptionOrNull()?.message ?: "update failed",
                                                    ),
                                                    Toast.LENGTH_SHORT,
                                                ).show()
                                            }
                                        } else {
                                            val updateResult = repository.updateUserProfile(nickname, description)
                                            if (updateResult.isSuccess) {
                                                Toast.makeText(
                                                    context,
                                                    context.getString(R.string.profile_updated),
                                                    Toast.LENGTH_SHORT,
                                                ).show()
                                                onBack()
                                            } else {
                                                Toast.makeText(
                                                    context,
                                                    context.getString(
                                                        R.string.upload_failed,
                                                        updateResult.exceptionOrNull()?.message ?: "update failed",
                                                    ),
                                                    Toast.LENGTH_SHORT,
                                                ).show()
                                            }
                                        }
                                    } finally {
                                        isUploading = false
                                    }
                                }
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(SrtDimens.ButtonHeight),
                            shape = SrtShapes.Button,
                            enabled = !isUploading,
                        ) {
                            if (isUploading) {
                                CircularProgressIndicator(
                                    color = MaterialTheme.colorScheme.onPrimary,
                                    strokeWidth = 2.dp,
                                    modifier = Modifier.size(22.dp),
                                )
                            } else {
                                Text(
                                    text = stringResource(R.string.save_changes),
                                    fontWeight = FontWeight.SemiBold,
                                )
                            }
                        }
                    }
                }
            }
        },
        containerColor = MaterialTheme.colorScheme.background,
    ) { paddingValues ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = SrtDimens.ScreenHorizontal, vertical = 24.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(28.dp),
        ) {
            // Avatar Selection
            Box(
                contentAlignment = Alignment.BottomEnd,
                modifier = Modifier
                    .clip(CircleShape)
                    .clickable { imagePickerLauncher.launch("image/*") },
            ) {
                Surface(
                    modifier = Modifier.size(116.dp),
                    shape = CircleShape,
                    color = MaterialTheme.colorScheme.surfaceContainerHigh,
                    border = BorderStroke(2.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.45f)),
                ) {
                    if (selectedImageUri != null) {
                        AsyncImage(
                            model = selectedImageUri,
                            contentDescription = null,
                            contentScale = ContentScale.Crop,
                            modifier = Modifier.clip(CircleShape),
                        )
                    } else if (userProfile.avatarUrl.isNotEmpty()) {
                        AsyncImage(
                            model = userProfile.avatarUrl,
                            contentDescription = null,
                            contentScale = ContentScale.Crop,
                            modifier = Modifier.clip(CircleShape),
                        )
                    } else {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = Icons.Default.AddAPhoto,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(36.dp),
                            )
                        }
                    }
                }

                Surface(
                    color = MaterialTheme.colorScheme.primary,
                    shape = CircleShape,
                    border = BorderStroke(2.dp, MaterialTheme.colorScheme.background),
                    modifier = Modifier
                        .size(34.dp)
                        .offset(x = (-2).dp, y = (-2).dp),
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(
                            imageVector = Icons.Default.Edit,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.onPrimary,
                            modifier = Modifier.size(16.dp),
                        )
                    }
                }
            }

            // Form card
            Surface(
                color = MaterialTheme.colorScheme.surface,
                shape = SrtShapes.Card,
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(
                    modifier = Modifier.padding(18.dp),
                    verticalArrangement = Arrangement.spacedBy(16.dp),
                ) {
                    SenseInputField(
                        value = nickname,
                        onValueChange = { nickname = it },
                        label = stringResource(R.string.username),
                        icon = Icons.Default.Person,
                    )
                    SenseInputField(
                        value = description,
                        onValueChange = { description = it },
                        label = stringResource(R.string.bio),
                        icon = Icons.Default.Description,
                    )
                }
            }
        }
    }
}
