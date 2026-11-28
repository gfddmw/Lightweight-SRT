package com.example.srt_app.ui

import android.widget.Toast
import androidx.compose.animation.animateColorAsState
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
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
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Email
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.srt_app.R
import com.example.srt_app.data.UserRepository
import com.example.srt_app.ui.theme.SrtDimens
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.ui.viewmodel.AuthState
import com.example.srt_app.ui.viewmodel.AuthViewModel
import com.example.srt_app.ui.viewmodel.AuthViewModelFactory
import kotlinx.coroutines.delay

enum class LoginMode {
    Password, VerificationCode
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LoginScreen(
    repository: UserRepository,
    onLoginSuccess: (String, String, String, String, String) -> Unit,
    onNavigateToRegister: () -> Unit,
    onNavigateBack: () -> Unit,
) {
    val context = LocalContext.current
    val factory = remember { AuthViewModelFactory(repository) }
    val viewModel: AuthViewModel = viewModel(factory = factory)
    val authState by viewModel.authState.collectAsState()

    var loginMode by remember { mutableStateOf(LoginMode.Password) }
    var email by remember { mutableStateOf("") }
    var password by remember { mutableStateOf("") }
    var verificationCode by remember { mutableStateOf("") }
    var verificationToken by remember { mutableStateOf("") }
    var emailError by remember { mutableStateOf<String?>(null) }
    var passwordError by remember { mutableStateOf<String?>(null) }
    var codeError by remember { mutableStateOf<String?>(null) }
    var countdownSeconds by remember { mutableIntStateOf(0) }

    LaunchedEffect(countdownSeconds) {
        if (countdownSeconds > 0) {
            delay(1000)
            countdownSeconds -= 1
        }
    }

    LaunchedEffect(loginMode) {
        emailError = null
        passwordError = null
        codeError = null
    }

    LaunchedEffect(authState) {
        when (val state = authState) {
            is AuthState.Success -> {
                onLoginSuccess(
                    state.accessToken,
                    state.user.username,
                    "User",
                    state.accessToken,
                    state.refreshToken,
                )
                viewModel.resetState()
            }
            is AuthState.Error -> {
                Toast.makeText(context, state.message, Toast.LENGTH_SHORT).show()
                viewModel.resetState()
            }
            is AuthState.CodeSent -> {
                verificationToken = state.token
                countdownSeconds = 60
                Toast.makeText(context, context.getString(R.string.verification_sent), Toast.LENGTH_SHORT).show()
            }
            else -> Unit
        }
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            TopAppBar(
                title = {},
                navigationIcon = {
                    IconButton(onClick = onNavigateBack) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Filled.ArrowBack,
                            contentDescription = stringResource(R.string.back),
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background,
                    navigationIconContentColor = MaterialTheme.colorScheme.onBackground,
                ),
            )
        },
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .imePadding()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = SrtDimens.ScreenHorizontal, vertical = 16.dp),
            horizontalAlignment = Alignment.Start,
        ) {
            AuthScreenHeader(
                title = stringResource(R.string.sign_in),
                description = stringResource(R.string.auth_system),
            )

            Spacer(modifier = Modifier.height(24.dp))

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
                    AuthModeToggle(
                        loginMode = loginMode,
                        onModeChange = { loginMode = it },
                    )

                    SenseInputField(
                        value = email,
                        onValueChange = {
                            email = it
                            emailError = null
                        },
                        label = stringResource(R.string.email_address),
                        icon = Icons.Default.Email,
                        errorText = emailError,
                        keyboardOptions = KeyboardOptions(
                            keyboardType = KeyboardType.Email,
                            imeAction = ImeAction.Next,
                        ),
                    )

                    if (loginMode == LoginMode.Password) {
                        Column {
                            SensePasswordField(
                                value = password,
                                onValueChange = {
                                    password = it
                                    passwordError = null
                                },
                                label = stringResource(R.string.password),
                                errorText = passwordError,
                                keyboardOptions = KeyboardOptions(
                                    keyboardType = KeyboardType.Password,
                                    imeAction = ImeAction.Done,
                                ),
                            )
                            Box(modifier = Modifier.fillMaxWidth(), contentAlignment = Alignment.CenterEnd) {
                                TextButton(
                                    onClick = {
                                        if (email.isBlank()) {
                                            emailError = context.getString(R.string.enter_email_first)
                                        } else {
                                            Toast.makeText(
                                                context,
                                                context.getString(R.string.forgot_password_hint),
                                                Toast.LENGTH_LONG,
                                            ).show()
                                        }
                                    },
                                ) {
                                    Text(stringResource(R.string.forgot_password))
                                }
                            }
                        }
                    } else {
                        SenseVerificationCodeField(
                            value = verificationCode,
                            onValueChange = {
                                verificationCode = it
                                codeError = null
                            },
                            label = stringResource(R.string.verification_code),
                            onGetCodeClick = {
                                if (email.isNotBlank()) {
                                    viewModel.sendVerificationCode(email.trim())
                                } else {
                                    emailError = context.getString(R.string.enter_email_first)
                                }
                            },
                            isGetCodeEnabled = authState !is AuthState.Loading,
                            countdownSeconds = countdownSeconds,
                            errorText = codeError,
                            keyboardOptions = KeyboardOptions(
                                keyboardType = KeyboardType.Number,
                                imeAction = ImeAction.Done,
                            ),
                        )
                    }

                    val submitInteraction = remember { MutableInteractionSource() }
                    Button(
                        onClick = {
                            emailError = null
                            passwordError = null
                            codeError = null

                            if (email.isBlank()) {
                                emailError = context.getString(R.string.enter_email_first)
                                return@Button
                            }

                            if (loginMode == LoginMode.Password) {
                                if (password.isBlank()) {
                                    passwordError = context.getString(R.string.enter_password)
                                } else {
                                    viewModel.login(email.trim(), password)
                                }
                            } else {
                                if (verificationToken.isBlank()) {
                                    emailError = context.getString(R.string.send_code_first)
                                }
                                if (verificationCode.isBlank()) {
                                    codeError = context.getString(R.string.enter_code)
                                }
                                if (verificationToken.isNotBlank() && verificationCode.isNotBlank()) {
                                    viewModel.loginWithCode(email.trim(), verificationCode.trim(), verificationToken)
                                }
                            }
                        },
                        interactionSource = submitInteraction,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(SrtDimens.ButtonHeight)
                            .pressBounce(submitInteraction),
                        shape = SrtShapes.Button,
                        enabled = authState !is AuthState.Loading,
                    ) {
                        if (authState is AuthState.Loading) {
                            CircularProgressIndicator(
                                modifier = Modifier.size(22.dp),
                                color = MaterialTheme.colorScheme.onPrimary,
                                strokeWidth = 2.dp,
                            )
                        } else {
                            Text(
                                text = stringResource(R.string.sign_in),
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.SemiBold,
                            )
                        }
                    }
                }
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 18.dp),
                horizontalArrangement = Arrangement.Center,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = stringResource(R.string.new_to_luminary),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    style = MaterialTheme.typography.bodyMedium,
                )
                TextButton(onClick = onNavigateToRegister) {
                    Text(stringResource(R.string.create_account), fontWeight = FontWeight.SemiBold)
                }
            }
        }
    }
}

@Composable
internal fun AuthScreenHeader(
    title: String,
    description: String,
) {
    Surface(
        color = MaterialTheme.colorScheme.primaryContainer,
        shape = SrtShapes.Pill,
    ) {
        Text(
            text = stringResource(R.string.app_name),
            color = MaterialTheme.colorScheme.onPrimaryContainer,
            style = MaterialTheme.typography.labelMedium,
            fontWeight = FontWeight.SemiBold,
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp),
        )
    }
    Spacer(modifier = Modifier.height(12.dp))
    Text(
        text = title,
        color = MaterialTheme.colorScheme.onBackground,
        style = MaterialTheme.typography.headlineLarge,
        fontWeight = FontWeight.Bold,
    )
    Text(
        text = description,
        modifier = Modifier.padding(top = 6.dp),
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        style = MaterialTheme.typography.bodyMedium,
    )
}

@Composable
fun AuthModeToggle(loginMode: LoginMode, onModeChange: (LoginMode) -> Unit) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .background(MaterialTheme.colorScheme.surfaceContainerHigh, RoundedCornerShape(12.dp))
            .padding(4.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        AuthModeButton(
            label = stringResource(R.string.password),
            active = loginMode == LoginMode.Password,
            modifier = Modifier.weight(1f),
            onClick = { onModeChange(LoginMode.Password) },
        )
        AuthModeButton(
            label = stringResource(R.string.verification_code),
            active = loginMode == LoginMode.VerificationCode,
            modifier = Modifier.weight(1f),
            onClick = { onModeChange(LoginMode.VerificationCode) },
        )
    }
}

@Composable
fun AuthModeButton(
    label: String,
    active: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    val containerColor by animateColorAsState(
        targetValue = if (active) MaterialTheme.colorScheme.surface else Color.Transparent,
        label = "auth-mode-bg",
    )
    Surface(
        modifier = modifier
            .height(40.dp)
            .clip(RoundedCornerShape(9.dp))
            .clickable(onClick = onClick),
        color = containerColor,
        shape = RoundedCornerShape(9.dp),
        tonalElevation = if (active) 2.dp else 0.dp,
    ) {
        Box(contentAlignment = Alignment.Center) {
            Text(
                text = label,
                color = if (active) {
                    MaterialTheme.colorScheme.onSurface
                } else {
                    MaterialTheme.colorScheme.onSurfaceVariant
                },
                fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                style = MaterialTheme.typography.labelLarge,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}
