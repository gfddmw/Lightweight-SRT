package com.example.srt_app.ui

import android.widget.Toast
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Email
import androidx.compose.material.icons.filled.Person
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.srt_app.R
import com.example.srt_app.data.UserRepository
import com.example.srt_app.ui.components.SrtCard
import com.example.srt_app.ui.components.SrtTopBar
import com.example.srt_app.ui.theme.SrtDimens
import com.example.srt_app.ui.theme.SrtShapes
import com.example.srt_app.ui.theme.SrtTypography
import com.example.srt_app.ui.viewmodel.AuthState
import com.example.srt_app.ui.viewmodel.AuthViewModel
import com.example.srt_app.ui.viewmodel.AuthViewModelFactory
import kotlinx.coroutines.delay

@Composable
fun RegisterScreen(
    repository: UserRepository,
    onRegisterSuccess: () -> Unit,
    onNavigateToBack: () -> Unit,
) {
    val context = LocalContext.current
    val factory = remember { AuthViewModelFactory(repository) }
    val viewModel: AuthViewModel = viewModel(factory = factory)
    val authState by viewModel.authState.collectAsState()

    var email by rememberSaveable { mutableStateOf("") }
    // Keep password & verification credentials out of saved-instance state
    var password by remember { mutableStateOf("") }
    var username by rememberSaveable { mutableStateOf("") }
    var verificationCode by remember { mutableStateOf("") }
    var verificationId by remember { mutableStateOf("") }
    var usernameError by remember { mutableStateOf<String?>(null) }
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

    LaunchedEffect(authState) {
        when (val state = authState) {
            is AuthState.Success -> {
                Toast.makeText(context, context.getString(R.string.register_success), Toast.LENGTH_SHORT).show()
                onRegisterSuccess()
                viewModel.resetState()
            }
            is AuthState.Error -> {
                Toast.makeText(context, state.message, Toast.LENGTH_LONG).show()
                viewModel.resetState()
            }
            is AuthState.CodeSent -> {
                verificationId = state.token
                countdownSeconds = 60
                Toast.makeText(context, context.getString(R.string.verification_sent), Toast.LENGTH_SHORT).show()
            }
            else -> Unit
        }
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            SrtTopBar(
                title = "",
                onBack = onNavigateToBack,
            )
        },
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .imePadding()
                .navigationBarsPadding()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = SrtDimens.ScreenHorizontal, vertical = 12.dp),
            horizontalAlignment = Alignment.Start,
        ) {
            AuthScreenHeader(
                title = stringResource(R.string.join_luminary),
                description = stringResource(R.string.create_secure_account),
            )

            Spacer(modifier = Modifier.height(20.dp))

            SrtCard {
                Column(
                    modifier = Modifier.padding(18.dp),
                    verticalArrangement = Arrangement.spacedBy(16.dp),
                ) {
                    SenseInputField(
                        value = username,
                        onValueChange = {
                            username = it
                            usernameError = null
                        },
                        label = stringResource(R.string.username),
                        icon = Icons.Default.Person,
                        errorText = usernameError,
                        keyboardOptions = KeyboardOptions(imeAction = ImeAction.Next),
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
                            imeAction = ImeAction.Next,
                        ),
                    )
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

                    val registerInteraction = remember { MutableInteractionSource() }
                    Button(
                        onClick = {
                            usernameError = null
                            emailError = null
                            passwordError = null
                            codeError = null

                            if (username.isBlank()) usernameError = context.getString(R.string.fill_required_fields)
                            if (email.isBlank()) emailError = context.getString(R.string.enter_email_first)
                            if (password.isBlank()) passwordError = context.getString(R.string.enter_password)
                            if (verificationCode.isBlank()) codeError = context.getString(R.string.enter_code)
                            if (verificationId.isBlank() && email.isNotBlank()) {
                                emailError = context.getString(R.string.send_code_first)
                            }

                            val isValid = usernameError == null && emailError == null &&
                                passwordError == null && codeError == null
                            if (isValid) {
                                viewModel.register(
                                    username = username.trim(),
                                    email = email.trim(),
                                    password = password,
                                    verificationCode = verificationCode.trim(),
                                    verificationToken = verificationId,
                                )
                            }
                        },
                        interactionSource = registerInteraction,
                        elevation = ButtonDefaults.buttonElevation(0.dp, 0.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = SrtDimens.MinTouchTarget)
                            .pressBounce(registerInteraction),
                        shape = SrtShapes.Button,
                        enabled = authState !is AuthState.Loading,
                    ) {
                        AnimatedContent(
                            targetState = authState is AuthState.Loading,
                            transitionSpec = {
                                (fadeIn(tween(140)) + scaleIn(initialScale = 0.85f, animationSpec = SrtMotion.SnappySpring)) togetherWith
                                    fadeOut(tween(100))
                            },
                            label = "register-submit-state",
                        ) { loading ->
                            if (loading) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(20.dp),
                                    color = MaterialTheme.colorScheme.onPrimary,
                                    strokeWidth = 2.dp,
                                )
                            } else {
                                Text(
                                    text = stringResource(R.string.create_account),
                                    style = SrtTypography.LabelMd,
                                    fontWeight = FontWeight.SemiBold,
                                )
                            }
                        }
                    }
                }
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 16.dp),
                horizontalArrangement = Arrangement.Center,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = stringResource(R.string.already_have_account),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    style = SrtTypography.BodySm,
                )
                TextButton(onClick = onNavigateToBack) {
                    Text(
                        text = stringResource(R.string.sign_in),
                        style = SrtTypography.LabelMd,
                        fontWeight = FontWeight.SemiBold,
                    )
                }
            }
        }
    }
}
