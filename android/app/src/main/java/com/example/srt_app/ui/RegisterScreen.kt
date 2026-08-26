package com.example.srt_app.ui

import android.widget.Toast
import androidx.compose.foundation.layout.Arrangement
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
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Email
import androidx.compose.material.icons.filled.Person
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.srt_app.R
import com.example.srt_app.data.UserRepository
import com.example.srt_app.ui.viewmodel.AuthState
import com.example.srt_app.ui.viewmodel.AuthViewModel
import com.example.srt_app.ui.viewmodel.AuthViewModelFactory

@OptIn(ExperimentalMaterial3Api::class)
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

    var email by remember { mutableStateOf("") }
    var password by remember { mutableStateOf("") }
    var username by remember { mutableStateOf("") }
    var verificationCode by remember { mutableStateOf("") }
    var verificationId by remember { mutableStateOf("") }
    var usernameError by remember { mutableStateOf<String?>(null) }
    var emailError by remember { mutableStateOf<String?>(null) }
    var passwordError by remember { mutableStateOf<String?>(null) }
    var codeError by remember { mutableStateOf<String?>(null) }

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
                Toast.makeText(context, context.getString(R.string.verification_sent), Toast.LENGTH_SHORT).show()
            }
            else -> Unit
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {},
                navigationIcon = {
                    IconButton(onClick = onNavigateToBack) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Filled.ArrowBack,
                            contentDescription = stringResource(R.string.back),
                        )
                    }
                },
            )
        },
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .imePadding()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 24.dp, vertical = 20.dp),
            horizontalAlignment = Alignment.Start,
        ) {
            AuthScreenHeader(
                title = stringResource(R.string.join_luminary),
                description = stringResource(R.string.create_secure_account),
            )

            Spacer(modifier = Modifier.height(28.dp))
            SenseInputField(
                value = username,
                onValueChange = {
                    username = it
                    usernameError = null
                },
                label = stringResource(R.string.username),
                icon = Icons.Default.Person,
                errorText = usernameError,
            )
            Spacer(modifier = Modifier.height(18.dp))
            SenseInputField(
                value = email,
                onValueChange = {
                    email = it
                    emailError = null
                },
                label = stringResource(R.string.email_address),
                icon = Icons.Default.Email,
                errorText = emailError,
            )
            Spacer(modifier = Modifier.height(18.dp))
            SensePasswordField(
                value = password,
                onValueChange = {
                    password = it
                    passwordError = null
                },
                label = stringResource(R.string.password),
                errorText = passwordError,
            )
            Spacer(modifier = Modifier.height(18.dp))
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
                errorText = codeError,
            )

            Spacer(modifier = Modifier.height(28.dp))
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
                modifier = Modifier
                    .fillMaxWidth()
                    .height(52.dp),
                shape = RoundedCornerShape(12.dp),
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
                        text = stringResource(R.string.create_account),
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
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
                    text = stringResource(R.string.already_have_account),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    style = MaterialTheme.typography.bodyMedium,
                )
                TextButton(onClick = onNavigateToBack) {
                    Text(stringResource(R.string.sign_in))
                }
            }
        }
    }
}
