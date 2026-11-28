package com.example.srt_app.ui

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Lock
import androidx.compose.material.icons.filled.Person
import androidx.compose.material.icons.filled.Translate
import androidx.compose.material.icons.filled.Visibility
import androidx.compose.material.icons.filled.VisibilityOff
import androidx.compose.material.icons.filled.VpnKey
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarDefaults
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.unit.dp
import com.example.srt_app.R
import com.example.srt_app.ui.theme.SrtShapes

@Composable
fun SenseBottomNavBar(
    modifier: Modifier = Modifier,
    selectedTab: Int = 1, // 0: Profile, 1: Translator
    onNavigateToProfile: () -> Unit,
    onNavigateToTranslator: () -> Unit,
    showTopDivider: Boolean = true,
    containerColor: Color = MaterialTheme.colorScheme.surfaceContainerLow,
) {
    Column(modifier = modifier.fillMaxWidth()) {
        if (showTopDivider) {
            HorizontalDivider(
                thickness = 1.dp,
                color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f),
            )
        }
        NavigationBar(
            modifier = Modifier.fillMaxWidth(),
            containerColor = containerColor,
            tonalElevation = 0.dp,
            windowInsets = NavigationBarDefaults.windowInsets,
        ) {
            NavItem(
                modifier = Modifier.weight(1f),
                icon = Icons.Default.Translate,
                label = stringResource(R.string.translator),
                isActive = selectedTab == 1,
                onClick = onNavigateToTranslator,
            )
            NavItem(
                modifier = Modifier.weight(1f),
                icon = Icons.Default.Person,
                label = stringResource(R.string.profile),
                isActive = selectedTab == 0,
                onClick = onNavigateToProfile,
            )
        }
    }
}

@Composable
fun RowScope.NavItem(
    modifier: Modifier = Modifier,
    icon: ImageVector,
    label: String,
    isActive: Boolean,
    onClick: () -> Unit,
) {
    val iconScale by animateFloatAsState(
        targetValue = if (isActive) 1.08f else 1f,
        animationSpec = spring(dampingRatio = 0.78f),
        label = "navigation-selection",
    )
    NavigationBarItem(
        selected = isActive,
        onClick = onClick,
        icon = {
            Icon(
                imageVector = icon,
                contentDescription = null,
                modifier = Modifier.graphicsLayer {
                    scaleX = iconScale
                    scaleY = iconScale
                },
            )
        },
        label = {
            Text(
                text = label,
                fontWeight = if (isActive) FontWeight.SemiBold else FontWeight.Medium,
            )
        },
        modifier = modifier,
        colors = NavigationBarItemDefaults.colors(
            selectedIconColor = MaterialTheme.colorScheme.onPrimaryContainer,
            selectedTextColor = MaterialTheme.colorScheme.onSurface,
            indicatorColor = MaterialTheme.colorScheme.primaryContainer,
            unselectedIconColor = MaterialTheme.colorScheme.onSurfaceVariant,
            unselectedTextColor = MaterialTheme.colorScheme.onSurfaceVariant,
        ),
    )
}

@Composable
fun SenseInputField(
    value: String,
    onValueChange: (String) -> Unit,
    label: String,
    icon: ImageVector,
    modifier: Modifier = Modifier,
    visualTransformation: VisualTransformation = VisualTransformation.None,
    placeholder: String = "",
    errorText: String? = null,
    keyboardOptions: KeyboardOptions = KeyboardOptions.Default,
) {
    var isFocused by remember { mutableStateOf(false) }
    val colorScheme = MaterialTheme.colorScheme
    val borderColor by animateColorAsState(
        targetValue = when {
            errorText != null -> colorScheme.error
            isFocused -> colorScheme.primary
            else -> colorScheme.outlineVariant
        },
        animationSpec = tween(160),
        label = "input-border",
    )
    val iconTint by animateColorAsState(
        targetValue = when {
            errorText != null -> colorScheme.error
            isFocused -> colorScheme.primary
            else -> colorScheme.onSurfaceVariant
        },
        animationSpec = tween(160),
        label = "input-icon",
    )
    val borderWidth = if (isFocused || errorText != null) 1.5.dp else 1.dp

    Column(modifier = modifier, verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelMedium.copy(
                fontWeight = FontWeight.SemiBold,
                color = if (errorText != null) colorScheme.error else colorScheme.onSurfaceVariant,
            ),
            modifier = Modifier.padding(start = 4.dp),
        )
        Surface(
            color = colorScheme.surfaceContainerLowest,
            shape = SrtShapes.Input,
            border = BorderStroke(borderWidth, borderColor),
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = 54.dp)
                    .padding(horizontal = 14.dp, vertical = 2.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    tint = iconTint,
                    modifier = Modifier.size(20.dp),
                )
                TextField(
                    value = value,
                    onValueChange = onValueChange,
                    modifier = Modifier
                        .weight(1f)
                        .onFocusChanged { isFocused = it.isFocused },
                    visualTransformation = visualTransformation,
                    keyboardOptions = keyboardOptions,
                    placeholder = {
                        if (placeholder.isNotEmpty()) {
                            Text(
                                text = placeholder,
                                color = colorScheme.onSurfaceVariant.copy(alpha = 0.62f),
                            )
                        }
                    },
                    singleLine = true,
                    colors = senseTextFieldColors(),
                )
            }
        }
        if (errorText != null) {
            Text(
                text = errorText,
                color = colorScheme.error,
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.padding(start = 4.dp, top = 2.dp),
            )
        }
    }
}

@Composable
fun SensePasswordField(
    value: String,
    onValueChange: (String) -> Unit,
    label: String,
    modifier: Modifier = Modifier,
    placeholder: String = "",
    errorText: String? = null,
    keyboardOptions: KeyboardOptions = KeyboardOptions.Default,
) {
    var isPasswordVisible by remember { mutableStateOf(false) }
    var isFocused by remember { mutableStateOf(false) }
    val colorScheme = MaterialTheme.colorScheme
    val borderColor by animateColorAsState(
        targetValue = when {
            errorText != null -> colorScheme.error
            isFocused -> colorScheme.primary
            else -> colorScheme.outlineVariant
        },
        animationSpec = tween(160),
        label = "password-border",
    )
    val iconTint by animateColorAsState(
        targetValue = when {
            errorText != null -> colorScheme.error
            isFocused -> colorScheme.primary
            else -> colorScheme.onSurfaceVariant
        },
        animationSpec = tween(160),
        label = "password-icon",
    )
    val borderWidth = if (isFocused || errorText != null) 1.5.dp else 1.dp

    Column(modifier = modifier, verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelMedium.copy(
                fontWeight = FontWeight.SemiBold,
                color = if (errorText != null) colorScheme.error else colorScheme.onSurfaceVariant,
            ),
            modifier = Modifier.padding(start = 4.dp),
        )
        Surface(
            color = colorScheme.surfaceContainerLowest,
            shape = SrtShapes.Input,
            border = BorderStroke(borderWidth, borderColor),
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = 54.dp)
                    .padding(horizontal = 14.dp, vertical = 2.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Icon(
                    imageVector = Icons.Default.Lock,
                    contentDescription = null,
                    tint = iconTint,
                    modifier = Modifier.size(20.dp),
                )
                TextField(
                    value = value,
                    onValueChange = onValueChange,
                    modifier = Modifier
                        .weight(1f)
                        .onFocusChanged { isFocused = it.isFocused },
                    visualTransformation = if (isPasswordVisible) VisualTransformation.None else PasswordVisualTransformation(),
                    keyboardOptions = keyboardOptions,
                    placeholder = {
                        if (placeholder.isNotEmpty()) {
                            Text(
                                text = placeholder,
                                color = colorScheme.onSurfaceVariant.copy(alpha = 0.62f),
                            )
                        }
                    },
                    singleLine = true,
                    colors = senseTextFieldColors(),
                )
                IconButton(onClick = { isPasswordVisible = !isPasswordVisible }) {
                    Icon(
                        imageVector = if (isPasswordVisible) Icons.Default.VisibilityOff else Icons.Default.Visibility,
                        contentDescription = stringResource(
                            if (isPasswordVisible) R.string.hide_password else R.string.show_password,
                        ),
                        tint = colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
        if (errorText != null) {
            Text(
                text = errorText,
                color = colorScheme.error,
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.padding(start = 4.dp, top = 2.dp),
            )
        }
    }
}

@Composable
fun SenseVerificationCodeField(
    value: String,
    onValueChange: (String) -> Unit,
    label: String,
    onGetCodeClick: () -> Unit,
    isGetCodeEnabled: Boolean,
    modifier: Modifier = Modifier,
    placeholder: String = "",
    errorText: String? = null,
    countdownSeconds: Int = 0,
    keyboardOptions: KeyboardOptions = KeyboardOptions.Default,
) {
    var isFocused by remember { mutableStateOf(false) }
    val colorScheme = MaterialTheme.colorScheme
    val buttonEnabled = isGetCodeEnabled && countdownSeconds <= 0
    val borderColor by animateColorAsState(
        targetValue = when {
            errorText != null -> colorScheme.error
            isFocused -> colorScheme.primary
            else -> colorScheme.outlineVariant
        },
        animationSpec = tween(160),
        label = "code-border",
    )
    val iconTint by animateColorAsState(
        targetValue = when {
            errorText != null -> colorScheme.error
            isFocused -> colorScheme.primary
            else -> colorScheme.onSurfaceVariant
        },
        animationSpec = tween(160),
        label = "code-icon",
    )
    val borderWidth = if (isFocused || errorText != null) 1.5.dp else 1.dp

    Column(modifier = modifier, verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelMedium.copy(
                fontWeight = FontWeight.SemiBold,
                color = if (errorText != null) colorScheme.error else colorScheme.onSurfaceVariant,
            ),
            modifier = Modifier.padding(start = 4.dp),
        )
        Surface(
            color = colorScheme.surfaceContainerLowest,
            shape = SrtShapes.Input,
            border = BorderStroke(borderWidth, borderColor),
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = 54.dp)
                    .padding(horizontal = 14.dp, vertical = 2.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Icon(
                    imageVector = Icons.Default.VpnKey,
                    contentDescription = null,
                    tint = iconTint,
                    modifier = Modifier.size(20.dp),
                )
                TextField(
                    value = value,
                    onValueChange = onValueChange,
                    modifier = Modifier
                        .weight(1f)
                        .onFocusChanged { isFocused = it.isFocused },
                    keyboardOptions = keyboardOptions,
                    placeholder = {
                        if (placeholder.isNotEmpty()) {
                            Text(
                                text = placeholder,
                                color = colorScheme.onSurfaceVariant.copy(alpha = 0.62f),
                            )
                        }
                    },
                    singleLine = true,
                    colors = senseTextFieldColors(),
                )
                TextButton(
                    onClick = onGetCodeClick,
                    enabled = buttonEnabled,
                ) {
                    Text(
                        text = if (countdownSeconds > 0) {
                            stringResource(R.string.resend_in_seconds, countdownSeconds)
                        } else {
                            stringResource(R.string.get_code)
                        },
                        color = if (buttonEnabled) colorScheme.primary else colorScheme.onSurfaceVariant.copy(alpha = 0.55f),
                        fontWeight = FontWeight.SemiBold,
                    )
                }
            }
        }
        if (errorText != null) {
            Text(
                text = errorText,
                color = colorScheme.error,
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.padding(start = 4.dp, top = 2.dp),
            )
        }
    }
}

@Composable
private fun senseTextFieldColors() = TextFieldDefaults.colors(
    focusedContainerColor = Color.Transparent,
    unfocusedContainerColor = Color.Transparent,
    disabledContainerColor = Color.Transparent,
    focusedIndicatorColor = Color.Transparent,
    unfocusedIndicatorColor = Color.Transparent,
    disabledIndicatorColor = Color.Transparent,
    cursorColor = MaterialTheme.colorScheme.primary,
    focusedTextColor = MaterialTheme.colorScheme.onSurface,
    unfocusedTextColor = MaterialTheme.colorScheme.onSurface,
)
