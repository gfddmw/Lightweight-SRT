package com.example.srt_app.ui.theme

import android.os.Build
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext

private val DarkColorScheme = darkColorScheme(
    primary = BrandBlueLight,
    onPrimary = OnPrimaryFixed,
    primaryContainer = Color(0xFF29475D),
    onPrimaryContainer = DarkText,
    secondary = SecondaryColor,
    background = DarkBackground,
    surface = DarkSurface,
    surfaceVariant = DarkSurfaceRaised,
    onBackground = DarkText,
    onSurface = DarkText,
    onSurfaceVariant = DarkMuted,
    outline = DarkOutline,
    outlineVariant = DarkOutline,
    error = Color(0xFFFFB4AB),
)

private val LightColorScheme = lightColorScheme(
    primary = BrandBlue,
    onPrimary = Color.White,
    primaryContainer = Color(0xFFD7E8F5),
    onPrimaryContainer = Color(0xFF173247),
    secondary = Color(0xFF596873),
    background = Paper,
    surface = PaperRaised,
    surfaceVariant = Color(0xFFEEF1F4),
    onBackground = Ink,
    onSurface = Ink,
    onSurfaceVariant = Slate,
    outline = Color(0xFF737D88),
    outlineVariant = Hairline,
    error = DangerColor,
)

@Composable
fun SRTAppTheme(
    darkTheme: Boolean = false,
    dynamicColor: Boolean = false,
    content: @Composable () -> Unit,
) {
    val context = LocalContext.current
    val colorScheme = when {
        dynamicColor && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && darkTheme -> dynamicDarkColorScheme(context)
        dynamicColor && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> dynamicLightColorScheme(context)
        darkTheme -> DarkColorScheme
        else -> LightColorScheme
    }

    MaterialTheme(
        colorScheme = colorScheme,
        typography = Typography,
        content = content,
    )
}
