package com.example.srt_app.ui.theme

import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.example.srt_app.ui.LocalReducedMotion
import com.example.srt_app.ui.rememberSystemReducedMotion

object SrtDimens {
    val Xs = DesignTokens.Spacing.Xs
    val Sm = DesignTokens.Spacing.Sm
    val Md = DesignTokens.Spacing.Md
    val Lg = DesignTokens.Spacing.Lg
    val Xl = DesignTokens.Spacing.Xl
    val Xxl = DesignTokens.Spacing.Xxl
    val ScreenHorizontal = DesignTokens.Spacing.Xl
    val SectionSpacing = DesignTokens.Spacing.Xl
    val CardPadding = DesignTokens.Spacing.Lg
    val ButtonHeight = DesignTokens.Spacing.TouchMin
    val MinTouchTarget = DesignTokens.Spacing.TouchMin
}

/**
 * Strictly locked to the 5-step DESIGN.md radius scale: 8 / 12 / 16 / 22 / full.
 */
object SrtShapes {
    val Sm = DesignTokens.Rounded.Sm
    val Md = DesignTokens.Rounded.Md
    val Lg = DesignTokens.Rounded.Lg
    val Xl = DesignTokens.Rounded.Xl
    val Full = DesignTokens.Rounded.Full

    val Card = DesignTokens.Rounded.Lg
    val SheetTop = RoundedCornerShape(topStart = 22.dp, topEnd = 22.dp)
    val Sheet = DesignTokens.Rounded.Xl
    val Input = DesignTokens.Rounded.Md
    val Button = DesignTokens.Rounded.Lg
    val TonalButton = DesignTokens.Rounded.Md
    val Pill = DesignTokens.Rounded.Full
    val Item = DesignTokens.Rounded.Md
    val Chip = DesignTokens.Rounded.Sm
}

@Immutable
data class SrtExtendedColors(
    val isDark: Boolean,
    val primaryStrong: Color,
    val paperStage: Color,
    val paperElevated: Color,
    val paperSubtle: Color,
    val stageTopBorder: Color,
    val avatarBg: Color,
    val avatarInk: Color,
    val partnerBubbleBg: Color,
    val partnerBubbleInk: Color,
    val processingBg: Color,
    val processingInk: Color,
    val viewfinderBg: Color,
    val viewfinderScrim: Color,
    val viewfinderInk: Color,
    val skeletonHand: Color,
    val skeletonActive: Color,
)

private val LightExtendedColors = SrtExtendedColors(
    isDark = false,
    primaryStrong = DeepPineStrong,
    paperStage = Paper,
    paperElevated = PaperRaised,
    paperSubtle = PaperSubtle,
    stageTopBorder = Hairline,
    avatarBg = AvatarBgLight,
    avatarInk = AvatarInkLight,
    partnerBubbleBg = PaperSubtle,
    partnerBubbleInk = Ink,
    processingBg = WarmAmberContainer,
    processingInk = WarmAmberOnContainer,
    viewfinderBg = ViewfinderBg,
    viewfinderScrim = ViewfinderScrim,
    viewfinderInk = ViewfinderInk,
    skeletonHand = SkeletonHand,
    skeletonActive = SkeletonActive,
)

private val DarkExtendedColors = SrtExtendedColors(
    isDark = true,
    primaryStrong = Color(0xFF33A390),
    paperStage = DarkBackground,
    paperElevated = DarkSurface,
    paperSubtle = DarkSurfaceRaised,
    stageTopBorder = DarkOutline,
    avatarBg = DarkAvatarBg,
    avatarInk = DarkAvatarInk,
    partnerBubbleBg = DarkSurfaceRaised,
    partnerBubbleInk = DarkText,
    processingBg = DarkSecondaryContainer,
    processingInk = DarkOnSecondaryContainer,
    viewfinderBg = ViewfinderBg,
    viewfinderScrim = ViewfinderScrim,
    viewfinderInk = ViewfinderInk,
    skeletonHand = SkeletonHand,
    skeletonActive = SkeletonActive,
)

val LocalSrtColors = staticCompositionLocalOf { LightExtendedColors }

private val DarkColorScheme = darkColorScheme(
    primary = DarkPrimary,
    onPrimary = DarkOnPrimary,
    primaryContainer = DarkPrimaryContainer,
    onPrimaryContainer = DarkOnPrimaryContainer,
    secondary = DarkSecondary,
    onSecondary = DarkOnSecondary,
    secondaryContainer = DarkSecondaryContainer,
    onSecondaryContainer = DarkOnSecondaryContainer,
    tertiary = Color(0xFF8BB2C2),
    onTertiary = Color(0xFF0E2530),
    background = DarkBackground,
    onBackground = DarkText,
    surface = DarkSurface,
    onSurface = DarkText,
    surfaceVariant = DarkSurfaceRaised,
    onSurfaceVariant = DarkMuted,
    surfaceContainerLowest = Color(0xFF131817),
    surfaceContainerLow = DarkSurfaceLow,
    surfaceContainer = DarkSurface,
    surfaceContainerHigh = DarkSurfaceRaised,
    surfaceContainerHighest = DarkSurfaceHigh,
    outline = Color(0xFF475451),
    outlineVariant = DarkOutline,
    error = DarkError,
    onError = DarkOnError,
    errorContainer = DarkErrorContainer,
    onErrorContainer = DarkOnErrorContainer,
)

private val LightColorScheme = lightColorScheme(
    primary = DeepPine,
    onPrimary = DesignTokens.Colors.OnPrimary,
    primaryContainer = DeepPineContainer,
    onPrimaryContainer = DeepPineOnContainer,
    secondary = WarmAmber,
    onSecondary = Color.White,
    secondaryContainer = WarmAmberContainer,
    onSecondaryContainer = WarmAmberOnContainer,
    tertiary = SlateBlue,
    onTertiary = Color.White,
    background = Paper,
    onBackground = Ink,
    surface = PaperRaised,
    onSurface = Ink,
    surfaceVariant = PaperSubtle,
    onSurfaceVariant = Slate,
    surfaceContainerLowest = PaperRaised,
    surfaceContainerLow = Paper,
    surfaceContainer = PaperSubtle,
    surfaceContainerHigh = LightSurfaceHigh,
    surfaceContainerHighest = LightSurfaceHighest,
    outline = LightOutline,
    outlineVariant = Hairline,
    error = DangerColor,
    onError = DesignTokens.Colors.OnError,
    errorContainer = LightErrorContainer,
    onErrorContainer = LightOnErrorContainer,
)

object SrtTheme {
    val colors: SrtExtendedColors
        @Composable
        get() = LocalSrtColors.current
}

@Composable
fun SRTAppTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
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
    val extendedColors = if (darkTheme) DarkExtendedColors else LightExtendedColors
    val reducedMotion = rememberSystemReducedMotion()

    CompositionLocalProvider(
        LocalSrtColors provides extendedColors,
        LocalReducedMotion provides reducedMotion,
    ) {
        MaterialTheme(
            colorScheme = colorScheme,
            typography = Typography,
            content = content,
        )
    }
}
