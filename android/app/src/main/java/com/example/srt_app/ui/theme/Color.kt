package com.example.srt_app.ui.theme

import androidx.compose.ui.graphics.Color

// Ink & Aperture (澄砚光学) semantic palette backed by DesignTokens.Colors
val Ink = DesignTokens.Colors.OnSurface
val Paper = DesignTokens.Colors.Surface
val PaperRaised = DesignTokens.Colors.SurfaceElevated
val PaperSubtle = DesignTokens.Colors.SurfaceSubtle
val Slate = DesignTokens.Colors.OnSurfaceMuted
val Hairline = DesignTokens.Colors.Outline

val DeepPine = DesignTokens.Colors.Primary
val DeepPineStrong = DesignTokens.Colors.PrimaryStrong
val DeepPineContainer = DesignTokens.Colors.PrimaryContainer
val DeepPineOnContainer = DesignTokens.Colors.OnPrimaryContainer

val WarmAmber = DesignTokens.Colors.Secondary
val WarmAmberContainer = DesignTokens.Colors.SecondaryContainer
val WarmAmberOnContainer = DesignTokens.Colors.OnSecondaryContainer

val SlateBlue = DesignTokens.Colors.Tertiary

val AvatarBgLight = DesignTokens.Colors.AvatarBg
val AvatarInkLight = DesignTokens.Colors.AvatarInk

val ViewfinderBg = DesignTokens.Colors.ViewfinderBg
val ViewfinderScrim = DesignTokens.Colors.ViewfinderScrim
val ViewfinderInk = DesignTokens.Colors.ViewfinderInk
val SkeletonHand = DesignTokens.Colors.SkeletonHand
val SkeletonActive = DesignTokens.Colors.SkeletonActive

// Night Ink dark palette
val DarkBackground = DesignTokens.Colors.DarkSurface
val DarkSurface = DesignTokens.Colors.DarkSurfaceElevated
val DarkSurfaceLow = DesignTokens.Colors.DarkSurface
val DarkSurfaceRaised = DesignTokens.Colors.DarkSurfaceSubtle
val DarkSurfaceHigh = Color(0xFF313B39)
val DarkSurfaceHighest = Color(0xFF3A4644)
val DarkText = DesignTokens.Colors.DarkOnSurface
val DarkMuted = DesignTokens.Colors.DarkOnSurfaceMuted
val DarkOutline = DesignTokens.Colors.DarkOutline
val DarkAvatarBg = DesignTokens.Colors.DarkAvatarBg
val DarkAvatarInk = DesignTokens.Colors.DarkAvatarInk
val DarkPrimary = DesignTokens.Colors.DarkPrimary
val DarkOnPrimary = DesignTokens.Colors.DarkOnPrimary
val DarkPrimaryContainer = Color(0xFF153631)
val DarkOnPrimaryContainer = Color(0xFFC2ECE4)
val DarkSecondary = Color(0xFFF0B34A)
val DarkOnSecondary = Color(0xFF2B1702)
val DarkSecondaryContainer = Color(0xFF3B2814)
val DarkOnSecondaryContainer = Color(0xFFF7D6A2)

// Semantic status colors
val SuccessColor = DesignTokens.Colors.Primary
val WarningColor = DesignTokens.Colors.Secondary
val DangerColor = DesignTokens.Colors.Error
val LightErrorContainer = DesignTokens.Colors.ErrorContainer
val LightOnErrorContainer = DesignTokens.Colors.OnErrorContainer
val DarkError = DesignTokens.Colors.DarkError
val DarkOnError = DesignTokens.Colors.DarkOnError
val DarkErrorContainer = Color(0xFF471F1A)
val DarkOnErrorContainer = Color(0xFFFFD6D0)

// Optical viewfinder matte pill colors (SurfaceView-safe, zero backdrop blur required)
val CameraScrim = ViewfinderScrim.copy(alpha = 0.82f)
val CameraPillBg = ViewfinderScrim.copy(alpha = 0.84f)
val CameraPillBorder = Color(0x24FFFFFF)

// Compatibility aliases retained for legacy references
val BrandBlue = DeepPine
val BrandBlueLight = DarkPrimary
val BrandBlueContainer = DeepPineContainer
val BrandBlueOnContainer = DeepPineOnContainer

val LightSurfaceLowest = PaperRaised
val LightSurfaceLow = Paper
val LightSurfaceContainer = PaperSubtle
val LightSurfaceHigh = Color(0xFFE3DDD1)
val LightSurfaceHighest = Hairline
val LightOutline = Color(0xFF9C968A)

val SurfaceDim = Paper
val OnBackground = Ink
val OnSurface = Ink
val SurfaceVariant = PaperSubtle
val PrimaryFixed = DeepPineContainer
val OnPrimaryFixed = DeepPineOnContainer
val SurfaceBright = PaperRaised
val SurfaceContainerLow = Paper
val SurfaceContainer = PaperSubtle
val SurfaceContainerHigh = LightSurfaceHigh
val SurfaceContainerHighest = LightSurfaceHighest
val PrimaryColor = DeepPine
val SecondaryColor = WarmAmber
val TertiaryColor = SlateBlue
val ColorOnWarm = DeepPineOnContainer
val OnSurfaceVariant = Slate
val OutlineVariant = Hairline

val CharcoalBackground = SurfaceDim
val GlowingBlue = PrimaryColor
val PureWhite = Color.White
val GrayText = OnSurfaceVariant
val SurfaceDark = SurfaceContainer
val PrimaryBlue = PrimaryColor
val OnPrimaryDark = DeepPineOnContainer
val ErrorRed = DangerColor
