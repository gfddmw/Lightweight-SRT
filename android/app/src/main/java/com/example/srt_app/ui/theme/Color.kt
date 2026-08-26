package com.example.srt_app.ui.theme

import androidx.compose.ui.graphics.Color

// A quiet, utilitarian palette. The camera is allowed to be dark; the rest of
// the product follows the system theme and uses a single desaturated blue.
val Ink = Color(0xFF18202A)
val Paper = Color(0xFFF7F8FA)
val PaperRaised = Color(0xFFFFFFFF)
val Slate = Color(0xFF5C6673)
val Hairline = Color(0xFFDCE1E7)
val BrandBlue = Color(0xFF446783)
val BrandBlueLight = Color(0xFFC9E1F4)
val CameraScrim = Color(0xCC111820)

val DarkBackground = Color(0xFF101418)
val DarkSurface = Color(0xFF191E23)
val DarkSurfaceRaised = Color(0xFF22282E)
val DarkText = Color(0xFFF1F4F7)
val DarkMuted = Color(0xFFB5BDC6)
val DarkOutline = Color(0xFF3A424A)

val SuccessColor = Color(0xFF4F8A68)
val WarningColor = Color(0xFFE4A64A)
val DangerColor = Color(0xFFB94B4B)

// Compatibility aliases for the remaining form components. The app now opens
// in the light theme; the camera screen declares its own dark surfaces.
val SurfaceDim = Paper
val OnBackground = Ink
val OnSurface = Ink
val SurfaceVariant = Color(0xFFEEF1F4)
val PrimaryFixed = BrandBlueLight
val OnPrimaryFixed = Color(0xFF102737)
val SurfaceBright = PaperRaised
val SurfaceContainerLow = PaperRaised
val SurfaceContainer = PaperRaised
val SurfaceContainerHigh = Color(0xFFEEF1F4)
val SurfaceContainerHighest = Color(0xFFE5E9ED)
val PrimaryColor = BrandBlue
val SecondaryColor = Color(0xFF667783)
val TertiaryColor = Color(0xFF7B7062)
val ColorOnWarm = OnPrimaryFixed
val OnSurfaceVariant = Slate
val OutlineVariant = Hairline

val CharcoalBackground = SurfaceDim
val GlowingBlue = PrimaryColor
val PureWhite = Color.White
val GrayText = OnSurfaceVariant
val SurfaceDark = SurfaceContainer
val PrimaryBlue = PrimaryColor
val OnPrimaryDark = OnPrimaryFixed
val ErrorRed = DangerColor
