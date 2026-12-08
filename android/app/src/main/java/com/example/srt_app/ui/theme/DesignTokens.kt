// GENERATED FILE — DO NOT EDIT DIRECTLY.
// Source of truth: android/DESIGN.md + android/design-tokens.dtcg.json
// Regenerate with: npm --prefix android/design-system run sync:compose

package com.example.srt_app.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp

data class SrtComponentToken(
    val backgroundColor: Color,
    val textColor: Color,
    val typography: TextStyle? = null,
    val rounded: RoundedCornerShape? = null,
    val padding: Dp? = null,
    val height: Dp? = null,
    val width: Dp? = null,
    val size: Dp? = null,
)

object DesignTokens {
    object Colors {
        val Primary = Color(0xFF0D6B5E)
        val PrimaryStrong = Color(0xFF084D43)
        val OnPrimary = Color(0xFFFFFFFF)
        val PrimaryContainer = Color(0xFFE2EFEA)
        val OnPrimaryContainer = Color(0xFF09423A)
        val Secondary = Color(0xFF9A4A07)
        val SecondaryContainer = Color(0xFFFCF1E1)
        val OnSecondaryContainer = Color(0xFF753604)
        val Tertiary = Color(0xFF3A5A67)
        val Surface = Color(0xFFF5F2EA)
        val SurfaceElevated = Color(0xFFFDFCFA)
        val SurfaceSubtle = Color(0xFFEAE5DA)
        val Outline = Color(0xFFD9D2C5)
        val OnSurface = Color(0xFF181B1A)
        val OnSurfaceMuted = Color(0xFF575E5B)
        val AvatarBg = Color(0xFFE6DCD0)
        val AvatarInk = Color(0xFF4A3B2C)
        val Error = Color(0xFFB53322)
        val OnError = Color(0xFFFFFFFF)
        val ErrorContainer = Color(0xFFFCECE9)
        val OnErrorContainer = Color(0xFF862114)
        val ViewfinderBg = Color(0xFF0F1313)
        val ViewfinderScrim = Color(0xFF101615)
        val ViewfinderInk = Color(0xFFF1F5F4)
        val SkeletonHand = Color(0xFF38D6BA)
        val SkeletonActive = Color(0xFFF0B34A)
        val DarkSurface = Color(0xFF191E1D)
        val DarkSurfaceElevated = Color(0xFF212726)
        val DarkSurfaceSubtle = Color(0xFF2A3231)
        val DarkOutline = Color(0xFF2E3836)
        val DarkOnSurface = Color(0xFFEFECE6)
        val DarkOnSurfaceMuted = Color(0xFFA6B1AD)
        val DarkAvatarBg = Color(0xFF2D3431)
        val DarkAvatarInk = Color(0xFFDFD5C5)
        val DarkError = Color(0xFFF28B7D)
        val DarkOnError = Color(0xFF2B0905)
        val DarkPrimary = Color(0xFF4AC4B0)
        val DarkOnPrimary = Color(0xFF062621)
    }

    object Spacing {
        val Xs: Dp = 4.dp
        val Sm: Dp = 8.dp
        val Md: Dp = 12.dp
        val Lg: Dp = 16.dp
        val Xl: Dp = 20.dp
        val Xxl: Dp = 24.dp
        val TouchMin: Dp = 48.dp
    }

    object Rounded {
        val Sm = RoundedCornerShape(8.dp)
        val Md = RoundedCornerShape(12.dp)
        val Lg = RoundedCornerShape(16.dp)
        val Xl = RoundedCornerShape(22.dp)
        val Full = RoundedCornerShape(percent = 50)
    }

    object Typography {
        val FaceToFaceDisplay = TextStyle(
            fontFamily = FontFamily.SansSerif,
            fontWeight = FontWeight(700),
            fontSize = 32.sp,
            lineHeight = 43.5.sp,
            letterSpacing = (-0.01).em,
        )
        val TranscriptHero = TextStyle(
            fontFamily = FontFamily.SansSerif,
            fontWeight = FontWeight(600),
            fontSize = 22.sp,
            lineHeight = 31.2.sp,
            letterSpacing = 0.em,
        )
        val TranscriptHistory = TextStyle(
            fontFamily = FontFamily.SansSerif,
            fontWeight = FontWeight(400),
            fontSize = 15.sp,
            lineHeight = 21.9.sp,
            letterSpacing = 0.em,
        )
        val GlossTicker = TextStyle(
            fontFamily = FontFamily.Monospace,
            fontWeight = FontWeight(500),
            fontSize = 13.sp,
            lineHeight = 17.6.sp,
            letterSpacing = 0.02.em,
        )
        val HeadlineLg = TextStyle(
            fontFamily = FontFamily.SansSerif,
            fontWeight = FontWeight(700),
            fontSize = 23.sp,
            lineHeight = 29.4.sp,
            letterSpacing = (-0.01).em,
        )
        val TitleMd = TextStyle(
            fontFamily = FontFamily.SansSerif,
            fontWeight = FontWeight(600),
            fontSize = 16.sp,
            lineHeight = 21.6.sp,
            letterSpacing = 0.em,
        )
        val BodyMd = TextStyle(
            fontFamily = FontFamily.SansSerif,
            fontWeight = FontWeight(400),
            fontSize = 15.sp,
            lineHeight = 23.4.sp,
            letterSpacing = 0.em,
        )
        val BodySm = TextStyle(
            fontFamily = FontFamily.SansSerif,
            fontWeight = FontWeight(400),
            fontSize = 13.sp,
            lineHeight = 19.sp,
            letterSpacing = 0.em,
        )
        val LabelMd = TextStyle(
            fontFamily = FontFamily.SansSerif,
            fontWeight = FontWeight(600),
            fontSize = 14.sp,
            lineHeight = 16.8.sp,
            letterSpacing = 0.01.em,
        )
        val LabelSm = TextStyle(
            fontFamily = FontFamily.SansSerif,
            fontWeight = FontWeight(600),
            fontSize = 12.sp,
            lineHeight = 14.4.sp,
            letterSpacing = 0.02.em,
        )
    }

    object Components {
        val ButtonShutterPrimary = SrtComponentToken(
            backgroundColor = Colors.Primary,
            textColor = Colors.OnPrimary,
            typography = Typography.LabelMd,
            rounded = Rounded.Lg,
            padding = Spacing.Lg,
            height = Spacing.TouchMin,
        )
        val ButtonShutterPrimaryPressed = SrtComponentToken(
            backgroundColor = Colors.PrimaryStrong,
            textColor = Colors.OnPrimary,
            typography = Typography.LabelMd,
            rounded = Rounded.Lg,
            height = Spacing.TouchMin,
        )
        val ButtonShutterPrimaryDark = SrtComponentToken(
            backgroundColor = Colors.DarkPrimary,
            textColor = Colors.DarkOnPrimary,
            typography = Typography.LabelMd,
            rounded = Rounded.Lg,
            height = Spacing.TouchMin,
        )
        val ButtonGhostDock = SrtComponentToken(
            backgroundColor = Colors.Surface,
            textColor = Colors.OnSurface,
            typography = Typography.LabelMd,
            rounded = Rounded.Md,
            padding = Spacing.Sm,
            height = Spacing.TouchMin,
            width = Spacing.TouchMin,
        )
        val ButtonGhostDockActive = SrtComponentToken(
            backgroundColor = Colors.PrimaryContainer,
            textColor = Colors.OnPrimaryContainer,
            typography = Typography.LabelMd,
            rounded = Rounded.Md,
            padding = Spacing.Sm,
            height = Spacing.TouchMin,
            width = Spacing.TouchMin,
        )
        val ButtonTonal = SrtComponentToken(
            backgroundColor = Colors.SurfaceSubtle,
            textColor = Colors.OnSurface,
            typography = Typography.LabelMd,
            rounded = Rounded.Md,
            padding = Spacing.Md,
            height = Spacing.TouchMin,
        )
        val ButtonDanger = SrtComponentToken(
            backgroundColor = Colors.Error,
            textColor = Colors.OnError,
            typography = Typography.LabelMd,
            rounded = Rounded.Md,
            height = Spacing.TouchMin,
        )
        val ButtonDangerDark = SrtComponentToken(
            backgroundColor = Colors.DarkError,
            textColor = Colors.DarkOnError,
            typography = Typography.LabelMd,
            rounded = Rounded.Md,
            height = Spacing.TouchMin,
        )
        val ViewfinderStage = SrtComponentToken(
            backgroundColor = Colors.ViewfinderBg,
            textColor = Colors.ViewfinderInk,
            typography = Typography.LabelSm,
            padding = Spacing.Lg,
        )
        val ViewfinderPill = SrtComponentToken(
            backgroundColor = Colors.ViewfinderScrim,
            textColor = Colors.ViewfinderInk,
            typography = Typography.LabelSm,
            rounded = Rounded.Full,
            padding = Spacing.Sm,
            height = Spacing.TouchMin,
        )
        val ViewfinderSkeletonMarker = SrtComponentToken(
            backgroundColor = Colors.ViewfinderBg,
            textColor = Colors.SkeletonHand,
            typography = Typography.LabelSm,
            rounded = Rounded.Full,
        )
        val ViewfinderMotionMarker = SrtComponentToken(
            backgroundColor = Colors.ViewfinderBg,
            textColor = Colors.SkeletonActive,
            typography = Typography.LabelSm,
            rounded = Rounded.Full,
        )
        val TranscriptStage = SrtComponentToken(
            backgroundColor = Colors.Surface,
            textColor = Colors.OnSurface,
            typography = Typography.TranscriptHero,
            rounded = Rounded.Xl,
            padding = Spacing.Xl,
        )
        val TranscriptStageDark = SrtComponentToken(
            backgroundColor = Colors.DarkSurface,
            textColor = Colors.DarkOnSurface,
            typography = Typography.TranscriptHero,
            rounded = Rounded.Xl,
            padding = Spacing.Xl,
        )
        val TranscriptStageDividerDark = SrtComponentToken(
            backgroundColor = Colors.DarkOutline,
            textColor = Colors.DarkOnSurface,
            typography = Typography.LabelSm,
            rounded = Rounded.Sm,
        )
        val TranscriptLatestLine = SrtComponentToken(
            backgroundColor = Colors.Surface,
            textColor = Colors.OnSurface,
            typography = Typography.TranscriptHero,
            padding = Spacing.Md,
        )
        val TranscriptLatestLineDark = SrtComponentToken(
            backgroundColor = Colors.DarkSurface,
            textColor = Colors.DarkOnSurface,
            typography = Typography.TranscriptHero,
            padding = Spacing.Md,
        )
        val TranscriptHistoryRow = SrtComponentToken(
            backgroundColor = Colors.Surface,
            textColor = Colors.OnSurfaceMuted,
            typography = Typography.TranscriptHistory,
            padding = Spacing.Xs,
        )
        val TranscriptHistoryRowDark = SrtComponentToken(
            backgroundColor = Colors.DarkSurface,
            textColor = Colors.DarkOnSurfaceMuted,
            typography = Typography.TranscriptHistory,
            padding = Spacing.Xs,
        )
        val PartnerReplyBubble = SrtComponentToken(
            backgroundColor = Colors.SurfaceSubtle,
            textColor = Colors.OnSurface,
            typography = Typography.BodyMd,
            rounded = Rounded.Md,
            padding = Spacing.Md,
        )
        val PartnerReplyBubbleDark = SrtComponentToken(
            backgroundColor = Colors.DarkSurfaceSubtle,
            textColor = Colors.DarkOnSurface,
            typography = Typography.BodyMd,
            rounded = Rounded.Md,
            padding = Spacing.Md,
        )
        val GlossTickerBar = SrtComponentToken(
            backgroundColor = Colors.PrimaryContainer,
            textColor = Colors.OnPrimaryContainer,
            typography = Typography.GlossTicker,
            rounded = Rounded.Sm,
            padding = Spacing.Sm,
        )
        val StatusBadgeProcessing = SrtComponentToken(
            backgroundColor = Colors.SecondaryContainer,
            textColor = Colors.Secondary,
            typography = Typography.LabelSm,
            rounded = Rounded.Full,
            padding = Spacing.Sm,
        )
        val StatusBannerProcessing = SrtComponentToken(
            backgroundColor = Colors.SecondaryContainer,
            textColor = Colors.OnSecondaryContainer,
            typography = Typography.BodySm,
            rounded = Rounded.Md,
            padding = Spacing.Md,
        )
        val StatusBannerError = SrtComponentToken(
            backgroundColor = Colors.ErrorContainer,
            textColor = Colors.OnErrorContainer,
            typography = Typography.BodySm,
            rounded = Rounded.Md,
            padding = Spacing.Md,
        )
        val FaceToFaceSheet = SrtComponentToken(
            backgroundColor = Colors.SurfaceElevated,
            textColor = Colors.OnSurface,
            typography = Typography.FaceToFaceDisplay,
            rounded = Rounded.Xl,
            padding = Spacing.Xxl,
        )
        val CommunicationCard = SrtComponentToken(
            backgroundColor = Colors.SurfaceElevated,
            textColor = Colors.OnSurface,
            typography = Typography.BodyMd,
            rounded = Rounded.Lg,
            padding = Spacing.Xl,
        )
        val CommunicationCardDark = SrtComponentToken(
            backgroundColor = Colors.DarkSurfaceElevated,
            textColor = Colors.DarkOnSurface,
            typography = Typography.BodyMd,
            rounded = Rounded.Lg,
            padding = Spacing.Xl,
        )
        val AvatarMonogram = SrtComponentToken(
            backgroundColor = Colors.AvatarBg,
            textColor = Colors.AvatarInk,
            typography = Typography.TitleMd,
            rounded = Rounded.Md,
            size = Spacing.TouchMin,
        )
        val AvatarMonogramDark = SrtComponentToken(
            backgroundColor = Colors.DarkAvatarBg,
            textColor = Colors.DarkAvatarInk,
            typography = Typography.TitleMd,
            rounded = Rounded.Md,
            size = Spacing.TouchMin,
        )
        val SettingsGroupCard = SrtComponentToken(
            backgroundColor = Colors.SurfaceElevated,
            textColor = Colors.OnSurface,
            typography = Typography.TitleMd,
            rounded = Rounded.Lg,
            padding = Spacing.Lg,
        )
        val SettingsDividerBadge = SrtComponentToken(
            backgroundColor = Colors.Outline,
            textColor = Colors.OnSurface,
            typography = Typography.LabelSm,
            rounded = Rounded.Sm,
        )
        val PageHeader = SrtComponentToken(
            backgroundColor = Colors.Surface,
            textColor = Colors.OnSurface,
            typography = Typography.HeadlineLg,
            padding = Spacing.Lg,
        )
        val InputField = SrtComponentToken(
            backgroundColor = Colors.SurfaceElevated,
            textColor = Colors.OnSurface,
            typography = Typography.BodyMd,
            rounded = Rounded.Md,
            padding = Spacing.Md,
            height = Spacing.TouchMin,
        )
        val InputFieldDark = SrtComponentToken(
            backgroundColor = Colors.DarkSurfaceSubtle,
            textColor = Colors.DarkOnSurface,
            typography = Typography.BodyMd,
            rounded = Rounded.Md,
            padding = Spacing.Md,
            height = Spacing.TouchMin,
        )
        val ChipAccentInfo = SrtComponentToken(
            backgroundColor = Colors.Tertiary,
            textColor = Colors.OnPrimary,
            typography = Typography.LabelSm,
            rounded = Rounded.Full,
            padding = Spacing.Sm,
        )
    }
}
