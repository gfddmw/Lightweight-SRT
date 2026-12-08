package com.example.srt_app.ui.theme

import androidx.compose.material3.Typography
import androidx.compose.ui.text.TextStyle

/**
 * Editorial typography tokens directly backed by [DesignTokens.Typography].
 */
object SrtTypography {
    val FaceToFaceDisplay: TextStyle = DesignTokens.Typography.FaceToFaceDisplay
    val TranscriptHero: TextStyle = DesignTokens.Typography.TranscriptHero
    val TranscriptHistory: TextStyle = DesignTokens.Typography.TranscriptHistory
    val GlossTicker: TextStyle = DesignTokens.Typography.GlossTicker
    val HeadlineLg: TextStyle = DesignTokens.Typography.HeadlineLg
    val TitleMd: TextStyle = DesignTokens.Typography.TitleMd
    val BodyMd: TextStyle = DesignTokens.Typography.BodyMd
    val BodySm: TextStyle = DesignTokens.Typography.BodySm
    val LabelMd: TextStyle = DesignTokens.Typography.LabelMd
    val LabelSm: TextStyle = DesignTokens.Typography.LabelSm
}

val Typography = Typography(
    displaySmall = DesignTokens.Typography.FaceToFaceDisplay,
    headlineLarge = DesignTokens.Typography.HeadlineLg,
    headlineMedium = DesignTokens.Typography.HeadlineLg,
    headlineSmall = DesignTokens.Typography.TranscriptHero,
    titleLarge = DesignTokens.Typography.TranscriptHero,
    titleMedium = DesignTokens.Typography.TitleMd,
    titleSmall = DesignTokens.Typography.LabelMd,
    bodyLarge = DesignTokens.Typography.BodyMd,
    bodyMedium = DesignTokens.Typography.BodyMd,
    bodySmall = DesignTokens.Typography.BodySm,
    labelLarge = DesignTokens.Typography.LabelMd,
    labelMedium = DesignTokens.Typography.LabelSm,
    labelSmall = DesignTokens.Typography.LabelSm,
)
