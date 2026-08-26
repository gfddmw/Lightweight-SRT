package com.example.srt_app.ui

import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.FlipCameraAndroid
import androidx.compose.material.icons.filled.Translate
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.view.doOnLayout
import com.example.srt_app.R
import com.example.srt_app.ml.DEPLOYED_OUTPUT_LANGUAGE
import com.example.srt_app.ml.DEPLOYED_SIGN_LANGUAGE
import com.example.srt_app.ui.theme.BrandBlueLight
import com.example.srt_app.ui.theme.CameraScrim
import com.example.srt_app.ui.theme.SuccessColor
import com.example.srt_app.ui.theme.WarningColor
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult

@Composable
fun SRTScreen(
    translationResult: String,
    translationCandidate: String = "",
    translationNotice: String = "",
    onStartCamera: (PreviewView) -> Unit,
    onNavigateToProfile: () -> Unit,
    onFlipCamera: () -> Unit = {},
    showSkeleton: Boolean = true,
    handLandmarks: HandLandmarkerResult? = null,
    analysisInputWidth: Int = 0,
    analysisInputHeight: Int = 0,
    analysisRotationDegrees: Int = 0,
    analysisCropLeft: Int = 0,
    analysisCropTop: Int = 0,
    analysisCropRight: Int = 0,
    analysisCropBottom: Int = 0,
    isFrontCamera: Boolean = false,
    signLanguage: String = DEPLOYED_SIGN_LANGUAGE,
    outputLanguage: String = DEPLOYED_OUTPUT_LANGUAGE,
    textSize: String = "AA",
) {
    val hasHand = handLandmarks?.landmarks()?.isNotEmpty() == true
    val uiModel = translatorUiModel(
        hasHand = hasHand,
        translation = translationResult,
        candidate = translationCandidate,
        notice = translationNotice,
    )
    val outputShort = if (outputLanguage == "en") "EN" else "中文"

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black),
    ) {
        CameraPreview(onStartCamera)

        if (showSkeleton && handLandmarks != null) {
            SkeletonOverlay(
                handLandmarks = handLandmarks,
                inputWidth = analysisInputWidth,
                inputHeight = analysisInputHeight,
                rotationDegrees = analysisRotationDegrees,
                cropLeft = analysisCropLeft,
                cropTop = analysisCropTop,
                cropRight = analysisCropRight,
                cropBottom = analysisCropBottom,
                mirrorHorizontally = isFrontCamera,
            )
        }

        TranslatorTopBar(
            signLanguage = signLanguage,
            outputLanguage = outputShort,
            modifier = Modifier.align(Alignment.TopCenter),
        )

        FilledIconButton(
            onClick = onFlipCamera,
            modifier = Modifier
                .align(Alignment.CenterEnd)
                .padding(end = 16.dp)
                .size(48.dp),
            colors = IconButtonDefaults.filledIconButtonColors(
                containerColor = CameraScrim,
                contentColor = Color.White,
            ),
        ) {
            Icon(
                imageVector = Icons.Default.FlipCameraAndroid,
                contentDescription = stringResource(R.string.flip_camera),
            )
        }

        RecognitionStatus(
            phase = uiModel.phase,
            modifier = Modifier
                .align(Alignment.TopStart)
                .statusBarsPadding()
                .padding(start = 16.dp, top = 72.dp),
        )

        TranslationPanel(
            model = uiModel,
            textSize = textSize,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(horizontal = 12.dp)
                .padding(bottom = 84.dp),
        )

        SenseBottomNavBar(
            modifier = Modifier.align(Alignment.BottomCenter),
            selectedTab = 1,
            onNavigateToProfile = onNavigateToProfile,
            onNavigateToTranslator = {},
        )
    }
}

@Composable
private fun TranslatorTopBar(
    signLanguage: String,
    outputLanguage: String,
    modifier: Modifier = Modifier,
) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        color = CameraScrim,
    ) {
        Row(
            modifier = Modifier
                .statusBarsPadding()
                .padding(horizontal = 18.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(
                imageVector = Icons.Default.Translate,
                contentDescription = null,
                tint = Color.White,
                modifier = Modifier.size(22.dp),
            )
            Text(
                text = stringResource(R.string.app_name),
                modifier = Modifier.padding(start = 10.dp),
                color = Color.White,
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold,
            )
            Spacer(modifier = Modifier.weight(1f))
            Text(
                text = "$signLanguage  →  $outputLanguage",
                color = Color.White.copy(alpha = 0.9f),
                style = MaterialTheme.typography.labelMedium,
            )
        }
    }
}

@Composable
private fun RecognitionStatus(
    phase: RecognitionPhase,
    modifier: Modifier = Modifier,
) {
    val label = when (phase) {
        RecognitionPhase.WaitingForHand -> stringResource(R.string.recognition_waiting)
        RecognitionPhase.Recognizing -> stringResource(R.string.recognition_in_progress)
        RecognitionPhase.Translated -> stringResource(R.string.recognition_complete)
        RecognitionPhase.NoMatch -> stringResource(R.string.recognition_no_match)
    }
    val statusColor = when (phase) {
        RecognitionPhase.WaitingForHand -> WarningColor
        RecognitionPhase.Recognizing -> Color.White
        RecognitionPhase.Translated -> SuccessColor
        RecognitionPhase.NoMatch -> WarningColor
    }

    Surface(
        modifier = modifier.semantics { liveRegion = LiveRegionMode.Polite },
        color = CameraScrim,
        shape = RoundedCornerShape(10.dp),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 11.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(8.dp)
                    .background(statusColor, CircleShape),
            )
            Text(
                text = label,
                color = Color.White,
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.Medium,
            )
        }
    }
}

@Composable
private fun TranslationPanel(
    model: TranslatorUiModel,
    textSize: String,
    modifier: Modifier = Modifier,
) {
    val resultSize = when (textSize) {
        "A" -> 22.sp
        "AAA" -> 30.sp
        else -> 26.sp
    }
    val placeholder = stringResource(R.string.result_placeholder)
    val candidateColor = MaterialTheme.colorScheme.onSurfaceVariant
    val result = buildAnnotatedString {
        if (model.notice.isNotEmpty()) {
            append(model.notice)
        } else if (!model.hasResult) {
            append(placeholder)
        } else {
            append(model.translation)
            if (model.candidate.isNotEmpty()) {
                if (model.translation.isNotEmpty()) append(" ")
                withStyle(SpanStyle(color = candidateColor)) {
                    append(model.candidate)
                }
            }
        }
    }

    Surface(
        modifier = modifier.fillMaxWidth(),
        color = MaterialTheme.colorScheme.surface,
        contentColor = MaterialTheme.colorScheme.onSurface,
        shape = RoundedCornerShape(16.dp),
    ) {
        Column(modifier = Modifier.padding(horizontal = 18.dp, vertical = 16.dp)) {
            Text(
                text = stringResource(R.string.recognized_sign),
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                style = MaterialTheme.typography.labelMedium,
            )
            Text(
                text = result,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 6.dp)
                    .semantics { liveRegion = LiveRegionMode.Polite },
                color = if (model.hasResult) {
                    MaterialTheme.colorScheme.onSurface
                } else {
                    MaterialTheme.colorScheme.onSurfaceVariant
                },
                fontSize = resultSize,
                lineHeight = resultSize * 1.25f,
                fontWeight = if (model.hasResult) FontWeight.SemiBold else FontWeight.Normal,
                maxLines = 3,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@Composable
fun CameraPreview(onStartCamera: (PreviewView) -> Unit) {
    AndroidView(
        factory = { context ->
            PreviewView(context).apply {
                implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                scaleType = PreviewView.ScaleType.FILL_CENTER
                doOnLayout { onStartCamera(this) }
            }
        },
        modifier = Modifier.fillMaxSize(),
    )
}

@Composable
fun SkeletonOverlay(
    handLandmarks: HandLandmarkerResult,
    inputWidth: Int,
    inputHeight: Int,
    rotationDegrees: Int,
    cropLeft: Int,
    cropTop: Int,
    cropRight: Int,
    cropBottom: Int,
    mirrorHorizontally: Boolean,
) {
    Canvas(modifier = Modifier.fillMaxSize()) {
        handLandmarks.landmarks().forEach { handLandmark ->
            HandLandmarker.HAND_CONNECTIONS.forEach { connection ->
                val start = handLandmark[connection.start()]
                val end = handLandmark[connection.end()]
                val displayStart = landmarkDisplayPoint(
                    x = start.x(),
                    y = start.y(),
                    inputWidth = inputWidth,
                    inputHeight = inputHeight,
                    rotationDegrees = rotationDegrees,
                    cropLeft = cropLeft,
                    cropTop = cropTop,
                    cropRight = cropRight,
                    cropBottom = cropBottom,
                    mirrorHorizontally = mirrorHorizontally,
                    viewportWidth = size.width,
                    viewportHeight = size.height,
                )
                val displayEnd = landmarkDisplayPoint(
                    x = end.x(),
                    y = end.y(),
                    inputWidth = inputWidth,
                    inputHeight = inputHeight,
                    rotationDegrees = rotationDegrees,
                    cropLeft = cropLeft,
                    cropTop = cropTop,
                    cropRight = cropRight,
                    cropBottom = cropBottom,
                    mirrorHorizontally = mirrorHorizontally,
                    viewportWidth = size.width,
                    viewportHeight = size.height,
                )
                drawLine(
                    color = Color.White.copy(alpha = 0.82f),
                    start = Offset(displayStart.x, displayStart.y),
                    end = Offset(displayEnd.x, displayEnd.y),
                    strokeWidth = 2.dp.toPx(),
                )
            }
            handLandmark.forEach { landmark ->
                val displayPoint = landmarkDisplayPoint(
                    x = landmark.x(),
                    y = landmark.y(),
                    inputWidth = inputWidth,
                    inputHeight = inputHeight,
                    rotationDegrees = rotationDegrees,
                    cropLeft = cropLeft,
                    cropTop = cropTop,
                    cropRight = cropRight,
                    cropBottom = cropBottom,
                    mirrorHorizontally = mirrorHorizontally,
                    viewportWidth = size.width,
                    viewportHeight = size.height,
                )
                drawCircle(
                    color = BrandBlueLight,
                    radius = 3.dp.toPx(),
                    center = Offset(displayPoint.x, displayPoint.y),
                )
            }
        }
    }
}
