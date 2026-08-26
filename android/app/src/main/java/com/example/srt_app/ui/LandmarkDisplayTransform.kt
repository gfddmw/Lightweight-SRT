package com.example.srt_app.ui

internal data class PreviewPoint(
    val x: Float,
    val y: Float,
)

/** Maps MediaPipe's unrotated input coordinates through CameraX crop, rotation, and mirror. */
internal fun landmarkDisplayPoint(
    x: Float,
    y: Float,
    inputWidth: Int,
    inputHeight: Int,
    rotationDegrees: Int,
    cropLeft: Int = 0,
    cropTop: Int = 0,
    cropRight: Int = inputWidth,
    cropBottom: Int = inputHeight,
    mirrorHorizontally: Boolean = false,
    viewportWidth: Float,
    viewportHeight: Float,
): PreviewPoint {
    if (inputWidth <= 0 || inputHeight <= 0 || viewportWidth <= 0f || viewportHeight <= 0f) {
        return PreviewPoint(x * viewportWidth, y * viewportHeight)
    }
    val hasValidCrop = cropLeft >= 0 && cropTop >= 0 &&
        cropRight > cropLeft && cropBottom > cropTop &&
        cropRight <= inputWidth && cropBottom <= inputHeight
    val left = if (hasValidCrop) cropLeft.toFloat() else 0f
    val top = if (hasValidCrop) cropTop.toFloat() else 0f
    val right = if (hasValidCrop) cropRight.toFloat() else inputWidth.toFloat()
    val bottom = if (hasValidCrop) cropBottom.toFloat() else inputHeight.toFloat()
    val cropRelativeX = (x * inputWidth - left) / (right - left)
    val cropRelativeY = (y * inputHeight - top) / (bottom - top)
    val normalizedRotation = ((rotationDegrees % 360) + 360) % 360
    val rotatedPoint = when (normalizedRotation) {
        90 -> PreviewPoint(1f - cropRelativeY, cropRelativeX)
        180 -> PreviewPoint(1f - cropRelativeX, 1f - cropRelativeY)
        270 -> PreviewPoint(cropRelativeY, 1f - cropRelativeX)
        else -> PreviewPoint(cropRelativeX, cropRelativeY)
    }
    val displayX = if (mirrorHorizontally) 1f - rotatedPoint.x else rotatedPoint.x
    return PreviewPoint(
        x = displayX * viewportWidth,
        y = rotatedPoint.y * viewportHeight,
    )
}
