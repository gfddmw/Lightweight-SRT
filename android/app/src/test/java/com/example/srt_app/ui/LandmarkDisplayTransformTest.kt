package com.example.srt_app.ui

import org.junit.Assert.assertEquals
import org.junit.Test

class LandmarkDisplayTransformTest {
    @Test
    fun `landmark maps directly when source and preview have the same aspect ratio`() {
        val point = landmarkDisplayPoint(
            x = 0.2f,
            y = 0.4f,
            inputWidth = 360,
            inputHeight = 800,
            rotationDegrees = 0,
            cropLeft = 0,
            cropTop = 0,
            cropRight = 360,
            cropBottom = 800,
            mirrorHorizontally = false,
            viewportWidth = 360f,
            viewportHeight = 800f,
        )

        assertEquals(72f, point.x, 0.0001f)
        assertEquals(320f, point.y, 0.0001f)
    }

    @Test
    fun `unrotated MediaPipe landmarks map through CameraX crop and rotation`() {
        fun map(y: Float) = landmarkDisplayPoint(
            x = 0.5f,
            y = y,
            inputWidth = 640,
            inputHeight = 480,
            rotationDegrees = 90,
            cropLeft = 0,
            cropTop = 96,
            cropRight = 640,
            cropBottom = 384,
            mirrorHorizontally = false,
            viewportWidth = 360f,
            viewportHeight = 800f,
        )

        assertEquals(360f, map(0.2f).x, 0.0001f)
        assertEquals(180f, map(0.5f).x, 0.0001f)
        assertEquals(0f, map(0.8f).x, 0.0001f)
        assertEquals(400f, map(0.5f).y, 0.0001f)
    }

    @Test
    fun `front preview mirrors the crop relative x coordinate`() {
        val point = landmarkDisplayPoint(
            x = 0.5f,
            y = 0.2f,
            inputWidth = 640,
            inputHeight = 480,
            rotationDegrees = 90,
            cropLeft = 0,
            cropTop = 96,
            cropRight = 640,
            cropBottom = 384,
            mirrorHorizontally = true,
            viewportWidth = 360f,
            viewportHeight = 800f,
        )

        assertEquals(0f, point.x, 0.0001f)
        assertEquals(400f, point.y, 0.0001f)
    }
}
