package com.example.srt_app.camera

import org.junit.Assert.assertEquals
import org.junit.Test

class CameraAnalysisContractTest {
    @Test
    fun `analysis is bounded to VGA resolution`() {
        assertEquals(640, CAMERA_ANALYSIS_WIDTH)
        assertEquals(480, CAMERA_ANALYSIS_HEIGHT)
    }
}
