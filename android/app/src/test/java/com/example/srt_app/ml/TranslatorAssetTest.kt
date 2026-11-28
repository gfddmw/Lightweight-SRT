package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Test

class TranslatorAssetTest {
    @Test
    fun `translator uses the versioned CSL Daily holistic model`() {
        assertEquals("csl_daily_holistic77_conformer3_v2.ptl", TRANSLATOR_MODEL_ASSET)
        assertEquals(77, CSL_DAILY_POINT_COUNT)
        assertEquals(2005, CSL_DAILY_CLASS_COUNT)
        assertEquals(2004, CSL_DAILY_BLANK_ID)
        assertEquals(1.8f, CSL_DAILY_DECODER_CONFIG.temperature, 0.0001f)
        assertEquals(-0.30f, CSL_DAILY_DECODER_CONFIG.blankBias, 0.0001f)
        assertEquals(10, CSL_DAILY_DECODER_CONFIG.beamWidth)
        assertEquals(12, CSL_DAILY_DECODER_CONFIG.tokenTopK)
    }

    @Test
    fun `native inference leaves CPU capacity for camera and UI`() {
        assertEquals(1, recommendedTorchThreads(1))
        assertEquals(4, recommendedTorchThreads(4))
        assertEquals(5, recommendedTorchThreads(8))
    }

    @Test
    fun `evaluation thread override is restricted to safe benchmark range`() {
        assertEquals(1, resolveTorchThreads(8, 1))
        assertEquals(3, resolveTorchThreads(8, 3))
        assertEquals(4, resolveTorchThreads(8, 4))
        assertEquals(5, resolveTorchThreads(8, 5))
        assertEquals(5, resolveTorchThreads(8, null))
        assertEquals(1, resolveTorchThreads(1, 4))
    }

    @Test
    fun `deployment manifest runtime must match the bundled Lite runtime`() {
        assertEquals(null, torchLiteRuntimeCompatibilityError("1.13.1"))
        val error = requireNotNull(torchLiteRuntimeCompatibilityError("2.7.1+cu118"))
        assertEquals(true, error.contains("Re-export"))
    }
}
