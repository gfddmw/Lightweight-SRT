package com.example.srt_app.ml

import com.example.srt_app.BuildConfig
import com.google.gson.JsonParser
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Test

class TranslatorAssetTest {
    @Test
    fun `translator uses the versioned CSL Daily holistic model`() {
        assertEquals("csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx", OnnxCslDailyBackend.ONNX_MODEL_ASSET)
        assertEquals(
            "csl_daily_holistic77_conformer3_d7v2_int8_qdq.onnx.manifest.json",
            OnnxCslDailyBackend.ONNX_MANIFEST_ASSET,
        )
        assertEquals(77, CSL_DAILY_POINT_COUNT)
        assertEquals(2005, CSL_DAILY_CLASS_COUNT)
        assertEquals(2004, CSL_DAILY_BLANK_ID)
        assertEquals(1.75f, CSL_DAILY_DECODER_CONFIG.temperature, 0.0001f)
        assertEquals(-0.40f, CSL_DAILY_DECODER_CONFIG.blankBias, 0.0001f)
        assertEquals(16, CSL_DAILY_DECODER_CONFIG.beamWidth)
        assertEquals(12, CSL_DAILY_DECODER_CONFIG.tokenTopK)
        assertEquals(3, CSL_DAILY_DECODER_CONFIG.maxAlternatives)
        assertEquals(16, CSL_DAILY_GLOSS_LM_MBR_CONFIG.nbestSize)
        assertEquals(0.025, CSL_DAILY_GLOSS_LM_MBR_CONFIG.lmWeight, 1e-6)
        assertEquals(0.10, CSL_DAILY_GLOSS_LM_MBR_CONFIG.wordBonus, 1e-6)
        assertEquals(0.50, CSL_DAILY_GLOSS_LM_MBR_CONFIG.posteriorScale, 1e-6)
    }

    @Test
    fun `parseDecoderConfig reads frozen calibration fields from ONNX manifest`() {
        val obj = JsonParser.parseString(
            """
            {
              "decoder": {
                "blank_id": 2004,
                "token_min_id": 4,
                "token_max_id": 2003,
                "temperature": 1.75,
                "blank_bias": -0.4,
                "beam_width": 16,
                "token_top_k": 12
              }
            }
            """.trimIndent(),
        ).asJsonObject
        val cfg = OnnxCslDailyBackend.parseDecoderConfig(obj)
        assertEquals(1.75f, cfg.temperature, 1e-5f)
        assertEquals(-0.40f, cfg.blankBias, 1e-5f)
        assertEquals(16, cfg.beamWidth)
        assertEquals(12, cfg.tokenTopK)
        assertEquals(CSL_DAILY_DECODER_CONFIG, OnnxCslDailyBackend.parseDecoderConfig(null))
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
    fun `pocket gloss LM asset names match exported ONNX manifest`() {
        assertEquals("gloss_lm_int8.onnx", OnnxNeuralGlossLmBackend.ONNX_GLOSS_LM_ASSET)
        assertEquals("gloss_lm_onnx_manifest.json", OnnxNeuralGlossLmBackend.ONNX_GLOSS_LM_MANIFEST_ASSET)
    }

    @Test
    fun `bundled acoustic manifest does not leak host absolute paths`() {
        val manifestFile = File("src/main/assets/${OnnxCslDailyBackend.ONNX_MANIFEST_ASSET}")
        val obj = JsonParser.parseString(manifestFile.readText(Charsets.UTF_8)).asJsonObject
        val sourceCkpt = obj.get("source_checkpoint")?.asString.orEmpty()
        assertFalse("Manifest must not contain drive-letter absolute path: $sourceCkpt", sourceCkpt.contains(":\\"))
        assertFalse("Manifest must not start with filesystem root: $sourceCkpt", sourceCkpt.startsWith("/"))
    }

    @Test
    fun `default build is pure offline with no hardcoded cloud endpoints`() {
        assertFalse(BuildConfig.SRT_CLOUD_ACCOUNT_ENABLED)
        assertEquals("", BuildConfig.SRT_CLOUD_API_BASE_URL)
        assertEquals("", BuildConfig.SRT_OSS_BUCKET)
        assertEquals("", BuildConfig.SRT_OSS_ENDPOINT)
    }
}
