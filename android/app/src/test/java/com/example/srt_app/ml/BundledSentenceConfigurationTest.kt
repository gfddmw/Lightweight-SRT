package com.example.srt_app.ml

import org.junit.Assert.*
import org.junit.Test

class BundledSentenceConfigurationTest {
    private val bundle = """{
        "schema_version":1,
        "endpoint":"https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        "model":"qwen-plus",
        "api_key":"local-test-placeholder"
    }"""

    @Test fun `first install imports valid packaged configuration`() {
        val config = BundledSentenceConfiguration.resolve(null, bundle)
        assertEquals("qwen-plus", config.model)
        assertEquals("local-test-placeholder", config.apiKey)
        assertNull(config.validationFailure())
    }

    @Test fun `saved user configuration takes priority over packaged defaults`() {
        val saved = SentenceTranslationConfig(model = "custom-model", apiKey = "saved-placeholder")
        assertEquals(saved, BundledSentenceConfiguration.resolve(saved, bundle))
    }

    @Test fun `explicitly clearing the key keeps online generation disabled after restart`() {
        val disabled = SentenceTranslationConfig(apiKey = "")
        assertEquals(disabled, BundledSentenceConfiguration.resolve(disabled, bundle))
    }

    @Test fun `ordinary builds and invalid bootstrap data require manual configuration`() {
        for (json in listOf(null, "", "not-json", "{}", bundle.replace("\"schema_version\":1", "\"schema_version\":2"),
            bundle.replace("https://", "http://"), bundle.replace("local-test-placeholder", ""))) {
            assertEquals(SentenceFailure.NotConfigured,
                BundledSentenceConfiguration.resolve(null, json).validationFailure())
        }
    }
}
