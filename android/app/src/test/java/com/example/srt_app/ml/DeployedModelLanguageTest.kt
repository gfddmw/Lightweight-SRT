package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Test

class DeployedModelLanguageTest {
    @Test
    fun `bundled CSL Daily model replaces stale sign language preferences`() {
        assertEquals("CSL", deployedSignLanguage(null))
        assertEquals("CSL", deployedSignLanguage("ASL"))
        assertEquals("CSL", deployedSignLanguage("unknown"))
    }

    @Test
    fun `bundled Chinese vocabulary replaces stale output language preferences`() {
        assertEquals("zh", deployedOutputLanguage(null))
        assertEquals("zh", deployedOutputLanguage("en"))
    }
}
