package com.example.srt_app.ml

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TranslationPresentationPolicyTest {
    private val policy = TranslationPresentationPolicy(
        provisionalConfidenceThreshold = 0.35f,
    )

    @Test
    fun `provisional text requires the stronger confidence threshold`() {
        assertFalse(policy.shouldPresent("你好", 0.34f, isFinal = false))
        assertTrue(policy.shouldPresent("你好", 0.35f, isFinal = false))
    }

    @Test
    fun `final text is presented regardless of provisional threshold`() {
        assertTrue(policy.shouldPresent("你好", 0.01f, isFinal = true))
        assertFalse(policy.shouldPresent("", 0.99f, isFinal = true))
    }

    @Test
    fun `only final text triggers speech and feedback`() {
        assertFalse(policy.shouldAnnounce(isFinal = false))
        assertTrue(policy.shouldAnnounce(isFinal = true))
    }

    @Test
    fun `default policy uses a strict provisional confidence threshold`() {
        val defaultPolicy = TranslationPresentationPolicy()

        assertFalse(defaultPolicy.shouldPresent("临时结果", 0.59f, isFinal = false))
        assertTrue(defaultPolicy.shouldPresent("临时结果", 0.60f, isFinal = false))
    }
}
