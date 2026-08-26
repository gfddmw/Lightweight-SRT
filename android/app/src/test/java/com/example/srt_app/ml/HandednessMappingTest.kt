package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Test

class HandednessMappingTest {
    @Test
    fun `unmirrored inference keeps anatomical handedness used during training`() {
        assertEquals(SignerHand.LEFT, signerHand("Left", inputMirrored = false))
        assertEquals(SignerHand.RIGHT, signerHand("Right", inputMirrored = false))
    }

    @Test
    fun `mirrored inference swaps handedness back to signer anatomy`() {
        assertEquals(SignerHand.RIGHT, signerHand("Left", inputMirrored = true))
        assertEquals(SignerHand.LEFT, signerHand("Right", inputMirrored = true))
    }
}
