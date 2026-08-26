package com.example.srt_app.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CtcPrefixBeamDecoderTest {
    private val decoder = CtcPrefixBeamDecoder(
        CtcDecoderConfig(
            blankId = 5,
            tokenMinId = 1,
            tokenMaxId = 4,
            temperature = 1.0f,
            blankBias = 0.0f,
            beamWidth = 4,
            tokenTopK = 4,
        )
    )

    @Test
    fun `repeated tokens separated by blank decode twice`() {
        val result = decoder.decode(dominantLogits(6, 2, 5, 2), timeSteps = 3, classCount = 6)

        assertEquals(listOf(2, 2), result.tokenIds)
        assertTrue(result.confidence in 0.0f..1.0f)
    }

    @Test
    fun `repeated tokens without blank collapse once`() {
        val result = decoder.decode(dominantLogits(6, 3, 3, 3), timeSteps = 3, classCount = 6)

        assertEquals(listOf(3), result.tokenIds)
    }

    @Test
    fun `ids outside the configured gloss range are ignored`() {
        val result = decoder.decode(dominantLogits(6, 0, 4, 5), timeSteps = 3, classCount = 6)

        assertEquals(listOf(4), result.tokenIds)
    }

    private fun dominantLogits(classCount: Int, vararg ids: Int): FloatArray {
        return FloatArray(ids.size * classCount) { index ->
            val time = index / classCount
            val token = index % classCount
            if (token == ids[time]) 8.0f else -8.0f
        }
    }
}
