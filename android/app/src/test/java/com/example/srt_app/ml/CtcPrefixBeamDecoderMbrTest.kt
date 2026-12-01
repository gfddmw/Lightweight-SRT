package com.example.srt_app.ml

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class CtcPrefixBeamDecoderMbrTest {

    @Test
    fun `maxAlternatives returns up to 16 hypotheses while default remains 3`() {
        val steps = 4
        val classes = 10
        val blankId = 9
        val logits = FloatArray(steps * classes) { -4.0f }
        // Make tokens 1..5 competitive at every frame so >16 distinct prefixes survive
        for (t in 0 until steps) {
            logits[t * classes + blankId] = 2.1f
            logits[t * classes + 1] = 2.0f - 0.05f * t
            logits[t * classes + 2] = 1.9f
            logits[t * classes + 3] = 1.8f
            logits[t * classes + 4] = 1.7f
            logits[t * classes + 5] = 1.6f
        }

        val defaultDecoder = CtcPrefixBeamDecoder(
            CtcDecoderConfig(
                blankId = blankId,
                tokenMinId = 1,
                tokenMaxId = 8,
                temperature = 1.0f,
                blankBias = 0.0f,
                beamWidth = 16,
                tokenTopK = 6,
            )
        )
        val nbest16Decoder = CtcPrefixBeamDecoder(
            CtcDecoderConfig(
                blankId = blankId,
                tokenMinId = 1,
                tokenMaxId = 8,
                temperature = 1.0f,
                blankBias = 0.0f,
                beamWidth = 16,
                tokenTopK = 6,
                maxAlternatives = 16,
            )
        )

        val defaultRes = defaultDecoder.decode(logits, steps, classes)
        val nbest16Res = nbest16Decoder.decode(logits, steps, classes)

        assertEquals(3, defaultRes.alternatives.size)
        assertEquals(16, nbest16Res.alternatives.size)
        assertEquals(defaultRes.tokenIds, nbest16Res.tokenIds)
        assertEquals(1.0f, nbest16Res.alternatives.sumOf { it.relativeWeight.toDouble() }.toFloat(), 1e-5f)
    }

    @Test
    fun `positive wordBonus promotes longer hypothesis without corrupting acoustic logScore`() {
        // 2 frames, classes 0..3, blank = 3.
        // At t=0: blank(3)=2.2, tok(1)=2.0
        // At t=1: tok(2)=3.0, blank(3)=0.0
        // Prefix [2] (blank->2) has slightly higher acoustic score than [1, 2] (1->2),
        // so wordBonus=0 picks [2], whereas wordBonus=0.5 promotes [1, 2].
        val logits = floatArrayOf(
            -9f, 2.0f, -9f, 2.2f,
            -9f, -9f, 3.0f, 0.0f,
        )
        val baseCfg = CtcDecoderConfig(
            blankId = 3,
            tokenMinId = 1,
            tokenMaxId = 2,
            temperature = 1.0f,
            blankBias = 0.0f,
            beamWidth = 8,
            tokenTopK = 2,
            maxAlternatives = 8,
            wordBonus = 0.0f,
        )
        val bonusCfg = baseCfg.copy(wordBonus = 0.5f)

        val baseRes = CtcPrefixBeamDecoder(baseCfg).decode(logits, timeSteps = 2, classCount = 4)
        val bonusRes = CtcPrefixBeamDecoder(bonusCfg).decode(logits, timeSteps = 2, classCount = 4)

        assertEquals(listOf(2), baseRes.tokenIds)
        assertEquals(listOf(1, 2), bonusRes.tokenIds)

        // Pure acoustic logScore for [1, 2] must remain identical regardless of wordBonus
        val base12 = baseRes.alternatives.first { it.tokenIds == listOf(1, 2) }.logScore
        val bonus12 = bonusRes.alternatives.first { it.tokenIds == listOf(1, 2) }.logScore
        assertEquals(base12, bonus12, 1e-9)
    }

    @Test
    fun `packBatchInputs and sumSequenceLogProbs handle empty, single, and clipped sequences`() {
        val sequences = listOf(
            emptyList(),
            listOf(12),
            listOf(5, 19, 33),
            listOf(7, 8, 9, 10, 11),
        )
        val packed = GlossLmMbrRescorer.packBatchInputs(
            sequences = sequences,
            bosId = 64,
            eosId = 65,
            padId = 0,
            maxLen = 4, // clips 5-token sequence to maxLen - 1 = 3 body tokens
        )

        assertEquals(4, packed.batchSize)
        assertEquals(4, packed.seqLen)
        assertArrayEquals(intArrayOf(1, 2, 4, 4), packed.lengths)

        // Row 0 (empty): inp=[64, 0, 0, 0], tgt=[65, 0, 0, 0]
        assertArrayEquals(
            longArrayOf(
                64, 0, 0, 0,
                64, 12, 0, 0,
                64, 5, 19, 33,
                64, 7, 8, 9,
            ),
            packed.inputIds,
        )
        assertArrayEquals(
            longArrayOf(
                65, 0, 0, 0,
                12, 65, 0, 0,
                5, 19, 33, 65,
                7, 8, 9, 65,
            ),
            packed.targetIds,
        )

        val totalVocab = 66
        val fakeLogProbs = FloatArray(packed.batchSize * packed.seqLen * totalVocab) { idx ->
            val v = idx % totalVocab
            val pos = (idx / totalVocab) % packed.seqLen
            val b = idx / (totalVocab * packed.seqLen)
            -(0.1f * (b + 1) + 0.05f * pos + 0.01f * v)
        }
        val got = GlossLmMbrRescorer.sumSequenceLogProbs(fakeLogProbs, totalVocab, packed)

        // Manual check for row 0 (empty -> only pos 0, target 65) and row 1 ([12] -> pos 0 tgt 12 + pos 1 tgt 65)
        val expectedRow0 = fakeLogProbs[0 * totalVocab + 65].toDouble()
        val expectedRow1 =
            fakeLogProbs[(1 * 4 + 0) * totalVocab + 12].toDouble() +
                fakeLogProbs[(1 * 4 + 1) * totalVocab + 65].toDouble()
        assertEquals(expectedRow0, got[0], 1e-6)
        assertEquals(expectedRow1, got[1], 1e-6)
    }

    @Test
    fun `rescoreNbestMbr selects consensus hypothesis and breaks ties by higher MAP score`() {
        // Candidate 0 has the single highest MAP score (-1.80),
        // but Candidates 1, 2, 3 form a tight consensus cluster around [10, 20, 30]
        // whose combined posterior probability outweighs Candidate 0 ([99, 88, 77]).
        val alternatives = listOf(
            CtcDecodeAlternative(tokenIds = listOf(99, 88, 77), logScore = -1.80, relativeWeight = 0.4f),
            CtcDecodeAlternative(tokenIds = listOf(10, 20, 30), logScore = -2.05, relativeWeight = 0.25f),
            CtcDecodeAlternative(tokenIds = listOf(10, 20, 31), logScore = -2.15, relativeWeight = 0.20f),
            CtcDecodeAlternative(tokenIds = listOf(10, 22, 30), logScore = -2.25, relativeWeight = 0.15f),
        )
        val lmScores = doubleArrayOf(0.0, 0.0, 0.0, 0.0)

        // MAP (posteriorScale = 0.0) picks candidate 0 ([99, 88, 77])
        val mapWinner = GlossLmMbrRescorer.rescoreNbestMap(
            alternatives = alternatives,
            lmScores = lmScores,
            lmWeight = 0.2,
            wordBonus = 0.0,
        )
        assertEquals(listOf(99, 88, 77), mapWinner)

        // MBR with posteriorScale = 0.0 reduces exactly to MAP
        val mbrZeroScale = GlossLmMbrRescorer.rescoreNbestMbr(
            alternatives = alternatives,
            lmScores = lmScores,
            lmWeight = 0.2,
            wordBonus = 0.0,
            posteriorScale = 0.0,
        )
        assertEquals(mapWinner, mbrZeroScale)

        // MBR with posteriorScale = 1.0 picks consensus hub [10, 20, 30] (distance 1 to #2 and #3 vs 3 to #0)
        val mbrWinner = GlossLmMbrRescorer.rescoreNbestMbr(
            alternatives = alternatives,
            lmScores = lmScores,
            lmWeight = 0.2,
            wordBonus = 0.0,
            posteriorScale = 1.0,
        )
        assertEquals(listOf(10, 20, 30), mbrWinner)

        // Tie-break check: two symmetric 2-candidate options with identical expected risk -> higher MAP wins
        val tieAlts = listOf(
            CtcDecodeAlternative(tokenIds = listOf(4, 5), logScore = -3.0, relativeWeight = 0.5f),
            CtcDecodeAlternative(tokenIds = listOf(4, 6), logScore = -2.0, relativeWeight = 0.5f),
        )
        // Make combined scores nearly equal? Wait: if scores are equal (-2.5 vs -2.5), candidate 0 wins;
        // if 3 symmetric pairwise-equidistant candidates have equal risk via LM offset, higher MAP wins:
        val equalRiskAlts = listOf(
            CtcDecodeAlternative(tokenIds = listOf(4, 5), logScore = -2.0, relativeWeight = 0.5f),
            CtcDecodeAlternative(tokenIds = listOf(4, 6), logScore = -2.0, relativeWeight = 0.5f),
        )
        // With lmScores = [0.0, 1e-14], risk[0] = p1 * 1, risk[1] = p0 * 1, |risk0 - risk1| < 1e-12,
        // and scores[1] > scores[0] so candidate 1 wins tie-break, matching Python `neural_gloss_lm.py`!
        val tieBreakWinner = GlossLmMbrRescorer.rescoreNbestMbr(
            alternatives = equalRiskAlts,
            lmScores = doubleArrayOf(0.0, 1e-13),
            lmWeight = 1.0,
            wordBonus = 0.0,
            posteriorScale = 0.5,
        )
        assertEquals(listOf(4, 6), tieBreakWinner)
        assertTrue(abs(GlossLmMbrRescorer.levenshteinDistance(listOf(1, 2, 3), listOf(1, 4, 3, 5)) - 2) == 0)
    }

    @Test
    fun `matchesPythonNeuralGlossLmReferenceOnNbest16`() {
        val alternatives = listOf(
            CtcDecodeAlternative(listOf(18, 18), -1.50, 0.1f),
            CtcDecodeAlternative(listOf(18, 18), -1.67, 0.1f),
            CtcDecodeAlternative(listOf(12), -1.84, 0.1f),
            CtcDecodeAlternative(listOf(18, 25), -2.01, 0.1f),
            CtcDecodeAlternative(listOf(44), -2.18, 0.1f),
            CtcDecodeAlternative(listOf(77, 12), -2.35, 0.1f),
            CtcDecodeAlternative(listOf(18, 77, 77), -2.52, 0.1f),
            CtcDecodeAlternative(listOf(25, 77, 77, 25, 44), -2.69, 0.1f),
            CtcDecodeAlternative(listOf(77, 77, 77, 12), -2.86, 0.1f),
            CtcDecodeAlternative(listOf(25, 77, 44, 12, 25), -3.03, 0.1f),
            CtcDecodeAlternative(listOf(18, 44, 12), -3.20, 0.1f),
            CtcDecodeAlternative(listOf(77, 25, 18, 25), -3.37, 0.1f),
            CtcDecodeAlternative(listOf(12, 18, 77, 44), -3.54, 0.1f),
            CtcDecodeAlternative(listOf(44, 18, 18), -3.71, 0.1f),
            CtcDecodeAlternative(listOf(18, 25, 44, 44, 18), -3.88, 0.1f),
            CtcDecodeAlternative(emptyList(), -4.05, 0.1f),
        )
        val lmScores = doubleArrayOf(
            -4.20, -6.65, -9.10, -5.95, -8.40, -5.25, -7.70, -4.55,
            -7.00, -9.45, -6.30, -8.75, -5.60, -8.05, -4.90, -7.35,
        )
        val dist = GlossLmMbrRescorer.precomputeNbestEditDistances(alternatives)

        assertEquals(
            listOf(18, 18),
            GlossLmMbrRescorer.rescoreNbestMap(alternatives, lmScores, lmWeight = 0.2, wordBonus = 0.3),
        )
        assertEquals(
            listOf(18, 25),
            GlossLmMbrRescorer.rescoreNbestMbr(
                alternatives,
                lmScores,
                dist,
                lmWeight = 0.2,
                wordBonus = 0.3,
                posteriorScale = 0.5,
            ),
        )
        assertEquals(
            listOf(18, 18),
            GlossLmMbrRescorer.rescoreNbestMbr(
                alternatives,
                lmScores,
                dist,
                lmWeight = 0.2,
                wordBonus = 0.3,
                posteriorScale = 1.0,
            ),
        )
    }
}
