package com.example.srt_app.ml

import com.google.gson.JsonParser
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class ChineseT5TokenizerTest {
    private val fixture = javaClass.getResourceAsStream("/chinese-t5-tokenizer-fixtures.json")!!
        .bufferedReader().use { JsonParser.parseReader(it).asJsonObject }
    private val tokens = fixture.getAsJsonArray("tokens").map { it.asString }

    @Test fun plainSourceMatchesPythonWordPieceWithoutBoundaryMarkers() {
        val tokenizer = ChineseT5Tokenizer(tokens, 256, sourceFormat = "plain")
        assertArrayEquals(longArrayOf(101, 2797, 6427, 6406, 3152, 8038, 2769, 1343, 102),
            tokenizer.encode(SentenceRecognition("我 去")))
        assertArrayEquals(longArrayOf(101, 2797, 6427, 6406, 3152, 8038, 2769, 1343, 2, 872, 1343, 3, 102),
            tokenizer.encode(SentenceRecognition("我 去", alternatives = listOf(
                RecognitionAlternative("我 去", .8f), RecognitionAlternative("你 去", .2f)))))
        assertThrows(IllegalArgumentException::class.java) { ChineseT5Tokenizer(tokens, sourceFormat = "unknown") }
    }

    @Test fun sourceMatchesPretrainedPythonGoldenFixtures() {
        fixture.getAsJsonArray("records").forEachIndexed { index, item ->
            val row = item.asJsonObject
            val recognition = SentenceRecognition(row["gloss"].asString, alternatives =
                row.getAsJsonArray("candidates").map {
                    val candidate = it.asJsonObject
                    RecognitionAlternative(candidate["gloss"].asString, candidate["relative_weight"].asFloat)
                })
            val tokenizer = ChineseT5Tokenizer(tokens, row["max_source_tokens"].asInt)
            if (row["expect_error"]?.asBoolean == true) {
                assertThrows("record $index", IllegalArgumentException::class.java) { tokenizer.encode(recognition) }
            } else {
                assertArrayEquals("record $index", row.getAsJsonArray("source_ids").map { it.asLong }.toLongArray(), tokenizer.encode(recognition))
            }
        }
    }

    @Test fun decoderMatchesPretrainedPythonGoldenFixtures() {
        val tokenizer = ChineseT5Tokenizer(tokens)
        fixture.getAsJsonArray("decoding").forEach { item ->
            val row = item.asJsonObject
            val ids = row.getAsJsonArray("ids").map { it.asLong }.toLongArray()
            if (row["expect_error"]?.asBoolean == true) {
                assertThrows(IllegalArgumentException::class.java) { tokenizer.decode(ids) }
            } else {
                assertEquals(row["text"].asString, tokenizer.decode(ids))
            }
        }
    }

    @Test fun optionalCandidatesAreDeduplicatedAndCappedWithExactConfidenceClasses() {
        val tokenizer = ChineseT5Tokenizer(tokens)
        val base = longArrayOf(101, 2797, 6427, 6406, 3152, 8038, 2769, 1, 1343)
        for ((weight, marker) in listOf(.7f to 3L, .45f to 4L, .449f to 5L)) {
            val candidates = listOf(
                RecognitionAlternative("  我\t去 ", weight),
                RecognitionAlternative("你 去", .1f), RecognitionAlternative(" 你  去 ", .1f),
                RecognitionAlternative(" ", .1f), RecognitionAlternative("他 去", .1f),
                RecognitionAlternative("明天 去", .1f),
            )
            assertArrayEquals(base + longArrayOf(2, 872, 1, 1343, 2, 800, 1, 1343, marker, 102),
                tokenizer.encode(SentenceRecognition("我 去", alternatives = candidates)))
        }
    }

    @Test fun droppingKeepsWholePrimaryAndCanRemoveConfidenceToFit() {
        val candidates = listOf(RecognitionAlternative("我 去", .8f), RecognitionAlternative("你 去", .2f))
        assertArrayEquals(longArrayOf(101, 2797, 6427, 6406, 3152, 8038, 2769, 1, 1343, 102),
            ChineseT5Tokenizer(tokens, 10).encode(SentenceRecognition("我 去", alternatives = candidates)))
    }

    @Test fun basicTokenizerCleansControlsAndSeparatesSupplementaryChineseCodePoints() {
        val tokenizer = ChineseT5Tokenizer(tokens)
        assertArrayEquals(longArrayOf(101, 2797, 6427, 6406, 3152, 8038, 2769, 1, 100, 872, 1, 1343, 102),
            tokenizer.encode(SentenceRecognition("我\u0085\uD840\uDC00你\u200B\u0000\uFFFD\t去")))
    }

    @Test fun wordPieceUsesLongestMatchAndCountsCodePointsRatherThanSurrogates() {
        val vocabulary = tokens + listOf("😀", "##😀", "Café", "John", "abcd", "abc", "##de", "##ef")
        val tokenizer = ChineseT5Tokenizer(vocabulary)
        fun source(vararg body: Long) = longArrayOf(101, 2797, 6427, 6406, 3152, 8038) + body + longArrayOf(102)
        val start = tokens.size.toLong()
        assertArrayEquals(source(start + 2, 1, start + 3), tokenizer.encode(SentenceRecognition("Café John")))
        assertArrayEquals(source(start + 4, start + 7), tokenizer.encode(SentenceRecognition("abcdef")))
        assertArrayEquals(source(*(longArrayOf(start) + LongArray(99) { start + 1 })),
            tokenizer.encode(SentenceRecognition("😀".repeat(100))))
        assertArrayEquals(source(100), tokenizer.encode(SentenceRecognition("😀".repeat(101))))
    }

    @Test fun decodeRequiresEosAndRejectsUnknownAndReservedTokensBeforeIt() {
        val tokenizer = ChineseT5Tokenizer(tokens)
        for (bad in listOf(-1L, tokens.size.toLong(), Long.MAX_VALUE, 0L, 1L, 6L, 99L, 100L, 101L, 103L, tokens.indexOf("extra0").toLong())) {
            assertThrows("token $bad", IllegalArgumentException::class.java) { tokenizer.decode(longArrayOf(2769, bad, 102)) }
        }
        assertThrows(IllegalArgumentException::class.java) { tokenizer.decode(longArrayOf()) }
        assertThrows(IllegalArgumentException::class.java) { tokenizer.decode(longArrayOf(2769)) }
        assertEquals("我", tokenizer.decode(longArrayOf(2769, 102, 100, -1)))
        assertEquals("", tokenizer.decode(longArrayOf(102)))
        val pieces = ChineseT5Tokenizer(tokens + listOf("hello", "##world"))
        assertEquals("helloworld", pieces.decode(longArrayOf(tokens.size.toLong(), tokens.size + 1L, 102)))
    }
}
