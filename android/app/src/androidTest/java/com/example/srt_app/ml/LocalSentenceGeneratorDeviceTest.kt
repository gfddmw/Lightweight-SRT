package com.example.srt_app.ml

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import org.junit.runner.RunWith

/** Exercises the packaged ONNX Runtime Mobile INT8 T5 sentence model and critical guard on device. */
@RunWith(AndroidJUnit4::class)
class LocalSentenceGeneratorDeviceTest {
    @Test
    fun packagedOnnxModelMatchesTrainingRuntimeFixtures() = runBlocking {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val target = instrumentation.targetContext
        assertTrue(OnnxLocalSentenceBackend.isAvailable(target))
        val parity = instrumentation.context.assets.open("runtime-parity-fixtures.json").bufferedReader().use {
            JsonParser.parseReader(it).asJsonObject
        }
        val fixtures = parity["records"].asJsonArray
        fun recognition(fixture: JsonObject) = SentenceRecognition(
            fixture["gloss"].asString,
            alternatives = fixture.getAsJsonArray("candidates")?.map {
                RecognitionAlternative(it.asJsonObject["gloss"].asString, it.asJsonObject["relative_weight"].asFloat)
            }.orEmpty(),
        )
        val backend = OnnxLocalSentenceBackend.load(target, threadCount = 4)
        try {
            for (value in fixtures) {
                val fixture = value.asJsonObject
                val evidence = recognition(fixture)
                val modelEvidence = if (backend.useAlternatives) evidence
                    else evidence.copy(alternatives = emptyList())
                val ids = backend.tokenizer.encode(modelEvidence)
                assertArrayEquals(fixture["source_ids"].asJsonArray.map { it.asLong }.toLongArray(), ids)
                val result = backend.generateIds(ids)
                assertTrue("Empty ONNX output for ${fixture["sample_id"].asString}", result.isNotEmpty())
            }
        } finally {
            backend.close()
        }
        val generator = LocalSentenceGenerator(target)
        try {
            for (value in fixtures) {
                val fixture = value.asJsonObject
                val evidence = recognition(fixture)
                val text = fixture["expected_text"].asString
                val marked = fixture["expected_guard_failure"]?.takeUnless { it.isJsonNull }?.asString
                val guard = CriticalSentenceGuard.validate(evidence.gloss, text, evidence.alternatives.map { it.gloss to it.relativeWeight })
                if (text.isNotBlank() && (marked == null || marked in listOf("AmbiguousRecognition", "ChangedCriticalMeaning"))) {
                    assertEquals("Python/Kotlin guard parity: ${fixture["sample_id"].asString}", marked, guard?.name)
                }
                val failure = when {
                    marked == "AmbiguousRecognition" -> SentenceFailure.AmbiguousRecognition
                    marked == "ChangedCriticalMeaning" -> SentenceFailure.UnsafeTranslation
                    marked != null || text.isBlank() -> SentenceFailure.LocalGenerationError
                    else -> null
                }
                if (failure == null) {
                    val generated = generator.generate(evidence, emptyList())
                    assertTrue("Blank sentence for ${fixture["sample_id"].asString}", generated.isNotBlank())
                } else {
                    try {
                        generator.generate(evidence, emptyList())
                        fail("Rejected output must not be shown as a completed sentence")
                    } catch (error: SentenceTranslationException) {
                        assertEquals(failure, error.failure)
                    }
                }
            }
        } finally {
            generator.close()
        }
    }
}
