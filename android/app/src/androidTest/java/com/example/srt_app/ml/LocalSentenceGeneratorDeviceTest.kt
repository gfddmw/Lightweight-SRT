package com.example.srt_app.ml

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.gson.JsonParser
import com.google.gson.JsonObject
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.fail
import org.junit.Test
import org.junit.runner.RunWith
import org.pytorch.IValue
import org.pytorch.LiteModuleLoader
import org.pytorch.Tensor
import java.io.File

/** Exercises the real packaged native Lite model, codec and hash validation on a device. */
@RunWith(AndroidJUnit4::class)
class LocalSentenceGeneratorDeviceTest {
    @Test
    fun packagedModelMatchesTrainingRuntimeFixtures() = runBlocking {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val target = instrumentation.targetContext
        val vocabulary = target.assets.open(LocalSentenceGenerator.VOCAB_ASSET).bufferedReader().use {
            JsonParser.parseReader(it).asJsonObject
        }
        val isT5 = vocabulary["source_mode"].asString == "wordpiece_t5"
        val codec = if (isT5) null else LocalSentenceVocabulary(
            vocabulary["source_tokens"].asJsonArray.map { it.asString },
            vocabulary["target_tokens"].asJsonArray.map { it.asString },
            vocabulary["max_source_tokens"].asInt, vocabulary["source_mode"].asString,
        )
        val tokenizer = if (isT5) ChineseT5Tokenizer(vocabulary["tokens"].asJsonArray.map { it.asString },
            vocabulary["max_source_tokens"].asInt, sourceFormat = vocabulary["source_format"]?.asString ?: "boundaries") else null
        val parity = instrumentation.context.assets.open("runtime-parity-fixtures.json").bufferedReader().use {
            JsonParser.parseReader(it).asJsonObject
        }
        val manifest = target.assets.open(LocalSentenceGenerator.MANIFEST_ASSET).bufferedReader().use {
            JsonParser.parseReader(it).asJsonObject
        }
        assertEquals(manifest["checkpoint_sha256"].asString, parity["checkpoint_sha256"].asString)
        val fixtures = parity["records"].asJsonArray
        fun recognition(fixture: JsonObject) = SentenceRecognition(
            fixture["gloss"].asString,
            alternatives = fixture.getAsJsonArray("candidates")?.map {
                RecognitionAlternative(it.asJsonObject["gloss"].asString, it.asJsonObject["relative_weight"].asFloat)
            }.orEmpty(),
        )
        val modelFile = File(target.cacheDir, "sentence-native-parity.ptl")
        target.assets.open(LocalSentenceGenerator.MODEL_ASSET).use { input ->
            modelFile.outputStream().use { input.copyTo(it) }
        }
        val native = LiteModuleLoader.load(modelFile.absolutePath)
        try {
            for (value in fixtures) {
                val fixture = value.asJsonObject
                val evidence = recognition(fixture)
                val modelEvidence = if (manifest["use_recognition_alternatives"]?.asBoolean != false) evidence
                    else evidence.copy(alternatives = emptyList())
                val ids = tokenizer?.encode(modelEvidence) ?: codec!!.encode(evidence.gloss)
                assertArrayEquals(fixture["source_ids"].asJsonArray.map { it.asLong }.toLongArray(), ids)
                val result = native.forward(IValue.from(Tensor.fromBlob(ids, longArrayOf(1, ids.size.toLong()))))
                    .toTensor().dataAsLongArray
                assertArrayEquals(fixture["expected_ids"].asJsonArray.map { it.asLong }.toLongArray(), result)
            }
        } finally {
            native.destroy()
            modelFile.delete()
        }
        val generator = LocalSentenceGenerator(target)
        try {
            for (value in fixtures) {
                val fixture = value.asJsonObject
                val evidence = recognition(fixture)
                val text = fixture["expected_text"].asString
                val marked = fixture["expected_guard_failure"]?.takeUnless { it.isJsonNull }?.asString
                val guard = CriticalSentenceGuard.validate(evidence.gloss, text, evidence.alternatives.map { it.gloss to it.relativeWeight })
                if (isT5 && text.isNotBlank() && (marked == null || marked in listOf("AmbiguousRecognition", "ChangedCriticalMeaning"))) {
                    assertEquals("Python/Kotlin guard parity: ${fixture["sample_id"].asString}", marked, guard?.name)
                }
                val failure = when {
                    marked == "AmbiguousRecognition" || (!isT5 && marked == null && guard == CriticalGuardFailure.AmbiguousRecognition) -> SentenceFailure.AmbiguousRecognition
                    marked == "ChangedCriticalMeaning" || (!isT5 && marked == null && guard == CriticalGuardFailure.ChangedCriticalMeaning) -> SentenceFailure.UnsafeTranslation
                    marked != null || text.isBlank() -> SentenceFailure.LocalGenerationError
                    else -> null
                }
                if (failure == null) {
                    assertEquals(fixture["sample_id"].asString, fixture["expected_text"].asString,
                        generator.generate(evidence, emptyList()))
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
