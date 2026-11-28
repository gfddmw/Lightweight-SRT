package com.example.srt_app.ml

import com.google.gson.JsonParser
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.yield
import org.junit.Assert.*
import org.junit.Test

class SentenceTranslationTest {
    @Test fun `evidence reaches generator and survives guarded failure retry without announcement`() = runBlocking {
        val scope = CoroutineScope(coroutineContext + SupervisorJob())
        val evidence = SentenceRecognition("我 4 岁", 0.7f, listOf(
            RecognitionAlternative("我 4 岁", 0.6f, -1.0),
            RecognitionAlternative("我 5 岁", 0.4f, -1.4),
        ))
        val calls = mutableListOf<SentenceRecognition>()
        val announcements = mutableListOf<String>()
        var failure: SentenceFailure? = SentenceFailure.AmbiguousRecognition
        val controller = SentenceTranslationController(scope, object : SentenceGenerator {
            override suspend fun generate(gloss: String, previousSentences: List<String>): String =
                error("Evidence was lost")
            override suspend fun generate(recognition: SentenceRecognition, previousSentences: List<String>): String {
                calls += recognition
                failure?.let { throw SentenceTranslationException(it) }
                return "我四岁。"
            }
        }, onSentence = { announcements += it })
        controller.submit(evidence)
        withTimeout(2000) { while (controller.state.value.first().status != SentenceStatus.Failed) yield() }
        assertEquals(SentenceFailure.AmbiguousRecognition, controller.state.value.first().failure)
        assertEquals("", controller.state.value.first().text)
        assertTrue(announcements.isEmpty())
        failure = SentenceFailure.UnsafeTranslation
        controller.retryFailed()
        withTimeout(2000) { while (calls.size < 2 || controller.state.value.first().status != SentenceStatus.Failed) yield() }
        assertEquals(SentenceFailure.UnsafeTranslation, controller.state.value.first().failure)
        assertTrue(announcements.isEmpty())
        failure = null
        controller.retryFailed()
        withTimeout(2000) { while (controller.state.value.first().status != SentenceStatus.Complete) yield() }
        assertEquals(listOf(evidence, evidence, evidence), calls)
        assertEquals(evidence, controller.state.value.first().recognition)
        assertEquals(listOf("我四岁。"), announcements)
        scope.cancel()
    }

    @Test fun `evidence overload remains compatible with string generator lambdas`() = runBlocking {
        val generator = SentenceGenerator { gloss, previous -> "$gloss:${previous.single()}" }
        assertEquals("你好:前句", generator.generate(SentenceRecognition("你好"), listOf("前句")))
    }

    @Test fun `translation result maps candidates to sentence evidence without logits`() {
        val alternatives = listOf(RecognitionAlternative("我 4 岁", 0.6f, -1.0),
            RecognitionAlternative("我 5 岁", 0.4f, -1.4))
        val result = LightweightTranslator.TranslationResult("我 4 岁", 0.7f,
            logits = floatArrayOf(100f), alternatives = alternatives)
        assertEquals(SentenceRecognition("我 4 岁", 0.7f, alternatives), result.toSentenceRecognition())
    }
    @Test fun `configuration requires HTTPS and never renders the key`() {
        val config = SentenceTranslationConfig(apiKey = "secret-key")
        assertNull(config.validationFailure())
        assertFalse(config.toString().contains("secret-key"))
        assertEquals(SentenceFailure.NotConfigured, config.copy(apiKey = "").validationFailure())
        assertEquals(SentenceFailure.InvalidConfiguration,
            config.copy(endpoint = "http://example.com/v1/chat/completions").validationFailure())
        assertEquals(SentenceFailure.InvalidConfiguration,
            config.copy(endpoint = "https://user:secret@example.com/v1").validationFailure())
    }

    @Test fun `gloss and limited context are data rather than system instructions`() {
        val body = JsonParser.parseString(SentenceTranslationProtocol.requestJson(
            "我 明天 学校 去", listOf("第一句。", "第二句。", "第三句。"),
            SentenceTranslationConfig(apiKey = "secret-key"),
        )).asJsonObject
        assertFalse(body.get("stream").asBoolean)
        assertEquals("qwen-plus", body.get("model").asString)
        val messages = body.getAsJsonArray("messages")
        assertEquals(2, messages.size())
        assertEquals("system", messages[0].asJsonObject.get("role").asString)
        val input = JsonParser.parseString(messages[1].asJsonObject.get("content").asString).asJsonObject
        assertEquals("我 明天 学校 去", input.get("gloss").asString)
        assertEquals(2, input.getAsJsonArray("previous_sentences").size())
        assertFalse(body.toString().contains("secret-key"))
    }

    @Test fun `only completed nonempty model content becomes a sentence`() {
        assertEquals("我明天去学校。", SentenceTranslationProtocol.parseResponse(
            """{"choices":[{"finish_reason":"stop","message":{"content":"我明天去学校。"}}]}"""))
        for (body in listOf(
            """{"choices":[{"finish_reason":"length","message":{"content":"我明天"}}]}""",
            """{"choices":[{"finish_reason":"stop","message":{"content":" "}}]}""",
            """{"choices":[{"finish_reason":"stop","message":{"content":"我 明天 学校 去"}}]}""",
            """{"choices":[]} """, "not json",
        )) {
            try { SentenceTranslationProtocol.parseResponse(body); fail("Expected invalid response") }
            catch (error: SentenceTranslationException) {
                assertEquals(SentenceFailure.InvalidResponse, error.failure)
            }
        }
    }

    @Test fun `consecutive finals generate in order with prior sentence context`() = runBlocking {
        val first = CompletableDeferred<String>()
        val calls = mutableListOf<Pair<String, List<String>>>()
        val scope = CoroutineScope(coroutineContext + SupervisorJob())
        val controller = SentenceTranslationController(scope, SentenceGenerator { gloss, context ->
            calls += gloss to context
            if (calls.size == 1) first.await() else "然后我回家。"
        })
        controller.submit("我 明天 学校 去")
        controller.submit("然后 我 回家")
        yield()
        assertEquals(1, calls.size)
        first.complete("我明天去学校。")
        withTimeout(2000) { while (controller.state.value.any { it.status != SentenceStatus.Complete }) yield() }
        assertEquals(listOf("我明天去学校。", "然后我回家。"), controller.state.value.map { it.text })
        assertEquals(listOf("我明天去学校。"), calls[1].second)
        scope.cancel()
    }

    @Test fun `failed utterance stays retryable and keeps its transcript position`() = runBlocking {
        var failFirst = true
        val scope = CoroutineScope(coroutineContext + SupervisorJob())
        val controller = SentenceTranslationController(scope, SentenceGenerator { gloss, _ ->
            if (gloss == "你好" && failFirst) throw SentenceTranslationException(SentenceFailure.Network)
            if (gloss == "你好") "你好。" else "谢谢。"
        })
        controller.submit("你好")
        controller.submit("谢谢")
        withTimeout(2000) { while (controller.state.value.last().status != SentenceStatus.Complete) yield() }
        assertEquals(SentenceStatus.Failed, controller.state.value.first().status)
        failFirst = false
        controller.retryFailed()
        withTimeout(2000) { while (controller.state.value.first().status != SentenceStatus.Complete) yield() }
        assertEquals(listOf("你好。", "谢谢。"), controller.state.value.map { it.text })
        scope.cancel()
    }

    @Test fun `clearing cancels old generation and repeated sentences remain separate`() = runBlocking {
        val started = CompletableDeferred<Unit>()
        val release = CompletableDeferred<Unit>()
        val scope = CoroutineScope(coroutineContext + SupervisorJob())
        val announcements = mutableListOf<String>()
        val controller = SentenceTranslationController(scope, SentenceGenerator { gloss, _ ->
            if (gloss == "旧句") { started.complete(Unit); release.await() }
            "你好。"
        }, onSentence = { announcements += it })
        controller.submit("旧句")
        started.await()
        controller.clear()
        controller.submit("你好")
        controller.submit("你好")
        release.complete(Unit)
        withTimeout(2000) { while (controller.state.value.count { it.status == SentenceStatus.Complete } != 2) yield() }
        assertEquals(2, controller.state.value.size)
        assertEquals(listOf("你好。", "你好。"), announcements)
        scope.cancel()
    }
}
