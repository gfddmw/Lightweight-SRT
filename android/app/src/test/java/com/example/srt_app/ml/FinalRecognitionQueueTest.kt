package com.example.srt_app.ml

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.yield
import org.junit.Assert.*
import org.junit.Test

class FinalRecognitionQueueTest {
    @Test fun `structured results retain evidence and recover after recognizer failure`() = runBlocking {
        val scope = CoroutineScope(coroutineContext + SupervisorJob())
        val evidence = SentenceRecognition("我 4 岁", 0.7f, listOf(
            RecognitionAlternative("我 4 岁", 0.6f, -1.0),
            RecognitionAlternative("我 5 岁", 0.4f, -1.4),
        ))
        val results = mutableListOf<SentenceRecognition>()
        var failures = 0
        val queue = FinalRecognitionResultQueue(scope, recognize = {
            if (it[0] == 1f) error("recognizer failure")
            LightweightTranslator.TranslationResult(evidence.gloss, evidence.confidence!!,
                logits = floatArrayOf(1f, 2f), alternatives = evidence.alternatives)
        }, onResult = { results += it.toSentenceRecognition() }, onFailure = { failures++ })
        queue.submit(floatArrayOf(1f))
        queue.submit(floatArrayOf(2f))
        withTimeout(2000) { while (queue.isProcessing.value) yield() }
        assertEquals(1, failures)
        assertEquals(listOf(evidence), results)
        scope.cancel()
    }

    @Test fun `structured queue clear suppresses stale result and stale failure`() = runBlocking {
        val scope = CoroutineScope(coroutineContext + SupervisorJob())
        val started = CompletableDeferred<Unit>()
        val release = CompletableDeferred<Unit>()
        val results = mutableListOf<SentenceRecognition>()
        var failures = 0
        val queue = FinalRecognitionResultQueue(scope, recognize = {
            if (it[0] == 1f) { started.complete(Unit); release.await(); error("old failure") }
            SentenceRecognition("新句")
        }, onResult = { results += it }, onFailure = { failures++ })
        queue.submit(floatArrayOf(1f))
        queue.submit(floatArrayOf(2f))
        started.await()
        queue.clear()
        assertFalse(queue.isProcessing.value)
        queue.submit(floatArrayOf(3f))
        release.complete(Unit)
        withTimeout(2000) { while (queue.isProcessing.value) yield() }
        assertEquals(listOf(SentenceRecognition("新句")), results)
        assertEquals(0, failures)
        scope.cancel()
    }
    @Test fun `final inputs remain owned by the retained queue until decoded in order`() = runBlocking {
        val scope = CoroutineScope(coroutineContext + SupervisorJob())
        val release = CompletableDeferred<Unit>()
        val results = mutableListOf<String>()
        val queue = FinalRecognitionQueue(scope, recognize = {
            release.await()
            "句${it[0].toInt()}"
        }, onResult = { results += it })
        queue.submit(floatArrayOf(1f))
        queue.submit(floatArrayOf(2f))
        yield()
        // A newly attached activity observes the same owner and processing state.
        assertTrue(queue.isProcessing.value)
        assertTrue(results.isEmpty())
        release.complete(Unit)
        withTimeout(2000) { while (queue.isProcessing.value) yield() }
        assertEquals(listOf("句1", "句2"), results)
        scope.cancel()
    }

    @Test fun `clear isolates uncancellable native work and retains only new conversation inputs`() = runBlocking {
        val scope = CoroutineScope(coroutineContext + SupervisorJob())
        val started = CompletableDeferred<Unit>()
        val release = CompletableDeferred<Unit>()
        val results = mutableListOf<String>()
        val queue = FinalRecognitionQueue(scope, recognize = {
            if (it[0] == 1f) { started.complete(Unit); release.await() }
            "句${it[0].toInt()}"
        }, onResult = { results += it })
        queue.submit(floatArrayOf(1f))
        queue.submit(floatArrayOf(2f))
        started.await()
        queue.clear()
        assertFalse(queue.isProcessing.value)
        queue.submit(floatArrayOf(3f))
        release.complete(Unit)
        withTimeout(2000) { while (queue.isProcessing.value) yield() }
        assertEquals(listOf("句3"), results)
        scope.cancel()
    }

    @Test fun `a recognizer error does not discard later final utterances`() = runBlocking {
        val scope = CoroutineScope(coroutineContext + SupervisorJob())
        val results = mutableListOf<String>()
        val queue = FinalRecognitionQueue(scope, recognize = {
            if (it[0] == 1f) error("recognizer failure")
            "你好"
        }, onResult = { results += it })
        queue.submit(floatArrayOf(1f))
        queue.submit(floatArrayOf(2f))
        withTimeout(2000) { while (queue.isProcessing.value) yield() }
        assertEquals(listOf("", "你好"), results)
        scope.cancel()
    }
}
