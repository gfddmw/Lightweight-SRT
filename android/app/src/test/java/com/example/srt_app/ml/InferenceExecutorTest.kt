package com.example.srt_app.ml

import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class InferenceExecutorTest {
    @Test
    fun `inference work stays on one dedicated thread`() = runBlocking {
        val executor = InferenceExecutor("SRT-Test-Inference")
        try {
            val threadNames = (1..4).map {
                async { executor.execute { Thread.currentThread().name } }
            }.awaitAll()

            val workerNames = threadNames.map { it.substringBefore(" @coroutine#") }
            assertEquals(workerNames.toString(), 1, workerNames.toSet().size)
            assertTrue(workerNames.toSet().single().startsWith("SRT-Test-Inference"))
        } finally {
            executor.close()
        }
    }

    @Test
    fun `close cleanup runs after active inference on its worker thread`() = runBlocking {
        val executor = InferenceExecutor("SRT-Test-Inference")
        val workStarted = CountDownLatch(1)
        val releaseWork = CountDownLatch(1)
        val cleanupFinished = CountDownLatch(1)
        val events = mutableListOf<String>()

        val work = async(Dispatchers.Default) {
            executor.execute {
                workStarted.countDown()
                releaseWork.await(5, TimeUnit.SECONDS)
                synchronized(events) { events += "work" }
            }
        }
        assertTrue(workStarted.await(5, TimeUnit.SECONDS))

        executor.close {
            synchronized(events) {
                events += "cleanup:${Thread.currentThread().name}"
            }
            cleanupFinished.countDown()
        }
        releaseWork.countDown()
        work.await()

        assertTrue(cleanupFinished.await(5, TimeUnit.SECONDS))
        assertEquals(listOf("work", "cleanup:SRT-Test-Inference-1"), events)
    }

    @Test
    fun `execute after close is rejected deterministically`() = runBlocking {
        val executor = InferenceExecutor("SRT-Test-Inference")
        executor.close()

        val failure = runCatching { executor.execute { "unexpected" } }.exceptionOrNull()

        assertTrue(failure is IllegalStateException)
    }
}
