package com.example.srt_app.ml

import java.io.Closeable
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext

/** Keeps native model work off the shared coroutine pool used by camera and UI tasks. */
internal class InferenceExecutor(
    threadNamePrefix: String = "SRT-Inference",
) : Closeable {
    private val closed = AtomicBoolean(false)
    private val threadIndex = AtomicInteger(0)
    private val executor = Executors.newSingleThreadExecutor { work ->
        Thread(work, "$threadNamePrefix-${threadIndex.incrementAndGet()}").apply {
            isDaemon = true
        }
    }
    private val dispatcher = executor.asCoroutineDispatcher()

    suspend fun <T> execute(block: () -> T): T {
        check(!closed.get()) { "Inference executor is closed" }
        return withContext(dispatcher) { block() }
    }

    fun close(cleanup: () -> Unit) {
        if (closed.compareAndSet(false, true)) {
            executor.execute(cleanup)
            dispatcher.close()
        }
    }

    override fun close() = close {}
}
