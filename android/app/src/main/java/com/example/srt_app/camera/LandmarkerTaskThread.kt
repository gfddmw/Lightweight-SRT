package com.example.srt_app.camera

import java.util.concurrent.Callable
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/** Owns every lifecycle call for MediaPipe GPU tasks on one dedicated thread. */
internal class LandmarkerTaskThread(
    name: String = "srt-landmarker",
) : Executor {
    @Volatile
    private var ownerThread: Thread? = null

    private val executor = Executors.newSingleThreadExecutor { command ->
        Thread(command, name).also { ownerThread = it }
    }

    override fun execute(command: Runnable) {
        executor.execute(command)
    }

    fun <T> call(block: () -> T): T {
        if (Thread.currentThread() === ownerThread) return block()
        return executor.submit(Callable { block() }).get()
    }

    fun closeWith(block: () -> Unit) {
        try {
            call(block)
        } finally {
            executor.shutdown()
            executor.awaitTermination(SHUTDOWN_TIMEOUT_SECONDS, TimeUnit.SECONDS)
        }
    }

    private companion object {
        const val SHUTDOWN_TIMEOUT_SECONDS = 5L
    }
}
