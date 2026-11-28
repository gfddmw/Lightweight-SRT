package com.example.srt_app.ml

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

/** ViewModel-owned FIFO for finalized native work. An old native call may finish after clear. */
class FinalRecognitionResultQueue<T>(
    private val scope: CoroutineScope,
    private val recognize: suspend (FloatArray) -> T,
    private val onResult: (T) -> Unit,
    private val onFailure: (Exception) -> Unit = {},
) {
    private data class Work(val generation: Long, val input: FloatArray)
    private val pending = ArrayDeque<Work>()
    private var generation = 0L
    private var worker: Job? = null
    private val mutableProcessing = MutableStateFlow(false)
    val isProcessing = mutableProcessing.asStateFlow()

    fun submit(input: FloatArray) {
        pending.addLast(Work(generation, input))
        mutableProcessing.value = true
        if (worker?.isActive == true) return
        worker = scope.launch {
            while (true) {
                val work = pending.removeFirstOrNull() ?: break
                try {
                    val result = recognize(work.input)
                    if (work.generation == generation) onResult(result)
                } catch (error: CancellationException) {
                    throw error
                } catch (error: Exception) {
                    if (work.generation == generation) onFailure(error)
                }
                mutableProcessing.value = pending.isNotEmpty()
            }
        }
    }

    fun clear() {
        generation++
        pending.clear()
        mutableProcessing.value = false
    }
}

/** Compatibility adapter for existing string-only recognition consumers. */
class FinalRecognitionQueue(
    scope: CoroutineScope,
    recognize: suspend (FloatArray) -> String,
    onResult: (String) -> Unit,
) {
    private val queue = FinalRecognitionResultQueue(scope, recognize, onResult, onFailure = { onResult("") })
    val isProcessing = queue.isProcessing
    fun submit(input: FloatArray) = queue.submit(input)
    fun clear() = queue.clear()
}
