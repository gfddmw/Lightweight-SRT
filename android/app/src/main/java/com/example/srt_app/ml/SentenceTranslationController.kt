package com.example.srt_app.ml

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeout

enum class SentenceStatus { Queued, Translating, Complete, Failed }

data class SentenceEntry(
    val id: Long,
    val gloss: String,
    val status: SentenceStatus = SentenceStatus.Queued,
    val text: String = "",
    val failure: SentenceFailure? = null,
    val recognition: SentenceRecognition = SentenceRecognition(gloss),
)

/** Owned by the main thread; ordered entries remain in place when a failed request is retried. */
class SentenceTranslationController(
    private val scope: CoroutineScope,
    private val generator: SentenceGenerator,
    private val onSentence: (String) -> Unit = {},
    private val maxPending: Int = 16,
) {
    private val mutableState = MutableStateFlow<List<SentenceEntry>>(emptyList())
    val state: StateFlow<List<SentenceEntry>> = mutableState.asStateFlow()
    private var nextId = 0L
    private var generation = 0L
    private var worker: Job? = null

    fun submit(gloss: String): Boolean = submit(SentenceRecognition(gloss))

    fun submit(recognition: SentenceRecognition): Boolean {
        if (recognition.gloss.isBlank()) return false
        val evidence = recognition.copy(gloss = recognition.gloss.trim(), alternatives = recognition.alternatives.toList())
        val entry = SentenceEntry(id = ++nextId, gloss = evidence.gloss, recognition = evidence)
        val overloaded = state.value.count { it.status == SentenceStatus.Queued || it.status == SentenceStatus.Translating } >= maxPending
        mutableState.value = state.value + if (overloaded) entry.copy(
            status = SentenceStatus.Failed, failure = SentenceFailure.QueueFull,
        ) else entry
        startWorker()
        return !overloaded
    }

    /** Commit a pre-generated (speculatively prefetched) sentence directly without extra queuing latency. */
    fun submitCompleted(recognition: SentenceRecognition, text: String): Boolean {
        if (recognition.gloss.isBlank() || text.isBlank()) return false
        val evidence = recognition.copy(gloss = recognition.gloss.trim(), alternatives = recognition.alternatives.toList())
        val entry = SentenceEntry(
            id = ++nextId,
            gloss = evidence.gloss,
            status = SentenceStatus.Complete,
            text = text,
            recognition = evidence,
        )
        mutableState.value = state.value + entry
        onSentence(text)
        return true
    }

    /** Commit a known generation failure from speculative prefetch so the user can still see the gloss or retry. */
    fun submitFailed(recognition: SentenceRecognition, failure: SentenceFailure): Boolean {
        if (recognition.gloss.isBlank()) return false
        val evidence = recognition.copy(gloss = recognition.gloss.trim(), alternatives = recognition.alternatives.toList())
        val entry = SentenceEntry(
            id = ++nextId,
            gloss = evidence.gloss,
            status = SentenceStatus.Failed,
            failure = failure,
            recognition = evidence,
        )
        mutableState.value = state.value + entry
        return true
    }

    fun retryFailed() {
        var slots = maxPending - state.value.count { it.status == SentenceStatus.Queued || it.status == SentenceStatus.Translating }
        mutableState.value = state.value.map {
            if (it.status == SentenceStatus.Failed && slots-- > 0) it.copy(status = SentenceStatus.Queued, failure = null) else it
        }
        startWorker()
    }

    fun clear() {
        generation++
        worker?.cancel()
        worker = null
        mutableState.value = emptyList()
    }

    private fun replace(entry: SentenceEntry) {
        mutableState.value = state.value.map { if (it.id == entry.id) entry else it }
    }

    private fun startWorker() {
        if (worker?.isActive == true) return
        val currentGeneration = generation
        worker = scope.launch {
            while (currentGeneration == generation) {
                val entry = state.value.firstOrNull { it.status == SentenceStatus.Queued } ?: break
                replace(entry.copy(status = SentenceStatus.Translating))
                val previous = state.value.takeWhile { it.id != entry.id }
                    .filter { it.status == SentenceStatus.Complete }.takeLast(2).map { it.text }
                try {
                    val text = withTimeout(46_000) { generator.generate(entry.recognition, previous) }
                    if (currentGeneration != generation) break
                    replace(entry.copy(status = SentenceStatus.Complete, text = text))
                    onSentence(text)
                } catch (error: kotlinx.coroutines.TimeoutCancellationException) {
                    if (currentGeneration == generation) replace(entry.copy(status = SentenceStatus.Failed, failure = SentenceFailure.Timeout))
                } catch (error: CancellationException) {
                    throw error
                } catch (error: Exception) {
                    if (currentGeneration == generation) replace(entry.copy(
                        status = SentenceStatus.Failed,
                        failure = (error as? SentenceTranslationException)?.failure ?: SentenceFailure.Network,
                    ))
                }
            }
        }
    }
}
