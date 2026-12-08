package com.example.srt_app.ui.viewmodel

import android.app.Application
import android.os.SystemClock
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.srt_app.ml.FinalRecognitionResultQueue
import com.example.srt_app.ml.LightweightTranslator
import com.example.srt_app.ml.LocalSentenceGenerator
import com.example.srt_app.ml.OnlineSentenceGenerator
import com.example.srt_app.ml.SentenceFailure
import com.example.srt_app.ml.SentenceGenerationMode
import com.example.srt_app.ml.SentenceGenerator
import com.example.srt_app.ml.SentenceRecognition
import com.example.srt_app.ml.SentenceStatus
import com.example.srt_app.ml.SentenceTranslationConfig
import com.example.srt_app.ml.SentenceTranslationController
import com.example.srt_app.ml.SentenceTranslationException
import com.example.srt_app.ml.StableTranslationPrefix
import com.example.srt_app.ui.PartnerReplyTurn
import com.example.srt_app.utils.SentenceTranslationSettings
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Job
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class SentenceTranslationViewModel(application: Application) : AndroidViewModel(application) {
    private val settings = SentenceTranslationSettings(application)
    private val mutableConfig = MutableStateFlow(settings.load())
    val config = mutableConfig.asStateFlow()
    private val mutableMode = MutableStateFlow(settings.loadMode())
    val mode = mutableMode.asStateFlow()
    private val localGenerator = LocalSentenceGenerator(application)
    private val onlineGenerator = OnlineSentenceGenerator(configuration = { mutableConfig.value })
    private val completedSentences = MutableSharedFlow<String>(extraBufferCapacity = 16)
    val announcements = completedSentences.asSharedFlow()
    val controller = SentenceTranslationController(
        viewModelScope,
        object : SentenceGenerator {
            override suspend fun generate(gloss: String, previousSentences: List<String>): String =
                generate(SentenceRecognition(gloss), previousSentences)

            override suspend fun generate(recognition: SentenceRecognition, previousSentences: List<String>): String =
                if (mutableMode.value == SentenceGenerationMode.Offline) localGenerator.generate(recognition, previousSentences)
                else onlineGenerator.generate(recognition.gloss, previousSentences)
        },
        onSentence = { completedSentences.tryEmit(it) },
    )
    private val recognizer = LightweightTranslator(application)
    private val mutableRecognitionFailed = MutableStateFlow(false)
    val recognitionFailed = mutableRecognitionFailed.asStateFlow()
    private val mutableLiveGloss = MutableStateFlow("")
    val liveGloss = mutableLiveGloss.asStateFlow()
    private val mutablePartnerReplies = MutableStateFlow<List<PartnerReplyTurn>>(emptyList())
    val partnerReplies = mutablePartnerReplies.asStateFlow()
    private var nextPartnerReplyId = 1L
    private val stablePrefix = StableTranslationPrefix()

    private val recognitionQueue = FinalRecognitionResultQueue(
        viewModelScope,
        recognize = { recognizer.translate(it) },
        onResult = { result ->
            mutableRecognitionFailed.value = result.text.isBlank()
            if (result.text.isNotBlank()) controller.submit(result.toSentenceRecognition())
        },
        onFailure = { mutableRecognitionFailed.value = true },
    )
    private val mutableSpeculativeDecoding = MutableStateFlow(false)
    val isDecoding = combine(recognitionQueue.isProcessing, mutableSpeculativeDecoding) { queued, spec ->
        queued || spec
    }.stateIn(viewModelScope, SharingStarted.Eagerly, false)

    private var previewJob: Job? = null
    private var pendingPreviewUtteranceId: Long = -1L
    private var pendingPreviewInput: FloatArray? = null
    private var activeUtteranceId: Long = 0L

    private data class SpeculativeOutcome(
        val utteranceId: Long,
        val inputSize: Int,
        val recognition: LightweightTranslator.TranslationResult,
        val sentence: String?,
        val sentenceFailure: SentenceFailure?,
        val glossReadyAtMs: Long,
        val sentenceReadyAtMs: Long,
    )

    private var speculativeUtteranceId: Long = -1L
    private var speculativeJob: Deferred<SpeculativeOutcome?>? = null
    @Volatile private var speculativeGeneration: Long = 0L

    init {
        viewModelScope.launch {
            recognizer.initialize()
            if (mutableMode.value == SentenceGenerationMode.Offline) {
                localGenerator.warmup()
            }
        }
    }

    /** Schedule a bounded sliding-window live gloss preview without blocking speculative/final work. */
    fun updateLivePreview(utteranceId: Long, windowInput: FloatArray) {
        activeUtteranceId = utteranceId
        if (speculativeUtteranceId == utteranceId && speculativeJob?.isActive == true) return
        if (previewJob?.isActive == true) {
            pendingPreviewUtteranceId = utteranceId
            pendingPreviewInput = windowInput
            return
        }
        launchPreview(utteranceId, windowInput)
    }

    private fun launchPreview(utteranceId: Long, windowInput: FloatArray) {
        previewJob = viewModelScope.launch {
            val result = runCatching { recognizer.translate(windowInput, previewMode = true) }.getOrNull()
            if (result != null && result.text.isNotBlank() && activeUtteranceId == utteranceId) {
                val state = stablePrefix.observe(result.text)
                val rendered = listOf(state.committedText, state.candidateText)
                    .filter(String::isNotBlank)
                    .joinToString(" ")
                    .ifBlank { result.text }
                mutableLiveGloss.value = rendered
            }
            val nextInput = pendingPreviewInput
            val nextId = pendingPreviewUtteranceId
            pendingPreviewInput = null
            if (nextInput != null && nextId == activeUtteranceId && speculativeUtteranceId != nextId) {
                launchPreview(nextId, nextInput)
            }
        }
    }

    fun clearLivePreview() {
        pendingPreviewInput = null
        previewJob?.cancel()
        previewJob = null
        stablePrefix.reset()
        mutableLiveGloss.value = ""
    }

    /** Start speculative D5 + offline T5 in the background while waiting for endpoint confirmation. */
    fun prefetchSpeculative(utteranceId: Long, input: FloatArray) {
        activeUtteranceId = utteranceId
        if (speculativeUtteranceId == utteranceId && speculativeJob != null) return
        cancelSpeculativeInternal()
        pendingPreviewInput = null
        previewJob?.cancel()
        previewJob = null
        val gen = ++speculativeGeneration
        speculativeUtteranceId = utteranceId
        val previous = controller.state.value
            .filter { it.status == SentenceStatus.Complete }
            .takeLast(2)
            .map { it.text }
        val offline = mutableMode.value == SentenceGenerationMode.Offline
        speculativeJob = viewModelScope.async {
            try {
                val recognition = recognizer.translate(input)
                val glossReadyAt = SystemClock.elapsedRealtime()
                if (gen != speculativeGeneration) return@async null
                if (recognition.text.isNotBlank() && activeUtteranceId == utteranceId) {
                    mutableLiveGloss.value = recognition.text
                }
                var sentence: String? = null
                var failure: SentenceFailure? = null
                if (offline && recognition.text.isNotBlank()) {
                    try {
                        sentence = localGenerator.generateCancellable(
                            recognition = recognition.toSentenceRecognition(),
                            previousSentences = previous,
                            shouldCancel = { gen != speculativeGeneration },
                        )
                    } catch (error: SentenceTranslationException) {
                        failure = error.failure
                    } catch (error: CancellationException) {
                        throw error
                    } catch (_: Exception) {
                        failure = SentenceFailure.LocalGenerationError
                    }
                }
                val sentenceReadyAt = SystemClock.elapsedRealtime()
                if (gen != speculativeGeneration) return@async null
                SpeculativeOutcome(
                    utteranceId = utteranceId,
                    inputSize = input.size,
                    recognition = recognition,
                    sentence = sentence,
                    sentenceFailure = failure,
                    glossReadyAtMs = glossReadyAt,
                    sentenceReadyAtMs = sentenceReadyAt,
                )
            } catch (error: CancellationException) {
                throw error
            } catch (_: Exception) {
                null
            }
        }
    }

    fun cancelSpeculative(utteranceId: Long) {
        if (speculativeUtteranceId == utteranceId) {
            cancelSpeculativeInternal()
        }
    }

    private fun cancelSpeculativeInternal() {
        speculativeGeneration++
        speculativeJob?.cancel()
        speculativeJob = null
        speculativeUtteranceId = -1L
    }

    /**
     * Commit a finalized utterance, reusing any completed or in-flight speculative result
     * so endpoint-to-sentence latency approaches 0 ms.
     */
    fun commitFinal(utteranceId: Long, fallbackInput: FloatArray?, stableSinceMs: Long? = null) {
        val committedAt = SystemClock.elapsedRealtime()
        clearRecognitionNotice()
        clearLivePreview()
        val job = if (speculativeUtteranceId == utteranceId) speculativeJob else null
        speculativeJob = null
        speculativeUtteranceId = -1L

        if (job != null) {
            val wasCompleted = job.isCompleted
            viewModelScope.launch {
                mutableSpeculativeDecoding.value = true
                try {
                    val outcome = runCatching { job.await() }.getOrNull()
                    val extraFrames = if (outcome != null && fallbackInput != null) {
                        (fallbackInput.size - outcome.inputSize) / VALUES_PER_HOLISTIC_FRAME
                    } else {
                        0
                    }
                    if (outcome == null || extraFrames > MAX_SPECULATIVE_TAIL_DRIFT_FRAMES) {
                        if (fallbackInput != null) recognize(fallbackInput)
                        return@launch
                    }
                    val recognition = outcome.recognition
                    mutableRecognitionFailed.value = recognition.text.isBlank()
                    if (recognition.text.isBlank()) return@launch
                    val evidence = recognition.toSentenceRecognition()
                    val deliveredAt = SystemClock.elapsedRealtime()
                    val hitKind = if (wasCompleted) "completed" else "inflight"
                    val stopToCommitMs = stableSinceMs?.let { (committedAt - it).coerceAtLeast(0L) } ?: -1L
                    val endpointToSentenceMs = (deliveredAt - committedAt).coerceAtLeast(0L)
                    when {
                        outcome.sentence != null -> {
                            controller.submitCompleted(evidence, outcome.sentence)
                            Log.i(
                                PERF_TAG,
                                "e2e_utterance speculative_hit=$hitKind " +
                                    "stop_to_endpoint_ms=$stopToCommitMs " +
                                    "endpoint_to_sentence_ms=$endpointToSentenceMs " +
                                    "stop_to_sentence_ms=${if (stopToCommitMs >= 0) stopToCommitMs + endpointToSentenceMs else -1}",
                            )
                        }
                        outcome.sentenceFailure != null -> {
                            controller.submitFailed(evidence, outcome.sentenceFailure)
                        }
                        else -> {
                            controller.submit(evidence)
                        }
                    }
                } finally {
                    mutableSpeculativeDecoding.value = false
                }
            }
            return
        }

        if (fallbackInput != null) {
            Log.i(PERF_TAG, "e2e_utterance speculative_hit=miss")
            recognize(fallbackInput)
        }
    }

    fun recognize(input: FloatArray) {
        clearRecognitionNotice()
        recognitionQueue.submit(input)
    }

    fun clearRecognitionNotice() { mutableRecognitionFailed.value = false }

    /**
     * Records a text chat message in a UI-only timeline anchored after the latest
     * sentence entry ID, completely isolated from SentenceTranslationController.previousSentences.
     */
    fun addPartnerReply(text: String, fromFlippedSide: Boolean = false) {
        val cleaned = text.trim()
        if (cleaned.isEmpty()) return
        val afterId = controller.state.value.lastOrNull()?.id
        val turn = PartnerReplyTurn(
            id = nextPartnerReplyId++,
            text = cleaned,
            afterEntryId = afterId,
            fromFlippedSide = fromFlippedSide,
        )
        mutablePartnerReplies.value = mutablePartnerReplies.value + turn
    }

    fun clearConversation() {
        cancelSpeculativeInternal()
        clearLivePreview()
        recognitionQueue.clear()
        controller.clear()
        mutablePartnerReplies.value = emptyList()
        clearRecognitionNotice()
    }

    fun save(config: SentenceTranslationConfig, mode: SentenceGenerationMode = mutableMode.value) {
        if (mode == SentenceGenerationMode.Online) require(config.validationFailure() == null)
        if (config.validationFailure() in listOf(null, SentenceFailure.NotConfigured)) settings.save(config)
        settings.saveMode(mode)
        mutableMode.value = mode
        mutableConfig.value = config.copy(
            endpoint = config.endpoint.trim(), model = config.model.trim(), apiKey = config.apiKey.trim(),
        )
        if (mode == SentenceGenerationMode.Offline) {
            viewModelScope.launch { localGenerator.warmup() }
        }
    }

    override fun onCleared() {
        cancelSpeculativeInternal()
        clearLivePreview()
        localGenerator.close()
        recognizer.close()
        super.onCleared()
    }

    private companion object {
        const val PERF_TAG = "SRTPerf"
        const val VALUES_PER_HOLISTIC_FRAME = 3 * 77
        const val MAX_SPECULATIVE_TAIL_DRIFT_FRAMES = 8
    }
}
