package com.example.srt_app.ml

internal data class InferenceRequest(
    val input: FloatArray,
    val isFinal: Boolean,
    val sequenceId: Long = 0,
)

/** Serializes native inference while retaining only useful pending work. */
internal class InferenceRequestScheduler {
    private var activeRequest: InferenceRequest? = null
    private var pendingProvisional: InferenceRequest? = null
    private val pendingFinals = ArrayDeque<InferenceRequest>()
    private var promoteActive = false

    val isActive: Boolean
        @Synchronized get() = activeRequest != null

    @Synchronized
    fun submit(input: FloatArray, isFinal: Boolean, sequenceId: Long = 0): InferenceRequest? {
        val request = InferenceRequest(input = input, isFinal = isFinal, sequenceId = sequenceId)
        if (activeRequest == null) {
            activeRequest = request
            promoteActive = false
            return request
        }
        if (isFinal) {
            pendingFinals.removeAll { it.sequenceId == sequenceId }
            pendingFinals.addLast(request)
            pendingProvisional = null
        } else if (pendingFinals.isEmpty() && !promoteActive) {
            pendingProvisional = request
        }
        return null
    }

    @Synchronized
    fun promoteActiveToFinal(sequenceId: Long? = null) {
        val active = activeRequest ?: return
        if ((sequenceId == null || active.sequenceId == sequenceId) && pendingFinals.none { it.sequenceId == active.sequenceId }) {
            promoteActive = true
            pendingProvisional = null
        }
    }

    @Synchronized
    fun activeShouldBeFinal(): Boolean {
        val active = activeRequest ?: return false
        return active.isFinal || (promoteActive && pendingFinals.none { it.sequenceId == active.sequenceId })
    }

    @Synchronized
    fun complete(): InferenceRequest? {
        check(activeRequest != null) { "No active inference request to complete" }
        activeRequest = null
        promoteActive = false
        val next = pendingFinals.removeFirstOrNull() ?: pendingProvisional
        pendingProvisional = null
        activeRequest = next
        return next
    }

    @Synchronized
    fun clearPending() {
        pendingFinals.clear()
        pendingProvisional = null
        promoteActive = false
    }

    @Synchronized
    fun clearProvisional() {
        pendingProvisional = null
    }
}
