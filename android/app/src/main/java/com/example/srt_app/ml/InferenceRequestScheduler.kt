package com.example.srt_app.ml

internal data class InferenceRequest(
    val input: FloatArray,
    val isFinal: Boolean,
)

/** Serializes native inference while retaining only useful pending work. */
internal class InferenceRequestScheduler {
    private var activeRequest: InferenceRequest? = null
    private var pendingProvisional: InferenceRequest? = null
    private var pendingFinal: InferenceRequest? = null
    private var promoteActive = false

    val isActive: Boolean
        @Synchronized get() = activeRequest != null

    @Synchronized
    fun submit(input: FloatArray, isFinal: Boolean): InferenceRequest? {
        val request = InferenceRequest(input = input, isFinal = isFinal)
        if (activeRequest == null) {
            activeRequest = request
            promoteActive = false
            return request
        }
        if (isFinal) {
            pendingFinal = request
            pendingProvisional = null
        } else if (pendingFinal == null && !promoteActive) {
            pendingProvisional = request
        }
        return null
    }

    @Synchronized
    fun promoteActiveToFinal() {
        if (activeRequest != null && pendingFinal == null) {
            promoteActive = true
            pendingProvisional = null
        }
    }

    @Synchronized
    fun activeShouldBeFinal(): Boolean {
        val active = activeRequest ?: return false
        return active.isFinal || (promoteActive && pendingFinal == null)
    }

    @Synchronized
    fun complete(): InferenceRequest? {
        check(activeRequest != null) { "No active inference request to complete" }
        activeRequest = null
        promoteActive = false
        val next = pendingFinal ?: pendingProvisional
        pendingFinal = null
        pendingProvisional = null
        activeRequest = next
        return next
    }

    @Synchronized
    fun clearPending() {
        pendingFinal = null
        pendingProvisional = null
        promoteActive = false
    }
}
