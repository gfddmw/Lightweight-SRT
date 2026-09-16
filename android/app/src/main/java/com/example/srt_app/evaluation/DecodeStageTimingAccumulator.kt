package com.example.srt_app.evaluation

internal enum class DecodeStage {
    CODEC_WAIT,
    PLANE_COPY,
    YUV_CONVERSION,
    BITMAP_ALLOCATION,
    RESIZE,
}

internal data class DecodeStageTimings(
    val codecWaitNs: Long = 0L,
    val planeCopyNs: Long = 0L,
    val yuvConversionNs: Long = 0L,
    val bitmapAllocationNs: Long = 0L,
    val resizeNs: Long = 0L,
)

internal class DecodeStageTimingAccumulator(
    private val nanoTime: () -> Long = System::nanoTime,
) {
    private var codecWaitNs = 0L
    private var planeCopyNs = 0L
    private var yuvConversionNs = 0L
    private var bitmapAllocationNs = 0L
    private var resizeNs = 0L

    fun <T> measure(stage: DecodeStage, block: () -> T): T {
        val startedAt = nanoTime()
        try {
            return block()
        } finally {
            add(stage, nanoTime() - startedAt)
        }
    }

    fun snapshot() = DecodeStageTimings(
        codecWaitNs = codecWaitNs,
        planeCopyNs = planeCopyNs,
        yuvConversionNs = yuvConversionNs,
        bitmapAllocationNs = bitmapAllocationNs,
        resizeNs = resizeNs,
    )

    private fun add(stage: DecodeStage, elapsedNs: Long) {
        require(elapsedNs >= 0L) { "elapsed time must not be negative" }
        when (stage) {
            DecodeStage.CODEC_WAIT -> codecWaitNs += elapsedNs
            DecodeStage.PLANE_COPY -> planeCopyNs += elapsedNs
            DecodeStage.YUV_CONVERSION -> yuvConversionNs += elapsedNs
            DecodeStage.BITMAP_ALLOCATION -> bitmapAllocationNs += elapsedNs
            DecodeStage.RESIZE -> resizeNs += elapsedNs
        }
    }
}
