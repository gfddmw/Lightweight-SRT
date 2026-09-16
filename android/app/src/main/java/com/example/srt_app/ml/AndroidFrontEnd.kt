package com.example.srt_app.ml

internal enum class AndroidFrameInputPath {
    BITMAP_SCALAR,
}

internal enum class AndroidFrontEnd(
    val manifestName: String,
    val frameInputPath: AndroidFrameInputPath,
) {
    THREE_TASKS("three_tasks", AndroidFrameInputPath.BITMAP_SCALAR),
    HOLISTIC_CANARY("holistic_canary", AndroidFrameInputPath.BITMAP_SCALAR),
    ;

    companion object {
        fun fromManifest(value: String): AndroidFrontEnd = entries.firstOrNull {
            it.manifestName == value
        } ?: throw IllegalArgumentException("unsupported Android front end: $value")
    }
}
