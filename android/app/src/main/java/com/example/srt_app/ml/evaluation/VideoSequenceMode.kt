package com.example.srt_app.ml.evaluation

internal enum class VideoSequenceMode(val manifestName: String) {
    ENDPOINT("endpoint"),
    WHOLE_CLIP_ALIGNED("whole_clip_aligned"),
    ;

    companion object {
        fun fromManifest(value: String): VideoSequenceMode {
            return entries.firstOrNull { it.manifestName == value }
                ?: throw IllegalArgumentException("unsupported video sequence mode: $value")
        }
    }
}
