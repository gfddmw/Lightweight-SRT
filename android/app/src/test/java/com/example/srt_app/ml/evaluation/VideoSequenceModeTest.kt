package com.example.srt_app.ml.evaluation

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class VideoSequenceModeTest {
    @Test
    fun `manifest names map to exact sequence modes`() {
        assertEquals(VideoSequenceMode.ENDPOINT, VideoSequenceMode.fromManifest("endpoint"))
        assertEquals(
            VideoSequenceMode.WHOLE_CLIP_ALIGNED,
            VideoSequenceMode.fromManifest("whole_clip_aligned"),
        )
    }

    @Test
    fun `unknown manifest name is rejected`() {
        assertThrows(IllegalArgumentException::class.java) {
            VideoSequenceMode.fromManifest("unknown")
        }
    }
}
