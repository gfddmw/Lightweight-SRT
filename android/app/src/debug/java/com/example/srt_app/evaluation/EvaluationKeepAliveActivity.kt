package com.example.srt_app.evaluation

import android.app.Activity
import android.os.Bundle
import android.view.WindowManager
import android.widget.FrameLayout

/** Keeps long-running device evaluation visible so OEM power managers do not freeze it. */
class EvaluationKeepAliveActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(FrameLayout(this))
    }

    override fun onResume() {
        super.onResume()
        currentActivity = this
        isResumed = true
    }

    override fun onPause() {
        isResumed = false
        super.onPause()
    }

    override fun onDestroy() {
        if (currentActivity === this) currentActivity = null
        super.onDestroy()
    }

    companion object {
        @Volatile
        var isResumed: Boolean = false
            private set

        @Volatile
        private var currentActivity: EvaluationKeepAliveActivity? = null

        fun prepareForLaunch() {
            isResumed = false
            currentActivity = null
        }

        fun finishCurrent() {
            currentActivity?.finish()
        }
    }
}
