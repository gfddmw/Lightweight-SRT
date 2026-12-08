package com.example.srt_app.ui

import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.GraphicEq
import androidx.compose.material.icons.automirrored.filled.Chat
import androidx.compose.material3.Icon
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import com.airbnb.lottie.RenderMode
import com.airbnb.lottie.compose.*
import com.example.srt_app.R
import com.example.srt_app.ui.theme.BrandBlue

enum class TranslationMotion { Conversation, Waveform, Complete }

/**
 * Local artwork only. Loops run only while the owning screen is resumed and reduced-motion is off.
 * Uses display-rate interpolation (60–120Hz) instead of clamping to the 30fps composition frame rate.
 */
@Composable
fun TranslationMotion(
    motion: TranslationMotion,
    modifier: Modifier = Modifier,
    loop: Boolean = false,
) {
    val reducedMotion = rememberReducedMotion()
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    var resumed by remember(lifecycle) { mutableStateOf(lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, _ ->
            resumed = lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
    key(motion) {
        val resource = when (motion) {
            TranslationMotion.Conversation -> R.raw.motion_conversation
            TranslationMotion.Waveform -> R.raw.motion_waveform
            TranslationMotion.Complete -> R.raw.motion_complete
        }
        val result = rememberLottieComposition(LottieCompositionSpec.RawRes(resource))
        val progressState = animateLottieCompositionAsState(
            composition = result.value,
            isPlaying = resumed && !reducedMotion,
            iterations = if (loop) LottieConstants.IterateForever else 1,
            useCompositionFrameRate = false,
        )
        if (result.value == null) {
            Icon(
                imageVector = when (motion) {
                    TranslationMotion.Conversation -> Icons.AutoMirrored.Filled.Chat
                    TranslationMotion.Waveform -> Icons.Default.GraphicEq
                    TranslationMotion.Complete -> Icons.Default.CheckCircle
                },
                contentDescription = null,
                tint = BrandBlue,
                modifier = modifier,
            )
        } else {
            LottieAnimation(
                composition = result.value,
                progress = { if (reducedMotion) 1f else progressState.value },
                renderMode = RenderMode.AUTOMATIC,
                clipToCompositionBounds = false,
                modifier = modifier,
            )
        }
    }
}
