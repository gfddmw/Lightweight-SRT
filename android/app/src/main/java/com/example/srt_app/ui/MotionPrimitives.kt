package com.example.srt_app.ui

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.State
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.composed
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.unit.IntSize
import kotlinx.coroutines.delay

/**
 * Shared Material 3 Expressive spring tokens tuned for vivid, tactile feedback
 * suited for both daily communication and live defense demonstrations.
 */
object SrtMotion {
    val SpatialSpring = spring<Float>(
        dampingRatio = 0.68f,
        stiffness = Spring.StiffnessMediumLow,
    )

    val SizeSpring = spring<IntSize>(
        dampingRatio = 0.72f,
        stiffness = Spring.StiffnessMediumLow,
    )

    val SnappySpring = spring<Float>(
        dampingRatio = 0.56f,
        stiffness = Spring.StiffnessMedium,
    )

    val GentleSpring = spring<Float>(
        dampingRatio = 0.78f,
        stiffness = Spring.StiffnessLow,
    )
}

/**
 * Adds a tactile spring press-scale bounce to buttons and interactive surfaces.
 */
fun Modifier.pressBounce(
    interactionSource: MutableInteractionSource,
    pressedScale: Float = 0.96f,
): Modifier = composed {
    val isPressed by interactionSource.collectIsPressedAsState()
    val scale by animateFloatAsState(
        targetValue = if (isPressed) pressedScale else 1f,
        animationSpec = SrtMotion.SnappySpring,
        label = "press-bounce",
    )
    this.graphicsLayer {
        scaleX = scale
        scaleY = scale
    }
}

/**
 * Staggered spring entrance animation for secondary screen cards and sections.
 */
fun Modifier.staggeredEntrance(
    index: Int,
    offsetY: Float = 28f,
): Modifier = composed {
    val progress = remember { Animatable(0f) }
    LaunchedEffect(Unit) {
        if (index > 0) {
            delay(index.coerceAtMost(6) * 45L)
        }
        progress.animateTo(
            targetValue = 1f,
            animationSpec = SrtMotion.SpatialSpring,
        )
    }
    this.graphicsLayer {
        val p = progress.value
        alpha = p.coerceIn(0f, 1f)
        translationY = offsetY * (1f - p)
    }
}

/**
 * Draw-phase diagonal luminous shimmer sweep for live generating cards.
 * Reads the animated phase strictly inside drawWithContent to avoid recomposition churn.
 */
fun Modifier.shimmerSweep(
    enabled: Boolean,
    highlightColor: Color,
    durationMs: Int = 1400,
): Modifier = composed {
    if (!enabled) return@composed this
    val transition = rememberInfiniteTransition(label = "shimmer-transition")
    val phaseState = transition.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = durationMs, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "shimmer-phase",
    )
    this.drawWithContent {
        drawContent()
        if (size.width > 0f) {
            val phase = phaseState.value
            val bandWidth = size.width * 0.52f
            val x = -bandWidth + (size.width + bandWidth * 2f) * phase
            drawRect(
                brush = Brush.linearGradient(
                    colors = listOf(
                        Color.Transparent,
                        highlightColor.copy(alpha = 0.24f),
                        Color.Transparent,
                    ),
                    start = Offset(x, 0f),
                    end = Offset(x + bandWidth, size.height),
                ),
            )
        }
    }
}

/**
 * Smooth 0..1..0 breathing pulse state meant to be read only inside draw/graphicsLayer phases.
 */
@Composable
fun rememberPulseState(
    enabled: Boolean,
    durationMs: Int = 1100,
): State<Float> {
    if (!enabled) return remember { mutableFloatStateOf(0f) }
    val transition = rememberInfiniteTransition(label = "pulse-transition")
    return transition.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = durationMs, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "pulse-value",
    )
}
