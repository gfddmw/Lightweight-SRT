package com.example.srt_app.ui

import android.graphics.RuntimeShader
import android.os.Build
import android.provider.Settings
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.CubicBezierEasing
import androidx.compose.animation.core.Easing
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
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.composed
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ShaderBrush
import androidx.compose.ui.graphics.drawscope.translate
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.sin

/**
 * Ink & Aperture optical/tactile spring and easing tokens tuned for 60–120Hz displays.
 * All animated states respect system reduced-motion settings and keep static opacity at 1f.
 */
object SrtMotion {
    val EmphasizedDecelerateEasing: Easing = CubicBezierEasing(0.05f, 0.7f, 0.1f, 1.0f)
    val EmphasizedAccelerateEasing: Easing = CubicBezierEasing(0.3f, 0.0f, 0.8f, 0.15f)
    val StandardEasing: Easing = CubicBezierEasing(0.2f, 0.0f, 0.0f, 1.0f)

    val SpatialSpring = spring<Float>(
        dampingRatio = 0.86f,
        stiffness = 500f,
    )

    val SizeSpring = spring<IntSize>(
        dampingRatio = 0.88f,
        stiffness = 520f,
    )

    val PlacementSpring = spring<IntOffset>(
        dampingRatio = 0.88f,
        stiffness = 520f,
        visibilityThreshold = IntOffset(1, 1),
    )

    val SnappySpring = spring<Float>(
        dampingRatio = 0.78f,
        stiffness = 1200f,
    )

    val GentleSpring = spring<Float>(
        dampingRatio = 0.90f,
        stiffness = 340f,
    )
}

val LocalReducedMotion = staticCompositionLocalOf<Boolean?> { null }

@Composable
fun rememberSystemReducedMotion(): Boolean {
    val context = LocalContext.current
    return remember(context) {
        runCatching {
            Settings.Global.getFloat(
                context.contentResolver,
                Settings.Global.ANIMATOR_DURATION_SCALE,
                1f,
            ) == 0f
        }.getOrDefault(false)
    }
}

@Composable
fun rememberReducedMotion(): Boolean {
    return LocalReducedMotion.current ?: rememberSystemReducedMotion()
}

/**
 * Adds a tactile spring press-scale bounce to buttons and interactive surfaces.
 * Reads the animated scale strictly in the graphicsLayer phase (zero recomposition per frame).
 */
fun Modifier.pressBounce(
    interactionSource: MutableInteractionSource,
    pressedScale: Float = 0.96f,
): Modifier = composed {
    val reducedMotion = rememberReducedMotion()
    if (reducedMotion) return@composed this
    val isPressed by interactionSource.collectIsPressedAsState()
    val scaleState = animateFloatAsState(
        targetValue = if (isPressed) pressedScale else 1f,
        animationSpec = SrtMotion.SnappySpring,
        label = "press-bounce",
    )
    this.graphicsLayer {
        val scale = scaleState.value
        scaleX = scale
        scaleY = scale
    }
}

/**
 * Physical camera-shutter press: tactile depression + micro scale-in driven by a single spring.
 * Reads animation state strictly in the graphicsLayer phase (zero recomposition per frame).
 */
fun Modifier.shutterPress(
    interactionSource: MutableInteractionSource,
    enabled: Boolean = true,
    depressDistance: Dp = 1.5.dp,
): Modifier {
    if (!enabled) return this
    return composed {
        val reducedMotion = rememberReducedMotion()
        if (reducedMotion) return@composed this
        val isPressed by interactionSource.collectIsPressedAsState()
        val depressPx = with(LocalDensity.current) { depressDistance.toPx() }
        val pressProgressState = animateFloatAsState(
            targetValue = if (isPressed) 1f else 0f,
            animationSpec = SrtMotion.SnappySpring,
            label = "shutter-press",
        )
        this.graphicsLayer {
            val p = pressProgressState.value
            val scale = 1f - 0.028f * p
            scaleX = scale
            scaleY = scale
            translationY = depressPx * p
        }
    }
}

/**
 * Staggered entrance that plays at most once per saved composition lifecycle (so LazyColumn
 * scroll-away and scroll-back never re-flashes items) and respects reduced-motion.
 */
fun Modifier.staggeredEntrance(
    index: Int,
    offsetY: Float = 14f,
    enabled: Boolean = true,
): Modifier {
    if (!enabled) return this
    return composed {
        val reducedMotion = rememberReducedMotion()
        if (reducedMotion) return@composed this
        var hasCompleted by rememberSaveable(index) { mutableStateOf(false) }
        if (hasCompleted) return@composed this
        val progress = remember { Animatable(0f) }
        LaunchedEffect(Unit) {
            if (index > 0) {
                delay(index.coerceAtMost(5) * 28L)
            }
            progress.animateTo(
                targetValue = 1f,
                animationSpec = SrtMotion.SpatialSpring,
            )
            hasCompleted = true
        }
        this.graphicsLayer {
            val p = progress.value
            alpha = p.coerceIn(0f, 1f)
            translationY = offsetY * (1f - p)
        }
    }
}

private const val OPTICAL_SHEEN_AGSL = """
    uniform float2 iResolution;
    uniform float iProgress;
    uniform float4 iColor;
    half4 main(float2 fragCoord) {
        float2 uv = fragCoord / max(iResolution, float2(1.0, 1.0));
        float diag = uv.x * 0.85 + uv.y * 0.25;
        float center = mix(-0.35, 1.45, iProgress);
        float band = exp(-pow((diag - center) / 0.16, 2.0));
        float alpha = band * iColor.a;
        return half4(iColor.rgb * alpha, alpha);
    }
"""

/**
 * Draw-phase diagonal optical sheen sweep with zero per-frame allocations.
 * Uses Android 13+ AGSL RuntimeShader on pure Compose surfaces with a cached Brush fallback on API 24-32.
 */
fun Modifier.shimmerSweep(
    enabled: Boolean,
    highlightColor: Color,
    durationMs: Int = 1400,
): Modifier {
    if (!enabled) return this
    return composed {
        val reducedMotion = rememberReducedMotion()
        if (reducedMotion) return@composed this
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
    val agslShader = remember {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            runCatching { RuntimeShader(OPTICAL_SHEEN_AGSL) }.getOrNull()
        } else {
            null
        }
    }
    val agslBrush = remember(agslShader) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && agslShader != null) {
            ShaderBrush(agslShader)
        } else {
            null
        }
    }
    this.drawWithCache {
        val bandWidth = size.width * 0.52f
        val fallbackBrush = if (agslBrush == null && bandWidth > 0f && size.height > 0f) {
            Brush.linearGradient(
                colors = listOf(
                    Color.Transparent,
                    highlightColor.copy(alpha = 0.22f),
                    Color.Transparent,
                ),
                start = Offset.Zero,
                end = Offset(bandWidth, size.height),
            )
        } else {
            null
        }
        onDrawWithContent {
            drawContent()
            if (size.width > 0f && size.height > 0f) {
                val phase = phaseState.value
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && agslShader != null && agslBrush != null) {
                    agslShader.setFloatUniform("iResolution", size.width, size.height)
                    agslShader.setFloatUniform("iProgress", phase)
                    agslShader.setFloatUniform(
                        "iColor",
                        highlightColor.red,
                        highlightColor.green,
                        highlightColor.blue,
                        0.22f,
                    )
                    drawRect(brush = agslBrush)
                } else if (fallbackBrush != null) {
                    val x = -bandWidth + (size.width + bandWidth * 2f) * phase
                    translate(left = x) {
                        drawRect(brush = fallbackBrush, size = Size(bandWidth, size.height))
                    }
                }
            }
        }
    }
    }
}

/**
 * One-shot optical glint triggered when [triggerKey] increments (e.g., 32-frame shutter ready or commit).
 * Never loops idly and performs zero per-frame object allocations during draw.
 */
fun Modifier.oneShotOpticalGlint(
    triggerKey: Int,
    highlightColor: Color = Color.White,
    durationMs: Int = 520,
): Modifier {
    if (triggerKey <= 0) return this
    return composed {
        val reducedMotion = rememberReducedMotion()
        if (reducedMotion) return@composed this
    val progress = remember { Animatable(0f) }
    LaunchedEffect(triggerKey) {
        progress.snapTo(0f)
        progress.animateTo(1f, tween(durationMillis = durationMs, easing = SrtMotion.EmphasizedDecelerateEasing))
    }
    val agslShader = remember {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            runCatching { RuntimeShader(OPTICAL_SHEEN_AGSL) }.getOrNull()
        } else {
            null
        }
    }
    val agslBrush = remember(agslShader) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && agslShader != null) {
            ShaderBrush(agslShader)
        } else {
            null
        }
    }
    this.drawWithCache {
        val bandWidth = size.width * 0.44f
        val fallbackBrush = if (agslBrush == null && bandWidth > 0f && size.height > 0f) {
            Brush.linearGradient(
                colors = listOf(
                    Color.Transparent,
                    highlightColor,
                    Color.Transparent,
                ),
                start = Offset.Zero,
                end = Offset(bandWidth, size.height),
            )
        } else {
            null
        }
        onDrawWithContent {
            drawContent()
            val p = progress.value
            if (p in 0.01f..0.99f && size.width > 0f && size.height > 0f) {
                val fade = kotlin.math.sin(p * Math.PI).toFloat()
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && agslShader != null && agslBrush != null) {
                    agslShader.setFloatUniform("iResolution", size.width, size.height)
                    agslShader.setFloatUniform("iProgress", p)
                    agslShader.setFloatUniform(
                        "iColor",
                        highlightColor.red,
                        highlightColor.green,
                        highlightColor.blue,
                        0.26f * fade,
                    )
                    drawRect(brush = agslBrush)
                } else if (fallbackBrush != null) {
                    val x = -bandWidth + (size.width + bandWidth * 2f) * p
                    translate(left = x) {
                        drawRect(
                            brush = fallbackBrush,
                            size = Size(bandWidth, size.height),
                            alpha = 0.26f * fade,
                        )
                    }
                }
            }
        }
    }
    }
}

/**
 * Short damped horizontal micro-shake (e.g., TTS mute confirmation or form validation error).
 * Runs strictly in the graphicsLayer phase and respects reduced-motion.
 */
fun Modifier.horizontalShake(
    triggerKey: Int,
    amplitudeDp: Dp = 4.dp,
    durationMs: Int = 300,
): Modifier {
    if (triggerKey <= 0) return this
    return composed {
        val reducedMotion = rememberReducedMotion()
        if (reducedMotion) return@composed this
        val density = LocalDensity.current
        val amplitudePx = with(density) { amplitudeDp.toPx() }
        val progress = remember { Animatable(1f) }
        LaunchedEffect(triggerKey) {
            progress.snapTo(0f)
            progress.animateTo(1f, tween(durationMillis = durationMs, easing = LinearEasing))
        }
        this.graphicsLayer {
            val p = progress.value
            if (p in 0.001f..0.999f) {
                val decay = exp(-3.6 * p).toFloat()
                translationX = sin(p * 2.5 * 2.0 * PI).toFloat() * amplitudePx * decay
            }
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
    val reducedMotion = rememberReducedMotion()
    if (!enabled || reducedMotion) return remember { mutableFloatStateOf(0f) }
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
