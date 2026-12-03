package com.example.srt_app

import android.Manifest
import android.content.pm.PackageManager
import android.hardware.camera2.CaptureRequest
import android.os.Build
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.speech.tts.TextToSpeech
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.MotionEvent
import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AppCompatDelegate
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalView
import androidx.core.content.ContextCompat
import androidx.core.os.LocaleListCompat
import androidx.core.view.WindowCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.example.srt_app.camera.CAMERA_ANALYSIS_HEIGHT
import com.example.srt_app.camera.CAMERA_ANALYSIS_WIDTH
import com.example.srt_app.camera.CameraCanaryConfig
import com.example.srt_app.camera.CameraInputFormat
import com.example.srt_app.camera.LandmarkerTaskThread
import com.example.srt_app.camera.SignFrameAnalyzer
import com.example.srt_app.data.AppDatabase
import com.example.srt_app.data.UserRepository
import com.example.srt_app.ml.EndpointSignal
import com.example.srt_app.ml.GestureEndpointDetector
import com.example.srt_app.ml.HolisticFrame
import com.example.srt_app.ml.HolisticLandmarkerHelper
import com.example.srt_app.ml.HolisticSequenceBuffer
import com.example.srt_app.ml.SentenceGenerationMode
import com.example.srt_app.ml.SentenceStatus
import com.example.srt_app.ml.SentenceTranslationConfig
import com.example.srt_app.ml.TemporalFrameResampler
import com.example.srt_app.ui.EditProfileScreen
import com.example.srt_app.ui.LoginScreen
import com.example.srt_app.ui.ProfileScreen
import com.example.srt_app.ui.SRTScreen
import com.example.srt_app.ui.ScreenNavigator
import com.example.srt_app.ui.SentenceSettingsScreen
import com.example.srt_app.ui.SettingsScreen
import com.example.srt_app.ui.SkeletonOverlayFrame
import com.example.srt_app.ui.SrtMotion
import com.example.srt_app.ui.settingsBackDestination
import com.example.srt_app.ui.theme.SRTAppTheme
import com.example.srt_app.ui.viewmodel.SentenceTranslationViewModel
import com.example.srt_app.utils.SettingsManager
import com.example.srt_app.utils.TokenManager
import com.example.srt_app.utils.UserSettings
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.util.Locale
import java.util.UUID
import java.util.concurrent.TimeUnit

class MainActivity : AppCompatActivity(), HolisticLandmarkerHelper.Listener {

    private lateinit var frameAnalyzer: SignFrameAnalyzer
    private lateinit var landmarkerTaskThread: LandmarkerTaskThread
    private lateinit var settingsManager: SettingsManager
    private lateinit var cameraCanaryConfig: CameraCanaryConfig
    private lateinit var userRepository: UserRepository
    @Volatile private var holisticLandmarkerHelper: HolisticLandmarkerHelper? = null
    private var tts: TextToSpeech? = null
    private lateinit var sentenceViewModel: SentenceTranslationViewModel

    private var lastPreviewView: PreviewView? = null
    private var activeCamera: Camera? = null

    // High-frequency skeleton overlay state read in Canvas DrawScope to avoid full-screen recomposition.
    private val skeletonOverlayState = mutableStateOf(SkeletonOverlayFrame())
    private val temporalFrameResampler = TemporalFrameResampler()
    private val gestureEndpointDetector = GestureEndpointDetector(
        motionThreshold = HAND_SPEED_PER_SEC_THRESHOLD,
        stableDurationMs = UNIFIED_ENDPOINT_MS,
        minimumBufferedFrames = 32,
        speculativeDurationMs = SPECULATIVE_PREFETCH_MS,
    )
    private var canFinishSentence by mutableStateOf(false)
    @Volatile private var acceptingCameraResults = false

    // Camera States
    private var lensFacing by mutableIntStateOf(CameraSelector.LENS_FACING_BACK)

    // Navigation States
    private var currentScreen by mutableStateOf("home")
    @Volatile private var activeScreenTag: String = "home"

    // Sequence tracking state — exclusively accessed on landmarkerTaskThread.
    private var lastHandJoints: FloatArray? = null
    private var lastHandTimestampMs: Long? = null
    private var handMovingVelocity = 0f
    private var currentUtteranceId = 0L
    private var autoFocusEnabled = true
    private var vibrationEnabled = true

    private enum class RecognitionState { IDLE, DETECTING, STABLE, LOCKED }
    private var currentState = RecognitionState.IDLE

    private val sequenceBuffer = HolisticSequenceBuffer()

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            if (currentScreen == "home") {
                lastPreviewView?.let { startCamera(it) }
            }
        } else {
            Toast.makeText(this, getString(R.string.camera_permission_denied), Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        if (savedInstanceState != null) {
            currentScreen = savedInstanceState.getString(STATE_CURRENT_SCREEN, "home")
            activeScreenTag = currentScreen
            lensFacing = savedInstanceState.getInt(STATE_LENS_FACING, CameraSelector.LENS_FACING_BACK)
        }

        cameraCanaryConfig = CameraCanaryConfig.fromAdbFloatExtra(
            intent.takeIf { it.hasExtra(EXTRA_CAMERA_ACTIVE_FPS) }
                ?.getFloatExtra(EXTRA_CAMERA_ACTIVE_FPS, Float.NaN),
            forceActive = intent.getBooleanExtra(EXTRA_CAMERA_FORCE_ACTIVE, false),
            requestedDelegate = intent.getStringExtra(EXTRA_CAMERA_DELEGATE),
            includeImageCapture = intent.getBooleanExtra(EXTRA_CAMERA_ENABLE_IMAGE_CAPTURE, false),
            forceCamera30Fps = intent.getBooleanExtra(EXTRA_CAMERA_FORCE_30_FPS, false),
            requestedInputFormat = intent.getStringExtra(EXTRA_CAMERA_INPUT_FORMAT),
            requestedHandDetectionConfidence = intent
                .takeIf { it.hasExtra(EXTRA_CAMERA_HAND_DETECTION_CONFIDENCE) }
                ?.getFloatExtra(EXTRA_CAMERA_HAND_DETECTION_CONFIDENCE, Float.NaN),
            enableLiveTrace = intent.getBooleanExtra(EXTRA_CAMERA_ENABLE_LIVE_TRACE, false),
        )
        landmarkerTaskThread = LandmarkerTaskThread()
        settingsManager = SettingsManager(this)
        sentenceViewModel = ViewModelProvider(this)[SentenceTranslationViewModel::class.java]
        initTTS()
        initDependencies()
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                sentenceViewModel.announcements.collect { sentence ->
                    speak(sentence)
                    performTranslationFeedback()
                }
            }
        }

        if (!hasCameraPermission()) {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        setContent {
            val scope = rememberCoroutineScope()
            val settings = settingsManager.settingsFlow.collectAsState(initial = null).value
            val userProfile by userRepository.userProfile.collectAsState()
            val sentenceEntries by sentenceViewModel.controller.state.collectAsState()
            val sentenceConfig by sentenceViewModel.config.collectAsState()
            val sentenceMode by sentenceViewModel.mode.collectAsState()
            val isDecoding by sentenceViewModel.isDecoding.collectAsState()
            val recognitionFailed by sentenceViewModel.recognitionFailed.collectAsState()
            val liveGloss by sentenceViewModel.liveGloss.collectAsState()
            val navigator = remember { ScreenNavigator(start = currentScreen) }

            fun setActiveScreen(destination: String) {
                val leavingHome = currentScreen == "home" && destination != "home"
                if (leavingHome) {
                    finishCurrentSentence()
                    stopCamera()
                }
                currentScreen = destination
                activeScreenTag = destination
            }

            fun navigateTo(destination: String) {
                setActiveScreen(navigator.navigateTo(destination))
            }

            fun navigateBack(fallback: String = "home") {
                setActiveScreen(navigator.navigateBack(fallback))
            }

            fun resetNavigation(destination: String, backDestination: String = "home") {
                setActiveScreen(navigator.resetTo(destination, backDestination))
            }

            BackHandler(enabled = currentScreen != "home") {
                navigateBack()
            }

            // 自动冷启动同步：尝试恢复登录状态
            LaunchedEffect(Unit) {
                userRepository.performStartupSync()
            }

            LaunchedEffect(settings?.confidenceThreshold) {
                if (cameraCanaryConfig.handDetectionConfidenceOverride == null) {
                    settings?.confidenceThreshold?.let { threshold ->
                        delay(500)
                        landmarkerTaskThread.execute {
                            val helper = holisticLandmarkerHelper ?: return@execute
                            if (helper.handDetectionConfidence != threshold) {
                                helper.handDetectionConfidence = threshold
                                helper.setup()
                            }
                        }
                    }
                }
            }

            LaunchedEffect(settings?.appLanguage) {
                settings?.appLanguage?.let { applyAppLocale(it) }
            }

            LaunchedEffect(settings?.outputLanguage) {
                settings?.outputLanguage?.let { updateTtsLanguage(it) }
            }

            LaunchedEffect(settings?.autoFocus) {
                autoFocusEnabled = settings?.autoFocus ?: true
                lastPreviewView?.let { configureAutoFocus(it) }
            }

            LaunchedEffect(settings?.vibration) {
                vibrationEnabled = settings?.vibration ?: true
            }

            val isDarkTheme = isSystemInDarkTheme()
            val view = LocalView.current
            SideEffect {
                val controller = WindowCompat.getInsetsController(window, view)
                controller.isAppearanceLightStatusBars = if (currentScreen == "home") false else !isDarkTheme
                controller.isAppearanceLightNavigationBars = !isDarkTheme
            }

            val completedTranslationText = remember(sentenceEntries) {
                sentenceEntries.filter { it.status == SentenceStatus.Complete }
                    .joinToString("\n") { it.text }
            }

            SRTAppTheme(darkTheme = isDarkTheme) {
                if (settings != null) {
                    AnimatedContent(
                        targetState = currentScreen,
                        transitionSpec = {
                            val isTabSwitch =
                                (initialState == "home" && targetState == "profile") ||
                                    (initialState == "profile" && targetState == "home")
                            if (isTabSwitch) {
                                (fadeIn(tween(200)) + scaleIn(initialScale = 0.98f, animationSpec = SrtMotion.SpatialSpring)) togetherWith
                                    (fadeOut(tween(140)) + scaleOut(targetScale = 0.985f, animationSpec = tween(140)))
                            } else {
                                (fadeIn(tween(220)) + slideInHorizontally(tween(260)) { it / 8 } + scaleIn(initialScale = 0.97f, animationSpec = SrtMotion.SpatialSpring)) togetherWith
                                    (fadeOut(tween(150)) + slideOutHorizontally(tween(200)) { -it / 14 })
                            }
                        },
                        label = "screen-transition",
                    ) { screen ->
                        when (screen) {
                            "home" -> {
                                SRTScreen(
                                    translationResult = completedTranslationText,
                                    translationCandidate = liveGloss,
                                    translationNotice = if (recognitionFailed) getString(R.string.no_translation_result) else "",
                                    onStartCamera = { previewView ->
                                        lastPreviewView = previewView
                                        if (currentScreen == "home") {
                                            startCamera(previewView)
                                        }
                                    },
                                    onNavigateToProfile = { navigateTo("profile") },
                                    onFlipCamera = { toggleCamera() },
                                    showSkeleton = settings.showSkeleton,
                                    skeletonOverlayState = skeletonOverlayState,
                                    isFrontCamera = lensFacing == CameraSelector.LENS_FACING_FRONT,
                                    signLanguage = settings.signLanguageStandard,
                                    outputLanguage = settings.outputLanguage,
                                    textSize = settings.textSize,
                                    sentenceEntries = sentenceEntries,
                                    sentenceConfigured = sentenceMode == SentenceGenerationMode.Offline || sentenceConfig.validationFailure() == null,
                                    canFinishSentence = canFinishSentence,
                                    isDecoding = isDecoding,
                                    onFinishSentence = { finishCurrentSentence() },
                                    onRetrySentences = { sentenceViewModel.controller.retryFailed() },
                                    onClearConversation = { clearConversation() },
                                    onConfigureSentences = { navigateTo("sentence_settings") },
                                    sentenceMode = sentenceMode,
                                )
                            }
                            "settings" -> {
                                val initialUserSettings = UserSettings(
                                    appLanguage = settings.appLanguage,
                                    signLanguageStandard = settings.signLanguageStandard,
                                    outputLanguage = settings.outputLanguage,
                                    showSkeleton = settings.showSkeleton,
                                    confidenceThreshold = settings.confidenceThreshold,
                                    autoFocus = settings.autoFocus,
                                    textSize = settings.textSize,
                                    displayDuration = settings.displayDuration,
                                    flashOnTranslation = settings.flashOnTranslation,
                                    vibration = settings.vibration,
                                    isLoggedIn = settings.isLoggedIn,
                                    userName = userProfile.nickname,
                                    userRole = if (userProfile.expertLevel > 0) "Elite Interpreter" else "New User",
                                )
                                SettingsScreen(
                                    onBack = { navigateBack(settingsBackDestination()) },
                                    onConfigureSentences = { navigateTo("sentence_settings") },
                                    onNavigateToProfile = { resetNavigation("profile") },
                                    initialSettings = initialUserSettings,
                                    onSave = { updated ->
                                        scope.launch {
                                            settingsManager.updatePreferences(updated)
                                        }
                                    },
                                    onReset = {
                                        scope.launch {
                                            settingsManager.resetSettings()
                                        }
                                    }
                                )
                            }
                            "auth" -> {
                                LoginScreen(
                                    repository = userRepository,
                                    onLoginSuccess = { _, _, _, _, _ -> resetNavigation("profile") },
                                    onNavigateToRegister = { navigateTo("register") },
                                    onNavigateBack = { navigateBack("profile") }
                                )
                            }
                            "register" -> {
                                com.example.srt_app.ui.RegisterScreen(
                                    repository = userRepository,
                                    onRegisterSuccess = { resetNavigation("profile") },
                                    onNavigateToBack = { navigateBack("auth") }
                                )
                            }
                            "profile" -> {
                                ProfileScreen(
                                    onNavigateToTranslator = { resetNavigation("home") },
                                    onNavigateToSettings = { navigateTo("settings") },
                                    onNavigateToLogin = { navigateTo("auth") },
                                    onNavigateToEditProfile = { navigateTo("edit_profile") },
                                    onLogout = {
                                        scope.launch { userRepository.logout() }
                                        resetNavigation("home")
                                    },
                                    userName = userProfile.nickname,
                                    userRole = if (userProfile.expertLevel > 0) "Elite Interpreter" else "New User",
                                    avatarUrl = userProfile.avatarUrl,
                                    totalTranslations = userProfile.totalTranslations,
                                    accuracy = userProfile.accuracy,
                                    onNavigateToSentenceSettings = { navigateTo("sentence_settings") },
                                    sentenceMode = sentenceMode,
                                )
                            }
                            "sentence_settings" -> {
                                SentenceSettingsScreen(
                                    initialConfig = sentenceConfig,
                                    initialMode = sentenceMode,
                                    onBack = { navigateBack() },
                                    onSave = { config: SentenceTranslationConfig, mode: SentenceGenerationMode ->
                                        sentenceViewModel.save(config, mode)
                                        navigateBack()
                                    },
                                )
                            }
                            "edit_profile" -> {
                                EditProfileScreen(
                                    repository = userRepository,
                                    onBack = { navigateBack("profile") }
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(STATE_CURRENT_SCREEN, currentScreen)
        outState.putInt(STATE_LENS_FACING, lensFacing)
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun initDependencies() {
        val database = AppDatabase.getDatabase(this)
        val tokenManager = TokenManager(this)
        userRepository = UserRepository(this, database.userDao(), settingsManager, tokenManager)

        frameAnalyzer = SignFrameAnalyzer(
            holisticLandmarkerHelper = null,
            activeFramesPerSecond = cameraCanaryConfig.activeFramesPerSecond,
            idleFramesPerSecond = cameraCanaryConfig.idleFramesPerSecond,
            forceActive = cameraCanaryConfig.forceActive,
        )

        // Initialize MediaPipe front-end off the main thread to avoid cold-start jank / ANR.
        landmarkerTaskThread.execute {
            try {
                val helper = HolisticLandmarkerHelper(
                    context = applicationContext,
                    handDetectionConfidence = cameraCanaryConfig
                        .handDetectionConfidenceOverride
                        ?: CameraCanaryConfig.DEFAULT_HAND_DETECTION_CONFIDENCE,
                    cameraActiveFramesPerSecond = cameraCanaryConfig.activeFramesPerSecond,
                    cameraForceActive = cameraCanaryConfig.forceActive,
                    cameraDelegate = cameraCanaryConfig.delegate,
                    cameraImageCaptureEnabled = cameraCanaryConfig.includeImageCapture,
                    cameraForce30Fps = cameraCanaryConfig.forceCamera30Fps,
                    cameraInputFormat = cameraCanaryConfig.inputFormat,
                    cameraOwnerExecutor = landmarkerTaskThread,
                    enableLiveTrace = cameraCanaryConfig.enableLiveTrace,
                    listener = this,
                )
                holisticLandmarkerHelper = helper
                frameAnalyzer.holisticLandmarkerHelper = helper
            } catch (e: Exception) {
                Log.e(TAG, "HolisticLandmarker async init failed", e)
            }
        }
    }

    override fun onResults(resultBundle: HolisticLandmarkerHelper.ResultBundle) {
        if (!acceptingCameraResults || activeScreenTag != "home") return
        val overlayFrame = SkeletonOverlayFrame(
            handLandmarks = resultBundle.handLandmarks,
            inputWidth = resultBundle.inputWidth,
            inputHeight = resultBundle.inputHeight,
            rotationDegrees = resultBundle.rotationDegrees,
            cropLeft = resultBundle.cropLeft,
            cropTop = resultBundle.cropTop,
            cropRight = resultBundle.cropRight,
            cropBottom = resultBundle.cropBottom,
        )
        runOnUiThread {
            if (acceptingCameraResults && currentScreen == "home") {
                skeletonOverlayState.value = overlayFrame
            }
        }

        landmarkerTaskThread.execute {
            processResultOnWorker(resultBundle)
        }
    }

    private fun processResultOnWorker(resultBundle: HolisticLandmarkerHelper.ResultBundle) {
        if (!acceptingCameraResults || activeScreenTag != "home") return

        val hasHands = resultBundle.frame.hasHands
        if (hasHands) {
            handMovingVelocity = computeHandSpeedPerSecond(
                currentJoints = resultBundle.frame.joints,
                previousJoints = lastHandJoints,
                dtMs = lastHandTimestampMs?.let { resultBundle.timestampMs - it } ?: 0L,
            )
            lastHandJoints = resultBundle.frame.joints.copyOf()
            lastHandTimestampMs = resultBundle.timestampMs

            if (currentState == RecognitionState.IDLE) {
                currentState = RecognitionState.DETECTING
                currentUtteranceId += 1L
                temporalFrameResampler.reset()
                sequenceBuffer.clear()
                gestureEndpointDetector.reset()
                runOnUiThread {
                    sentenceViewModel.clearRecognitionNotice()
                    sentenceViewModel.clearLivePreview()
                }
            }

            if (currentState == RecognitionState.LOCKED) {
                if (handMovingVelocity < HAND_SPEED_PER_SEC_THRESHOLD) {
                    return
                }
                currentState = RecognitionState.DETECTING
                currentUtteranceId += 1L
                temporalFrameResampler.reset()
                sequenceBuffer.clear()
                gestureEndpointDetector.reset()
                runOnUiThread {
                    sentenceViewModel.clearRecognitionNotice()
                    sentenceViewModel.clearLivePreview()
                }
            }

            if (handMovingVelocity < HAND_SPEED_PER_SEC_THRESHOLD) {
                if (currentState == RecognitionState.DETECTING) currentState = RecognitionState.STABLE
            } else {
                if (currentState == RecognitionState.STABLE) {
                    currentState = RecognitionState.DETECTING
                    val cancelledId = currentUtteranceId
                    runOnUiThread { sentenceViewModel.cancelSpeculative(cancelledId) }
                }
            }

            processHolisticFrameOnWorker(
                frame = resultBundle.frame,
                timestampMs = resultBundle.timestampMs,
            )

            // Soft-cap ultra-long continuous signing so inference latency never grows unbounded.
            if (sequenceBuffer.hasReachedCap(SOFT_CAP_FRAMES)) {
                val stableAt = gestureEndpointDetector.stableStartMs
                finishSequenceOnWorker(stableAt)
                currentUtteranceId += 1L
                temporalFrameResampler.reset()
                gestureEndpointDetector.reset()
                return
            }
        } else if (currentState == RecognitionState.IDLE || currentState == RecognitionState.LOCKED) {
            if (currentState == RecognitionState.LOCKED) {
                currentState = RecognitionState.IDLE
                lastHandJoints = null
                lastHandTimestampMs = null
                handMovingVelocity = 0f
            }
            return
        } else {
            handMovingVelocity = 0f
        }

        when (
            gestureEndpointDetector.evaluate(
                timestampMs = resultBundle.timestampMs,
                motion = handMovingVelocity,
                bufferedFrames = sequenceBuffer.size,
                handsPresent = hasHands,
            )
        ) {
            EndpointSignal.SPECULATE -> {
                val utteranceId = currentUtteranceId
                val snapshot = sequenceBuffer.snapshotChannelFirst()
                runOnUiThread {
                    sentenceViewModel.prefetchSpeculative(
                        utteranceId = utteranceId,
                        input = snapshot,
                    )
                }
            }
            EndpointSignal.FINALIZE -> {
                val stableAt = gestureEndpointDetector.stableStartMs
                currentState = if (hasHands) RecognitionState.LOCKED else RecognitionState.IDLE
                if (!hasHands) {
                    lastHandJoints = null
                    lastHandTimestampMs = null
                    handMovingVelocity = 0f
                }
                gestureEndpointDetector.reset()
                finishSequenceOnWorker(stableAt)
                temporalFrameResampler.reset()
                holisticLandmarkerHelper?.resetSequenceState()
            }
            EndpointSignal.NONE -> {
                val stableAt = gestureEndpointDetector.stableStartMs
                if (!hasHands && sequenceBuffer.size < 32 && stableAt != null &&
                    resultBundle.timestampMs - stableAt >= UNIFIED_ENDPOINT_MS
                ) {
                    currentState = RecognitionState.IDLE
                    sequenceBuffer.clear()
                    temporalFrameResampler.reset()
                    gestureEndpointDetector.reset()
                    lastHandJoints = null
                    lastHandTimestampMs = null
                    handMovingVelocity = 0f
                    runOnUiThread {
                        canFinishSentence = false
                        sentenceViewModel.clearLivePreview()
                    }
                }
            }
        }
    }

    override fun onError(error: String) {
        runOnUiThread { Toast.makeText(this, error, Toast.LENGTH_SHORT).show() }
    }

    private fun processHolisticFrameOnWorker(frame: HolisticFrame, timestampMs: Long) {
        var shouldPreview = false
        temporalFrameResampler.add(timestampMs, frame.joints).forEach { resampledFrame ->
            if (sequenceBuffer.add(resampledFrame)) shouldPreview = true
        }
        val readyToFinish = sequenceBuffer.size >= 32
        if (readyToFinish != canFinishSentence) {
            runOnUiThread { canFinishSentence = readyToFinish }
        }
        if (shouldPreview && currentState == RecognitionState.DETECTING) {
            val utteranceId = currentUtteranceId
            val windowInput = sequenceBuffer.snapshotTailChannelFirst(LIVE_PREVIEW_WINDOW_FRAMES)
            runOnUiThread {
                sentenceViewModel.updateLivePreview(
                    utteranceId = utteranceId,
                    windowInput = windowInput,
                )
            }
        }
    }

    private fun finishSequenceOnWorker(stableSinceMs: Long? = null) {
        val utteranceId = currentUtteranceId
        val completedInput = sequenceBuffer.finish(includeScheduledSnapshot = true)
        runOnUiThread {
            canFinishSentence = false
            sentenceViewModel.commitFinal(
                utteranceId = utteranceId,
                fallbackInput = completedInput,
                stableSinceMs = stableSinceMs,
            )
        }
    }

    private fun computeHandSpeedPerSecond(
        currentJoints: FloatArray,
        previousJoints: FloatArray?,
        dtMs: Long,
    ): Float {
        if (previousJoints == null || dtMs <= 0L) return 0f
        val dtSec = (dtMs / 1000f).coerceAtLeast(1f / 120f)
        var maxDist = 0f
        for (node in MOTION_LANDMARK_INDICES) {
            val base = node * 3
            val cx = currentJoints[base]
            val cy = currentJoints[base + 1]
            val px = previousJoints[base]
            val py = previousJoints[base + 1]
            if ((cx == 0f && cy == 0f) || (px == 0f && py == 0f)) continue
            val dx = cx - px
            val dy = cy - py
            val dist = kotlin.math.sqrt(dx * dx + dy * dy)
            if (dist > maxDist) maxDist = dist
        }
        return maxDist / dtSec
    }

    private fun startCamera(previewView: PreviewView) {
        if (!hasCameraPermission()) {
            Log.i("SRTPerf", "camera_bind deferred until CAMERA permission is granted")
            return
        }
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            if (currentScreen != "home" || !hasCameraPermission()) return@addListener
            val cameraProvider = runCatching { cameraProviderFuture.get() }.getOrNull() ?: return@addListener
            val viewPort = previewView.viewPort
            if (viewPort == null) {
                Log.w("SRTPerf", "camera_bind skipped because PreviewView has no ViewPort")
                return@addListener
            }
            val display = previewView.display ?: return@addListener
            val targetRotation = display.rotation
            val cameraFrameRateRange = if (cameraCanaryConfig.forceCamera30Fps) {
                Range(CAMERA_SOURCE_FPS, CAMERA_SOURCE_FPS)
            } else {
                null
            }
            val previewBuilder = Preview.Builder()
                .setTargetRotation(targetRotation)
            cameraFrameRateRange?.let(previewBuilder::setTargetFrameRate)
            val preview = previewBuilder.build()
                .also { it.surfaceProvider = previewView.surfaceProvider }
            val capture = if (cameraCanaryConfig.includeImageCapture) {
                ImageCapture.Builder()
                    .setTargetRotation(targetRotation)
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                    .build()
            } else {
                null
            }
            val resolutionSelector = ResolutionSelector.Builder()
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(CAMERA_ANALYSIS_WIDTH, CAMERA_ANALYSIS_HEIGHT),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER,
                    )
                )
                .build()
            val analysisBuilder = ImageAnalysis.Builder()
                .setResolutionSelector(resolutionSelector)
                .setTargetRotation(targetRotation)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(
                    when (cameraCanaryConfig.inputFormat) {
                        CameraInputFormat.RGBA -> ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888
                        CameraInputFormat.YUV -> ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888
                    },
                )
            cameraFrameRateRange?.let { range ->
                Camera2Interop.Extender(analysisBuilder).setCaptureRequestOption(
                    CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE,
                    range,
                )
            }
            val analysis = analysisBuilder.build()
                .also { it.setAnalyzer(landmarkerTaskThread, frameAnalyzer) }
            try {
                cameraProvider.unbindAll()
                val useCaseGroupBuilder = UseCaseGroup.Builder()
                    .addUseCase(preview)
                    .addUseCase(analysis)
                    .setViewPort(viewPort)
                capture?.let(useCaseGroupBuilder::addUseCase)
                val useCaseGroup = useCaseGroupBuilder.build()
                val selector = CameraSelector.Builder()
                    .requireLensFacing(lensFacing)
                    .build()
                activeCamera = cameraProvider.bindToLifecycle(this, selector, useCaseGroup)
                Log.i(
                    "SRTPerf",
                    "camera_bind lens=$lensFacing preview=${previewView.width}x${previewView.height} " +
                        "rotation=$targetRotation shared_viewport=true",
                )
                configureAutoFocus(previewView)
            } catch (e: Exception) {
                Log.e(TAG, "Camera binding failed", e)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun stopCamera() {
        activeCamera = null
        skeletonOverlayState.value = SkeletonOverlayFrame()
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            runCatching { cameraProviderFuture.get().unbindAll() }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun toggleCamera() {
        finishCurrentSentence()
        lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) CameraSelector.LENS_FACING_FRONT else CameraSelector.LENS_FACING_BACK
        lastPreviewView?.let { startCamera(it) }
    }

    private fun configureAutoFocus(previewView: PreviewView) {
        if (!autoFocusEnabled || activeCamera == null) {
            previewView.setOnTouchListener(null)
            return
        }

        previewView.setOnTouchListener { _, event ->
            if (event.action == MotionEvent.ACTION_UP) {
                requestFocusAt(previewView, event.x, event.y)
            }
            true
        }

        previewView.post {
            if (autoFocusEnabled && previewView.width > 0 && previewView.height > 0) {
                requestFocusAt(previewView, previewView.width / 2f, previewView.height / 2f)
            }
        }
    }

    private fun requestFocusAt(previewView: PreviewView, x: Float, y: Float) {
        val camera = activeCamera ?: return
        val point = previewView.meteringPointFactory.createPoint(x, y)
        val action = FocusMeteringAction.Builder(point, FocusMeteringAction.FLAG_AF)
            .setAutoCancelDuration(3, TimeUnit.SECONDS)
            .build()
        camera.cameraControl.startFocusAndMetering(action)
    }

    private fun finishCurrentSentence() {
        if (!::landmarkerTaskThread.isInitialized) return
        landmarkerTaskThread.execute {
            val hadUtterance = currentState != RecognitionState.IDLE
            if (currentState != RecognitionState.IDLE && currentState != RecognitionState.LOCKED) {
                finishSequenceOnWorker()
            }
            currentState = if (hadUtterance) RecognitionState.LOCKED else RecognitionState.IDLE
            sequenceBuffer.clear()
            temporalFrameResampler.reset()
            gestureEndpointDetector.reset()
            lastHandJoints = null
            lastHandTimestampMs = null
            runOnUiThread {
                canFinishSentence = false
                sentenceViewModel.clearLivePreview()
            }
        }
    }

    private fun clearConversation() {
        tts?.stop()
        canFinishSentence = false
        sentenceViewModel.clearConversation()
        if (!::landmarkerTaskThread.isInitialized) return
        landmarkerTaskThread.execute {
            sequenceBuffer.clear()
            temporalFrameResampler.reset()
            gestureEndpointDetector.reset()
            currentState = RecognitionState.IDLE
            lastHandJoints = null
            lastHandTimestampMs = null
        }
    }

    override fun onResume() {
        super.onResume()
        acceptingCameraResults = true
    }

    override fun onPause() {
        acceptingCameraResults = false
        if (::sentenceViewModel.isInitialized) finishCurrentSentence()
        super.onPause()
    }

    private fun performTranslationFeedback() {
        if (!vibrationEnabled) return
        val vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            getSystemService(VibratorManager::class.java)?.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            getSystemService(VIBRATOR_SERVICE) as? Vibrator
        } ?: return

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            vibrator.vibrate(VibrationEffect.createOneShot(55L, VibrationEffect.DEFAULT_AMPLITUDE))
        } else {
            @Suppress("DEPRECATION")
            vibrator.vibrate(55L)
        }
    }

    private fun applyAppLocale(language: String) {
        val languageTag = if (language.equals("en", ignoreCase = true)) "en" else "zh"
        if (AppCompatDelegate.getApplicationLocales().toLanguageTags() != languageTag) {
            AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags(languageTag))
        }
    }

    private fun updateTtsLanguage(language: String) {
        val locale = if (language == "zh") Locale.SIMPLIFIED_CHINESE else Locale.ENGLISH
        tts?.setLanguage(locale)
    }

    private fun initTTS() {
        tts = TextToSpeech(this) { if (it == TextToSpeech.SUCCESS) tts?.setLanguage(Locale.SIMPLIFIED_CHINESE) }
    }

    private fun speak(t: String) {
        if (t.isNotEmpty()) tts?.speak(t, TextToSpeech.QUEUE_ADD, null, UUID.randomUUID().toString())
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::landmarkerTaskThread.isInitialized) {
            frameAnalyzer.holisticLandmarkerHelper = null
            landmarkerTaskThread.closeWith {
                holisticLandmarkerHelper?.close()
                holisticLandmarkerHelper = null
            }
        }
        tts?.stop()
        tts?.shutdown()
    }

    private companion object {
        const val TAG = "MainActivity"
        const val STATE_CURRENT_SCREEN = "state_current_screen"
        const val STATE_LENS_FACING = "state_lens_facing"
    }
}

private const val EXTRA_CAMERA_ACTIVE_FPS = "camera_active_fps"
private const val EXTRA_CAMERA_FORCE_ACTIVE = "camera_force_active"
private const val EXTRA_CAMERA_DELEGATE = "camera_delegate"
private const val EXTRA_CAMERA_ENABLE_IMAGE_CAPTURE = "camera_enable_image_capture"
private const val EXTRA_CAMERA_FORCE_30_FPS = "camera_force_30fps"
private const val EXTRA_CAMERA_INPUT_FORMAT = "camera_input_format"
private const val EXTRA_CAMERA_HAND_DETECTION_CONFIDENCE = "camera_hand_detection_confidence"
private const val EXTRA_CAMERA_ENABLE_LIVE_TRACE = "camera_enable_live_trace"
private const val CAMERA_SOURCE_FPS = 30
private const val HAND_SPEED_PER_SEC_THRESHOLD = 0.28f
private const val SPECULATIVE_PREFETCH_MS = 150L
private const val UNIFIED_ENDPOINT_MS = 400L
private const val LIVE_PREVIEW_WINDOW_FRAMES = 72
private const val SOFT_CAP_FRAMES = 180
private val MOTION_LANDMARK_INDICES = intArrayOf(0, 4, 8, 12, 16, 20, 21, 25, 29, 33, 37, 41)
