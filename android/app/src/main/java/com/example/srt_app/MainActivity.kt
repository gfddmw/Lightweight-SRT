package com.example.srt_app

import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.hardware.camera2.CaptureRequest
import android.os.Build
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.MediaStore
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.MotionEvent
import android.widget.Toast
import android.speech.tts.TextToSpeech
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AppCompatDelegate
import androidx.activity.compose.setContent
import androidx.activity.compose.BackHandler
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.*
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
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
import com.example.srt_app.ui.SrtMotion
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.ui.platform.LocalView
import androidx.core.view.WindowCompat
import androidx.compose.runtime.*
import androidx.core.content.ContextCompat
import androidx.core.os.LocaleListCompat
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.repeatOnLifecycle
import com.example.srt_app.camera.SignFrameAnalyzer
import com.example.srt_app.camera.CameraCanaryConfig
import com.example.srt_app.camera.CameraInputFormat
import com.example.srt_app.camera.LandmarkerTaskThread
import com.example.srt_app.camera.CAMERA_ANALYSIS_HEIGHT
import com.example.srt_app.camera.CAMERA_ANALYSIS_WIDTH
import com.example.srt_app.ml.HolisticFrame
import com.example.srt_app.ml.HolisticLandmarkerHelper
import com.example.srt_app.ml.NormalizedPoint
import com.example.srt_app.ml.HolisticSequenceBuffer
import com.example.srt_app.ml.EndpointSignal
import com.example.srt_app.ml.GestureEndpointDetector
import com.example.srt_app.ml.TemporalFrameResampler
import com.example.srt_app.ml.SentenceStatus
import com.example.srt_app.ml.SentenceTranslationConfig
import com.example.srt_app.ml.SentenceGenerationMode
import com.example.srt_app.ui.SRTScreen
import com.example.srt_app.ui.SettingsScreen
import com.example.srt_app.ui.SentenceSettingsScreen
import com.example.srt_app.ui.viewmodel.SentenceTranslationViewModel
import com.example.srt_app.ui.LoginScreen
import com.example.srt_app.ui.ProfileScreen
import com.example.srt_app.ui.EditProfileScreen
import com.example.srt_app.ui.settingsBackDestination
import com.example.srt_app.ui.ScreenNavigator
import com.example.srt_app.ui.theme.SRTAppTheme
import com.example.srt_app.utils.SettingsManager
import com.example.srt_app.utils.UserSettings
import com.example.srt_app.utils.TokenManager
import com.example.srt_app.data.AppDatabase
import com.example.srt_app.data.UserRepository
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.*
import java.util.concurrent.TimeUnit

class MainActivity : AppCompatActivity(), HolisticLandmarkerHelper.Listener {

    private lateinit var frameAnalyzer: SignFrameAnalyzer
    private lateinit var landmarkerTaskThread: LandmarkerTaskThread
    private lateinit var settingsManager: SettingsManager
    private lateinit var cameraCanaryConfig: CameraCanaryConfig
    private lateinit var userRepository: UserRepository // 确保声明
    private var holisticLandmarkerHelper: HolisticLandmarkerHelper? = null
    private var tts: TextToSpeech? = null
    private lateinit var sentenceViewModel: SentenceTranslationViewModel

    private var imageCapture: ImageCapture? = null
    private var lastPreviewView: PreviewView? = null
    private var activeCamera: Camera? = null

    // UI States
    private var handLandmarks by mutableStateOf<List<List<NormalizedPoint>>?>(null)
    private var analysisInputWidth by mutableIntStateOf(0)
    private var analysisInputHeight by mutableIntStateOf(0)
    private var analysisRotationDegrees by mutableIntStateOf(0)
    private var analysisCropLeft by mutableIntStateOf(0)
    private var analysisCropTop by mutableIntStateOf(0)
    private var analysisCropRight by mutableIntStateOf(0)
    private var analysisCropBottom by mutableIntStateOf(0)
    private val temporalFrameResampler = TemporalFrameResampler()
    private val gestureEndpointDetector = GestureEndpointDetector(
        motionThreshold = HAND_SPEED_PER_SEC_THRESHOLD,
        stableDurationMs = UNIFIED_ENDPOINT_MS,
        minimumBufferedFrames = 32,
        speculativeDurationMs = SPECULATIVE_PREFETCH_MS,
    )
    private var canFinishSentence by mutableStateOf(false)
    private var acceptingCameraResults = false

    // Camera States
    private var lensFacing by mutableStateOf(CameraSelector.LENS_FACING_BACK)

    // Navigation States
    private var currentScreen by mutableStateOf("home")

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
        if (!isGranted) {
            Toast.makeText(this, getString(R.string.camera_permission_denied), Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        cameraCanaryConfig = CameraCanaryConfig.fromAdbFloatExtra(
            intent.takeIf { it.hasExtra(EXTRA_CAMERA_ACTIVE_FPS) }
                ?.getFloatExtra(EXTRA_CAMERA_ACTIVE_FPS, Float.NaN),
            forceActive = intent.getBooleanExtra(EXTRA_CAMERA_FORCE_ACTIVE, false),
            requestedDelegate = intent.getStringExtra(EXTRA_CAMERA_DELEGATE),
            includeImageCapture = !intent.getBooleanExtra(
                EXTRA_CAMERA_DISABLE_IMAGE_CAPTURE,
                false,
            ),
            forceCamera30Fps = intent.getBooleanExtra(EXTRA_CAMERA_FORCE_30_FPS, false),
            requestedInputFormat = intent.getStringExtra(EXTRA_CAMERA_INPUT_FORMAT),
            requestedHandDetectionConfidence = intent
                .takeIf { it.hasExtra(EXTRA_CAMERA_HAND_DETECTION_CONFIDENCE) }
                ?.getFloatExtra(EXTRA_CAMERA_HAND_DETECTION_CONFIDENCE, Float.NaN),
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

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        setContent {
            Log.e("!!!_DEBUG_!!!", ">>> [APP_START] setContent is executing!")
            val scope = rememberCoroutineScope()
            val settings = settingsManager.settingsFlow.collectAsState(initial = null).value
            val sentenceEntries by sentenceViewModel.controller.state.collectAsState()
            val sentenceConfig by sentenceViewModel.config.collectAsState()
            val sentenceMode by sentenceViewModel.mode.collectAsState()
            val isDecoding by sentenceViewModel.isDecoding.collectAsState()
            val recognitionFailed by sentenceViewModel.recognitionFailed.collectAsState()
            val liveGloss by sentenceViewModel.liveGloss.collectAsState()
            val navigator = remember { ScreenNavigator(start = currentScreen) }

            fun navigateTo(destination: String) {
                if (currentScreen == "home" && destination != "home") finishCurrentSentence()
                currentScreen = navigator.navigateTo(destination)
            }

            fun navigateBack(fallback: String = "home") {
                currentScreen = navigator.navigateBack(fallback)
            }

            fun resetNavigation(destination: String, backDestination: String = "home") {
                currentScreen = navigator.resetTo(destination, backDestination)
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
                    holisticLandmarkerHelper?.let { helper ->
                        landmarkerTaskThread.execute {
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
                                translationResult = sentenceEntries.filter { it.status == SentenceStatus.Complete }
                                    .joinToString("\n") { it.text },
                                translationCandidate = liveGloss,
                                translationNotice = if (recognitionFailed) getString(R.string.no_translation_result) else "",
                                onStartCamera = { previewView ->
                                    lastPreviewView = previewView
                                    startCamera(previewView)
                                },
                                onNavigateToProfile = { navigateTo("profile") },
                                onFlipCamera = { toggleCamera() },
                                showSkeleton = settings.showSkeleton,
                                handLandmarks = handLandmarks,
                                analysisInputWidth = analysisInputWidth,
                                analysisInputHeight = analysisInputHeight,
                                analysisRotationDegrees = analysisRotationDegrees,
                                analysisCropLeft = analysisCropLeft,
                                analysisCropTop = analysisCropTop,
                                analysisCropRight = analysisCropRight,
                                analysisCropBottom = analysisCropBottom,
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
                                isLoggedIn = false,
                                userName = "Guest",
                                userRole = "New User"
                            )
                            SettingsScreen(
                                onBack = { navigateBack(settingsBackDestination()) },
                                onConfigureSentences = { navigateTo("sentence_settings") },
                                onNavigateToProfile = { resetNavigation("profile") },
                                initialSettings = initialUserSettings,
                                onSave = { updated ->
                                    scope.launch {
                                        settingsManager.updateAppLanguage(updated.appLanguage)
                                        settingsManager.updateSignLanguageStandard(updated.signLanguageStandard)
                                        settingsManager.updateOutputLanguage(updated.outputLanguage)
                                        settingsManager.updateShowSkeleton(updated.showSkeleton)
                                        settingsManager.updateConfidenceThreshold(updated.confidenceThreshold)
                                        settingsManager.updateAutoFocus(updated.autoFocus)
                                        settingsManager.updateTextSize(updated.textSize)
                                        settingsManager.updateDisplayDuration(updated.displayDuration)
                                        settingsManager.updateFlashOnTranslation(updated.flashOnTranslation)
                                        settingsManager.updateVibration(updated.vibration)
                                        // Settings auto-save in place without leaving the screen.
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
                                repository = userRepository, // 传入全局实例
                                onLoginSuccess = { _, _, _, _, _ -> resetNavigation("profile") },
                                onNavigateToRegister = { navigateTo("register") },
                                onNavigateBack = { navigateBack("profile") }
                            )
                        }
                        "register" -> {
                            com.example.srt_app.ui.RegisterScreen(
                                repository = userRepository, // 传入全局实例
                                onRegisterSuccess = { resetNavigation("profile") },
                                onNavigateToBack = { navigateBack("auth") }
                            )
                        }
                        "profile" -> {
                            val profile by userRepository.userProfile.collectAsState()
                            ProfileScreen(
                                onNavigateToTranslator = { resetNavigation("home") },
                                onNavigateToSettings = { navigateTo("settings") },
                                onNavigateToLogin = { navigateTo("auth") },
                                onNavigateToEditProfile = { navigateTo("edit_profile") },
                                onLogout = { 
                                    scope.launch { userRepository.logout() }
                                    resetNavigation("home")
                                },
                                userName = profile.nickname,
                                userRole = if (profile.expertLevel > 0) "Elite Interpreter" else "New User",
                                avatarUrl = profile.avatarUrl, // 传递头像 URL
                                totalTranslations = profile.totalTranslations,
                                accuracy = profile.accuracy,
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

    private fun initDependencies() {
        // 按顺序初始化
        val database = AppDatabase.getDatabase(this)
        val tokenManager = TokenManager(this)
        userRepository = UserRepository(this, database.userDao(), settingsManager, tokenManager)

        try {
            holisticLandmarkerHelper = landmarkerTaskThread.call {
                HolisticLandmarkerHelper(
                    context = this,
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
                    listener = this,
                )
            }
        } catch (e: Exception) {
            Log.e("MainActivity", "HandLandmarker init failed", e)
        }

        frameAnalyzer = SignFrameAnalyzer(
            holisticLandmarkerHelper = holisticLandmarkerHelper,
            activeFramesPerSecond = cameraCanaryConfig.activeFramesPerSecond,
            idleFramesPerSecond = cameraCanaryConfig.idleFramesPerSecond,
            forceActive = cameraCanaryConfig.forceActive,
        )
    }

    override fun onResults(resultBundle: HolisticLandmarkerHelper.ResultBundle) {
        runOnUiThread {
            if (!acceptingCameraResults || currentScreen != "home") return@runOnUiThread
            val result = resultBundle.handLandmarks
            handLandmarks = result
            analysisInputWidth = resultBundle.inputWidth
            analysisInputHeight = resultBundle.inputHeight
            analysisRotationDegrees = resultBundle.rotationDegrees
            analysisCropLeft = resultBundle.cropLeft
            analysisCropTop = resultBundle.cropTop
            analysisCropRight = resultBundle.cropRight
            analysisCropBottom = resultBundle.cropBottom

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
                    sentenceViewModel.clearRecognitionNotice()
                    sentenceViewModel.clearLivePreview()
                }

                if (currentState == RecognitionState.LOCKED) {
                    if (handMovingVelocity < HAND_SPEED_PER_SEC_THRESHOLD) {
                        return@runOnUiThread
                    }
                    currentState = RecognitionState.DETECTING
                    currentUtteranceId += 1L
                    temporalFrameResampler.reset()
                    sequenceBuffer.clear()
                    gestureEndpointDetector.reset()
                    sentenceViewModel.clearRecognitionNotice()
                    sentenceViewModel.clearLivePreview()
                }

                if (handMovingVelocity < HAND_SPEED_PER_SEC_THRESHOLD) {
                    if (currentState == RecognitionState.DETECTING) currentState = RecognitionState.STABLE
                } else {
                    if (currentState == RecognitionState.STABLE) {
                        currentState = RecognitionState.DETECTING
                        sentenceViewModel.cancelSpeculative(currentUtteranceId)
                    }
                }

                processHolisticFrame(
                    frame = resultBundle.frame,
                    timestampMs = resultBundle.timestampMs,
                )

                // Soft-cap ultra-long continuous signing so inference latency never grows unbounded.
                if (sequenceBuffer.hasReachedCap(SOFT_CAP_FRAMES)) {
                    val stableAt = gestureEndpointDetector.stableStartMs
                    finishSequence(stableAt)
                    currentUtteranceId += 1L
                    temporalFrameResampler.reset()
                    gestureEndpointDetector.reset()
                    return@runOnUiThread
                }
            } else if (currentState == RecognitionState.IDLE || currentState == RecognitionState.LOCKED) {
                if (currentState == RecognitionState.LOCKED) {
                    currentState = RecognitionState.IDLE
                    lastHandJoints = null
                    lastHandTimestampMs = null
                    handMovingVelocity = 0f
                }
                return@runOnUiThread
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
                    sentenceViewModel.prefetchSpeculative(
                        utteranceId = currentUtteranceId,
                        input = sequenceBuffer.snapshotChannelFirst(),
                    )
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
                    finishSequence(stableAt)
                    temporalFrameResampler.reset()
                    landmarkerTaskThread.execute {
                        holisticLandmarkerHelper?.resetSequenceState()
                    }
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

    private fun processHolisticFrame(frame: HolisticFrame, timestampMs: Long) {
        var shouldPreview = false
        temporalFrameResampler.add(timestampMs, frame.joints).forEach { resampledFrame ->
            if (sequenceBuffer.add(resampledFrame)) shouldPreview = true
        }
        canFinishSentence = sequenceBuffer.size >= 32
        if (shouldPreview && currentState == RecognitionState.DETECTING) {
            sentenceViewModel.updateLivePreview(
                utteranceId = currentUtteranceId,
                windowInput = sequenceBuffer.snapshotTailChannelFirst(LIVE_PREVIEW_WINDOW_FRAMES),
            )
        }
    }

    private fun finishSequence(stableSinceMs: Long? = null) {
        val completedInput = sequenceBuffer.finish(includeScheduledSnapshot = true)
        canFinishSentence = false
        sentenceViewModel.commitFinal(
            utteranceId = currentUtteranceId,
            fallbackInput = completedInput,
            stableSinceMs = stableSinceMs,
        )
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
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val viewPort = previewView.viewPort
            if (viewPort == null) {
                Log.w("SRTPerf", "camera_bind skipped because PreviewView has no ViewPort")
                return@addListener
            }
            val targetRotation = previewView.display.rotation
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
            imageCapture = capture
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
                val useCaseGroup = useCaseGroupBuilder
                    .build()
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
            } catch (e: Exception) { Log.e("MainActivity", "Camera binding failed", e) }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun toggleCamera() {
        finishCurrentSentence()
        lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) CameraSelector.LENS_FACING_FRONT else CameraSelector.LENS_FACING_BACK
        lastPreviewView?.let { startCamera(it) }
    }

    private fun takePhoto() {
        val capture = imageCapture ?: return
        val name = SimpleDateFormat("yyyy-MM-dd-HH-mm-ss-SSS", Locale.US).format(System.currentTimeMillis())
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
            if (Build.VERSION.SDK_INT > Build.VERSION_CODES.P) put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/SRTApp-Captures")
        }
        capture.takePicture(ImageCapture.OutputFileOptions.Builder(contentResolver, MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values).build(), ContextCompat.getMainExecutor(this), object : ImageCapture.OnImageSavedCallback {
            override fun onError(e: ImageCaptureException) { Toast.makeText(baseContext, getString(R.string.photo_save_failed, e.message ?: ""), Toast.LENGTH_SHORT).show() }
            override fun onImageSaved(r: ImageCapture.OutputFileResults) { Toast.makeText(baseContext, getString(R.string.photo_save_success, r.savedUri?.toString() ?: ""), Toast.LENGTH_SHORT).show() }
        })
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
        val hadUtterance = currentState != RecognitionState.IDLE
        if (currentState != RecognitionState.IDLE && currentState != RecognitionState.LOCKED) finishSequence()
        currentState = if (hadUtterance) RecognitionState.LOCKED else RecognitionState.IDLE
        sequenceBuffer.clear()
        temporalFrameResampler.reset()
        gestureEndpointDetector.reset()
        lastHandJoints = null
        lastHandTimestampMs = null
        canFinishSentence = false
        sentenceViewModel.clearLivePreview()
    }

    private fun clearConversation() {
        sequenceBuffer.clear()
        temporalFrameResampler.reset()
        gestureEndpointDetector.reset()
        currentState = RecognitionState.IDLE
        lastHandJoints = null
        lastHandTimestampMs = null
        canFinishSentence = false
        sentenceViewModel.clearConversation()
        tts?.stop()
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
        val languageTag = "zh"
        if (AppCompatDelegate.getApplicationLocales().toLanguageTags() != languageTag) {
            AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags(languageTag))
        }
    }

    private fun updateTtsLanguage(language: String) {
        val locale = if (language == "zh") Locale.SIMPLIFIED_CHINESE else Locale.ENGLISH
        tts?.setLanguage(locale)
    }

    private fun initTTS() { tts = TextToSpeech(this) { if (it == TextToSpeech.SUCCESS) tts?.setLanguage(Locale.SIMPLIFIED_CHINESE) } }
    private fun speak(t: String) { if (t.isNotEmpty()) tts?.speak(t, TextToSpeech.QUEUE_ADD, null, UUID.randomUUID().toString()) }

    override fun onDestroy() {
        super.onDestroy()
        if (::landmarkerTaskThread.isInitialized) {
            landmarkerTaskThread.closeWith { holisticLandmarkerHelper?.close() }
        }
        tts?.stop(); tts?.shutdown()
    }
}

private const val EXTRA_CAMERA_ACTIVE_FPS = "camera_active_fps"
private const val EXTRA_CAMERA_FORCE_ACTIVE = "camera_force_active"
private const val EXTRA_CAMERA_DELEGATE = "camera_delegate"
private const val EXTRA_CAMERA_DISABLE_IMAGE_CAPTURE = "camera_disable_image_capture"
private const val EXTRA_CAMERA_FORCE_30_FPS = "camera_force_30fps"
private const val EXTRA_CAMERA_INPUT_FORMAT = "camera_input_format"
private const val EXTRA_CAMERA_HAND_DETECTION_CONFIDENCE = "camera_hand_detection_confidence"
private const val CAMERA_SOURCE_FPS = 30
private const val HAND_SPEED_PER_SEC_THRESHOLD = 0.28f
private const val SPECULATIVE_PREFETCH_MS = 150L
private const val UNIFIED_ENDPOINT_MS = 400L
private const val LIVE_PREVIEW_WINDOW_FRAMES = 72
private const val SOFT_CAP_FRAMES = 180
private val MOTION_LANDMARK_INDICES = intArrayOf(0, 4, 8, 12, 16, 20, 21, 25, 29, 33, 37, 41)
