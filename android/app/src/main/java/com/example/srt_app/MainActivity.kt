package com.example.srt_app

import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.MediaStore
import android.util.Log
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
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.view.PreviewView
import androidx.compose.runtime.*
import androidx.core.content.ContextCompat
import androidx.core.os.LocaleListCompat
import androidx.lifecycle.lifecycleScope
import com.example.srt_app.camera.SignFrameAnalyzer
import com.example.srt_app.camera.CAMERA_ANALYSIS_HEIGHT
import com.example.srt_app.camera.CAMERA_ANALYSIS_WIDTH
import com.example.srt_app.ml.HolisticFrame
import com.example.srt_app.ml.HolisticLandmarkerHelper
import com.example.srt_app.ml.HolisticSequenceBuffer
import com.example.srt_app.ml.GestureEndpointDetector
import com.example.srt_app.ml.LightweightTranslator
import com.example.srt_app.ml.StableTranslationPrefix
import com.example.srt_app.ml.TemporalFrameResampler
import com.example.srt_app.ml.TranslationPresentationPolicy
import com.example.srt_app.ui.SRTScreen
import com.example.srt_app.ui.SettingsScreen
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
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.*
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class MainActivity : AppCompatActivity(), HolisticLandmarkerHelper.Listener {

    private lateinit var translator: LightweightTranslator
    private lateinit var frameAnalyzer: SignFrameAnalyzer
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var settingsManager: SettingsManager
    private lateinit var userRepository: UserRepository // 确保声明
    private var holisticLandmarkerHelper: HolisticLandmarkerHelper? = null
    private var tts: TextToSpeech? = null

    private var imageCapture: ImageCapture? = null
    private var lastPreviewView: PreviewView? = null
    private var activeCamera: Camera? = null

    // UI States
    private var translationResult by mutableStateOf("")
    private var translationCandidate by mutableStateOf("")
    private var translationNotice by mutableStateOf("")
    private var isProcessing by mutableStateOf(false)
    private var handLandmarks by mutableStateOf<HandLandmarkerResult?>(null)
    private var analysisInputWidth by mutableIntStateOf(0)
    private var analysisInputHeight by mutableIntStateOf(0)
    private var analysisRotationDegrees by mutableIntStateOf(0)
    private var analysisCropLeft by mutableIntStateOf(0)
    private var analysisCropTop by mutableIntStateOf(0)
    private var analysisCropRight by mutableIntStateOf(0)
    private var analysisCropBottom by mutableIntStateOf(0)
    private val translationPresentationPolicy = TranslationPresentationPolicy()
    private val stableTranslationPrefix = StableTranslationPrefix()
    private val temporalFrameResampler = TemporalFrameResampler()
    private val gestureEndpointDetector = GestureEndpointDetector()
    private var lastProvisionalResult: LightweightTranslator.TranslationResult? = null
    private var pendingFinalInput: FloatArray? = null
    private var finalizeActiveInference = false

    // Camera States
    private var lensFacing by mutableStateOf(CameraSelector.LENS_FACING_BACK)

    // Navigation States
    private var currentScreen by mutableStateOf("home")

    private var lastSpokenWord = ""
    private var lastWristPosition: android.graphics.PointF? = null
    private var handMovingVelocity = 0f
    private val STABILITY_THRESHOLD = 0.02f
    private val RECOGNITION_COOLDOWN = 1500L
    private var lastSpeakTime = 0L
    private var autoFocusEnabled = true
    private var vibrationEnabled = true
    private var displayDurationMillis = 5000L
    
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

        settingsManager = SettingsManager(this)
        initTTS()
        initDependencies()
        
        cameraExecutor = Executors.newSingleThreadExecutor()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        setContent {
            Log.e("!!!_DEBUG_!!!", ">>> [APP_START] setContent is executing!")
            val scope = rememberCoroutineScope()
            val settings = settingsManager.settingsFlow.collectAsState(initial = null).value
            val navigator = remember { ScreenNavigator(start = currentScreen) }

            fun navigateTo(destination: String) {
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
                settings?.confidenceThreshold?.let { threshold ->
                    delay(500)
                    holisticLandmarkerHelper?.let { helper ->
                        helper.minDetectionConfidence = threshold
                        helper.setup()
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

            LaunchedEffect(settings?.displayDuration) {
                displayDurationMillis = durationToMillis(settings?.displayDuration ?: "5s")
            }

            LaunchedEffect(settings?.vibration) {
                vibrationEnabled = settings?.vibration ?: true
            }

            SRTAppTheme {
                if (settings != null) {
                    when (currentScreen) {
                        "home" -> {
                            SRTScreen(
                                translationResult = translationResult,
                                translationCandidate = translationCandidate,
                                translationNotice = translationNotice,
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
                                textSize = settings.textSize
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
                                        navigateBack(settingsBackDestination())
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
                                accuracy = profile.accuracy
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

    private fun initDependencies() {
        translator = LightweightTranslator(this)
        lifecycleScope.launch(Dispatchers.IO) {
            translator.initialize()
        }

        // 按顺序初始化
        val database = AppDatabase.getDatabase(this)
        val tokenManager = TokenManager(this)
        userRepository = UserRepository(this, database.userDao(), settingsManager, tokenManager)

        try {
            holisticLandmarkerHelper = HolisticLandmarkerHelper(
                context = this,
                listener = this,
            )
        } catch (e: Exception) {
            Log.e("MainActivity", "HandLandmarker init failed", e)
        }

        frameAnalyzer = SignFrameAnalyzer(
            holisticLandmarkerHelper = holisticLandmarkerHelper,
            isExternalProcessing = { isProcessing }
        )
    }

    override fun onResults(resultBundle: HolisticLandmarkerHelper.ResultBundle) {
        runOnUiThread {
            val result = resultBundle.handResult
            handLandmarks = result
            analysisInputWidth = resultBundle.inputWidth
            analysisInputHeight = resultBundle.inputHeight
            analysisRotationDegrees = resultBundle.rotationDegrees
            analysisCropLeft = resultBundle.cropLeft
            analysisCropTop = resultBundle.cropTop
            analysisCropRight = resultBundle.cropRight
            analysisCropBottom = resultBundle.cropBottom

            if (resultBundle.frame.hasHands && result.landmarks().isNotEmpty()) {
                val landmarks = result.landmarks()
                val wrist = landmarks[0][0]
                val currentWristPos = android.graphics.PointF(wrist.x(), wrist.y())

                lastWristPosition?.let { lastPos ->
                    val dx = currentWristPos.x - lastPos.x
                    val dy = currentWristPos.y - lastPos.y
                    handMovingVelocity = Math.sqrt((dx * dx + dy * dy).toDouble()).toFloat()
                } ?: run { handMovingVelocity = 0f }
                lastWristPosition = currentWristPos

                if (currentState == RecognitionState.IDLE) {
                    currentState = RecognitionState.DETECTING
                    temporalFrameResampler.reset()
                    sequenceBuffer.clear()
                    gestureEndpointDetector.reset()
                    stableTranslationPrefix.reset()
                    translationResult = ""
                    translationCandidate = ""
                    translationNotice = ""
                    lastProvisionalResult = null
                    pendingFinalInput = null
                    finalizeActiveInference = false
                }

                if (currentState == RecognitionState.LOCKED) {
                    if (handMovingVelocity < STABILITY_THRESHOLD) {
                        return@runOnUiThread
                    }
                    currentState = RecognitionState.DETECTING
                    temporalFrameResampler.reset()
                    sequenceBuffer.clear()
                    gestureEndpointDetector.reset()
                    stableTranslationPrefix.reset()
                    translationResult = ""
                    translationCandidate = ""
                    translationNotice = ""
                }

                if (handMovingVelocity < STABILITY_THRESHOLD) {
                    if (currentState == RecognitionState.DETECTING) currentState = RecognitionState.STABLE
                } else {
                    if (currentState == RecognitionState.STABLE) currentState = RecognitionState.DETECTING
                }

                processHolisticFrame(
                    frame = resultBundle.frame,
                    timestampMs = resultBundle.timestampMs,
                )
                if (
                    gestureEndpointDetector.update(
                        timestampMs = resultBundle.timestampMs,
                        motion = handMovingVelocity,
                        bufferedFrames = sequenceBuffer.size,
                    )
                ) {
                    currentState = RecognitionState.LOCKED
                    finishSequence()
                    temporalFrameResampler.reset()
                }
            } else {
                if (currentState != RecognitionState.IDLE) {
                    currentState = RecognitionState.IDLE
                    lastWristPosition = null
                    handMovingVelocity = 0f
                    gestureEndpointDetector.reset()
                    finishSequence()
                    temporalFrameResampler.reset()
                }
            }
        }
    }

    override fun onError(error: String) {
        runOnUiThread { Toast.makeText(this, error, Toast.LENGTH_SHORT).show() }
    }

    private fun processHolisticFrame(frame: HolisticFrame, timestampMs: Long) {
        var scheduledInput: FloatArray? = null
        temporalFrameResampler.add(timestampMs, frame.joints).forEach { resampledFrame ->
            if (sequenceBuffer.add(resampledFrame)) {
                scheduledInput = sequenceBuffer.snapshotChannelFirst()
            }
        }
        if (scheduledInput != null && !isProcessing) {
            runTranslation(scheduledInput!!, isFinal = false)
        }
    }

    private fun runTranslation(input: FloatArray, isFinal: Boolean) {
        isProcessing = true
        lifecycleScope.launch {
            try {
                val result = translator.translate(input)
                val promotesActiveInference = !isFinal &&
                    pendingFinalInput == null &&
                    finalizeActiveInference
                val effectiveFinal = isFinal || promotesActiveInference
                if (promotesActiveInference) finalizeActiveInference = false
                if (effectiveFinal) {
                    lastProvisionalResult = null
                } else {
                    lastProvisionalResult = result
                }
                presentTranslation(result, effectiveFinal)
            } finally {
                isProcessing = false
                val finalInput = pendingFinalInput
                pendingFinalInput = null
                when {
                    finalInput != null -> runTranslation(finalInput, isFinal = true)
                    finalizeActiveInference -> {
                        finalizeActiveInference = false
                        lastProvisionalResult?.let { presentTranslation(it, isFinal = true) }
                        lastProvisionalResult = null
                    }
                }
            }
        }
    }

    private fun presentTranslation(
        result: LightweightTranslator.TranslationResult,
        isFinal: Boolean,
    ) {
        if (isFinal && result.text.isBlank()) {
            stableTranslationPrefix.reset()
            translationResult = ""
            translationCandidate = ""
            translationNotice = getString(R.string.no_translation_result)
            return
        }
        if (!translationPresentationPolicy.shouldPresent(
                text = result.text,
                confidence = result.confidence,
                isFinal = isFinal,
            )
        ) return
        if (isFinal) {
            stableTranslationPrefix.reset()
            translationResult = result.text
            translationCandidate = ""
            translationNotice = ""
        } else {
            val stableState = stableTranslationPrefix.observe(result.text)
            translationResult = stableState.committedText
            translationCandidate = stableState.candidateText
            translationNotice = ""
        }
        if (
            translationPresentationPolicy.shouldAnnounce(isFinal) &&
            result.text != lastSpokenWord
        ) {
            speak(result.text)
            performTranslationFeedback()
            scheduleTranslationClear(result.text)
            lastSpokenWord = result.text
            lastSpeakTime = System.currentTimeMillis()
        }
    }

    private fun finishSequence() {
        val completedInput = sequenceBuffer.finish()
        lastSpokenWord = ""
        if (completedInput != null) {
            if (isProcessing) {
                pendingFinalInput = completedInput
            } else {
                runTranslation(completedInput, isFinal = true)
            }
        } else if (isProcessing) {
            finalizeActiveInference = true
        } else {
            lastProvisionalResult?.let { presentTranslation(it, isFinal = true) }
            lastProvisionalResult = null
        }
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
            val preview = Preview.Builder()
                .setTargetRotation(targetRotation)
                .build()
                .also { it.surfaceProvider = previewView.surfaceProvider }
            val capture = ImageCapture.Builder()
                .setTargetRotation(targetRotation)
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()
            imageCapture = capture
            val resolutionSelector = ResolutionSelector.Builder()
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(CAMERA_ANALYSIS_WIDTH, CAMERA_ANALYSIS_HEIGHT),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER,
                    )
                )
                .build()
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(resolutionSelector)
                .setTargetRotation(targetRotation)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also { it.setAnalyzer(cameraExecutor, frameAnalyzer) }
            try {
                cameraProvider.unbindAll()
                val useCaseGroup = UseCaseGroup.Builder()
                    .addUseCase(preview)
                    .addUseCase(capture)
                    .addUseCase(analysis)
                    .setViewPort(viewPort)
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
            override fun onError(e: ImageCaptureException) { Toast.makeText(baseContext, "Failed: ${e.message}", Toast.LENGTH_SHORT).show() }
            override fun onImageSaved(r: ImageCapture.OutputFileResults) { Toast.makeText(baseContext, "Saved: ${r.savedUri}", Toast.LENGTH_SHORT).show() }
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

    private fun durationToMillis(duration: String): Long {
        return when (duration) {
            "3s" -> 3000L
            "8s" -> 8000L
            else -> 5000L
        }
    }

    private fun scheduleTranslationClear(text: String) {
        val expectedText = text
        lifecycleScope.launch {
            delay(displayDurationMillis)
            if (translationResult == expectedText) {
                translationResult = ""
                translationCandidate = ""
            }
        }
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
        val languageTag = if (language == "zh") "zh" else "en"
        if (AppCompatDelegate.getApplicationLocales().toLanguageTags() != languageTag) {
            AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags(languageTag))
        }
    }

    private fun updateTtsLanguage(language: String) {
        val locale = if (language == "zh") Locale.SIMPLIFIED_CHINESE else Locale.ENGLISH
        tts?.setLanguage(locale)
    }

    private fun initTTS() { tts = TextToSpeech(this) { if (it == TextToSpeech.SUCCESS) tts?.setLanguage(Locale.getDefault()) } }
    private fun speak(t: String) { if (t.isNotEmpty()) tts?.speak(t, TextToSpeech.QUEUE_FLUSH, null, "ID") }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        if (::translator.isInitialized) translator.close()
        holisticLandmarkerHelper?.close()
        tts?.stop(); tts?.shutdown()
    }
}
