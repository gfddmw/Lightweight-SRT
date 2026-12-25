plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("com.google.devtools.ksp")
}

// Private Debug builds may explicitly import an external, temporary configuration file.
// No default secret source; ordinary builds remove any previous private bootstrap asset.
val sentenceBootstrapAssets = layout.buildDirectory.dir("generated/localSentenceBootstrap/assets")
val prepareSentenceBootstrap by tasks.registering {
    val sourcePath = providers.gradleProperty("srtSentenceBootstrapFile")
    outputs.dir(sentenceBootstrapAssets)
    doNotTrackState("Local installation credentials must not enter the build cache")
    doLast {
        val destination = sentenceBootstrapAssets.get().file("sentence_translation_bootstrap.json").asFile
        destination.parentFile.mkdirs()
        if (sourcePath.isPresent) {
            val sourceFile = file(sourcePath.get())
            require(sourceFile.isFile) { "The external sentence bootstrap file is missing" }
            sourceFile.copyTo(destination, overwrite = true)
        } else {
            check(!destination.exists() || destination.delete()) {
                "Unable to remove the previous private sentence bootstrap asset"
            }
        }
    }
}

android {
    // ... (rest of android block)
    namespace = "com.example.srt_app"
    compileSdk = 35

    val enableAbiSplits = providers.gradleProperty("srtEnableAbiSplits").orNull == "true"
    val includeEmulatorAbis = providers.gradleProperty("srtIncludeEmulatorAbis").orNull == "true"
    val appVersionCode = providers.gradleProperty("srtVersionCode").orNull?.toIntOrNull() ?: 90
    val appVersionName = providers.gradleProperty("srtVersionName").orNull?.takeIf { it.isNotBlank() } ?: "0.9.0"
    val cloudApiBaseUrl = providers.gradleProperty("srtCloudApiBaseUrl").orNull?.trim().orEmpty()
    val cloudAccountEnabled = (providers.gradleProperty("srtCloudAccountEnabled").orNull == "true") &&
        cloudApiBaseUrl.startsWith("https://")
    val ossBucket = providers.gradleProperty("srtOssBucket").orNull?.trim().orEmpty()
    val ossEndpoint = providers.gradleProperty("srtOssEndpoint").orNull?.trim().orEmpty()

    fun String.asBuildConfigString(): String =
        "\"" + replace("\\", "\\\\").replace("\"", "\\\"") + "\""

    defaultConfig {
        applicationId = "com.example.srt_app"
        minSdk = 24
        targetSdk = 34
        versionCode = appVersionCode
        versionName = appVersionName

        buildConfigField("boolean", "SRT_CLOUD_ACCOUNT_ENABLED", cloudAccountEnabled.toString())
        buildConfigField("String", "SRT_CLOUD_API_BASE_URL", cloudApiBaseUrl.asBuildConfigString())
        buildConfigField("String", "SRT_OSS_BUCKET", ossBucket.asBuildConfigString())
        buildConfigField("String", "SRT_OSS_ENDPOINT", ossEndpoint.asBuildConfigString())

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        if (!enableAbiSplits) {
            ndk {
                abiFilters += listOf("arm64-v8a", "armeabi-v7a")
                if (includeEmulatorAbis) {
                    abiFilters += "x86_64"
                }
            }
        }
    }

    splits {
        abi {
            isEnable = enableAbiSplits
            reset()
            include("arm64-v8a", "armeabi-v7a")
            isUniversalApk = true
        }
    }

    androidResources {
        // Keep model binaries uncompressed so ONNX Runtime & MediaPipe can mmap directly from APK.
        noCompress += listOf("onnx", "task")
    }

    flavorDimensions += "frontEnd"
    productFlavors {
        create("threeTasks") {
            dimension = "frontEnd"
        }
        create("holisticCanary") {
            dimension = "frontEnd"
            isDefault = true
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
            excludes += "/lib/mips/*.so"
            excludes += "/lib/mips64/*.so"
        }
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    kotlinOptions {
        jvmTarget = "11"
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    sourceSets.getByName("debug").assets.srcDir(sentenceBootstrapAssets)
}

tasks.matching { it.name.startsWith("merge") && it.name.endsWith("DebugAssets") }.configureEach {
    dependsOn(prepareSentenceBootstrap)
}

tasks.withType<Test>().configureEach {
    // This cross-language contract lives outside Gradle's ordinary resources.
    inputs.file(rootProject.file("../data/contracts/sentence-critical-cases.json"))
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation(platform("androidx.compose:compose-bom:2024.09.00"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("com.airbnb.android:lottie-compose:6.7.1")
    implementation("androidx.camera:camera-core:1.4.0")
    implementation("androidx.camera:camera-camera2:1.4.0")
    implementation("androidx.camera:camera-lifecycle:1.4.0")
    implementation("androidx.camera:camera-view:1.4.0")

    // DataStore
    implementation("androidx.datastore:datastore-preferences:1.1.1")

    // Security
    implementation("androidx.security:security-crypto:1.1.0-alpha06")

    // MediaPipe front ends stay variant-isolated until the P0 Oracle gate is met.
    "threeTasksImplementation"("com.google.mediapipe:tasks-vision:0.10.14")
    "holisticCanaryImplementation"("com.google.mediapipe:tasks-vision:1.0.0") {
        exclude(group = "com.google.protobuf", module = "protobuf-javalite")
    }
    "holisticCanaryImplementation"("com.google.protobuf:protobuf-java:3.25.5")

    // Room
    val roomVersion = "2.6.1"
    implementation("androidx.room:room-runtime:$roomVersion")
    implementation("androidx.room:room-ktx:$roomVersion")
    ksp("androidx.room:room-compiler:$roomVersion")

    // Coil
    implementation("io.coil-kt:coil-compose:2.6.0")

    // Networking & JSON
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("com.google.code.gson:gson:2.10.1")

    // On-device inference runtime (ONNX Runtime Mobile only)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")

    // Aliyun OSS
    implementation("com.aliyun.dpa:oss-android-sdk:2.9.19")

    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.7.0")
    androidTestImplementation(platform("androidx.compose:compose-bom:2024.09.00"))
    androidTestImplementation("androidx.compose.ui:ui-test-junit4")
    debugImplementation("androidx.compose.ui:ui-tooling")
    debugImplementation("androidx.compose.ui:ui-test-manifest")
}
