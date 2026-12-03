# Keep line numbers and source file names for crash diagnostics
-keepattributes SourceFile,LineNumberTable
-keepattributes Signature,*Annotation*,EnclosingMethod,InnerClasses

# Gson models & serialized DTOs
-keep class com.example.srt_app.data.User { *; }
-keep class com.example.srt_app.data.UserProfile { *; }
-keep class com.example.srt_app.data.AuthData { *; }
-keep class com.example.srt_app.utils.UserSettings { *; }
-keep class com.example.srt_app.ml.SentenceTranslationConfig { *; }
-keepclasseswithmembers class * {
    @com.google.gson.annotations.SerializedName <fields>;
}

# ONNX Runtime Mobile JNI bindings
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# MediaPipe Tasks Vision & Protobuf reflection
-keep class com.google.mediapipe.** { *; }
-dontwarn com.google.mediapipe.**
-keep class com.google.protobuf.** { *; }
-dontwarn com.google.protobuf.**

# Aliyun OSS SDK
-keep class com.alibaba.sdk.android.oss.** { *; }
-dontwarn com.alibaba.sdk.android.oss.**
-dontwarn okio.**
-dontwarn javax.annotation.**

# Room entities and DAOs
-keep class * extends androidx.room.RoomDatabase
-keep @androidx.room.Entity class *
-dontwarn androidx.room.paging.**

# Lottie animations
-keep class com.airbnb.lottie.** { *; }
