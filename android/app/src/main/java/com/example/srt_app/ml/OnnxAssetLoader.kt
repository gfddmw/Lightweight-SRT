package com.example.srt_app.ml

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.security.MessageDigest

/**
 * Shared zero-copy mmap & verified staging loader for bundled ONNX Runtime assets.
 *
 * Prefers read-only mmap directly from uncompressed (`noCompress`) APK assets so multi-MB
 * model binaries are never duplicated into `filesDir`, with optional zero-cost byte-length
 * verification and automatic SHA-256 verified file staging fallback.
 */
internal object OnnxAssetLoader {
    private const val TAG = "OnnxAssetLoader"
    private const val STREAM_BUFFER_BYTES = 64 * 1024

    fun tryMapUncompressedAsset(
        context: Context,
        assetName: String,
        expectedBytes: Long? = null,
    ): ByteBuffer? = runCatching {
        context.assets.openFd(assetName).use { afd ->
            if (expectedBytes != null && afd.declaredLength != expectedBytes) {
                Log.w(
                    TAG,
                    "Asset $assetName declared length mismatch: expected=$expectedBytes actual=${afd.declaredLength}",
                )
                return@runCatching null
            }
            FileInputStream(afd.fileDescriptor).use { fis ->
                fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
            }
        }
    }.getOrNull()

    fun prepareAssetFile(
        context: Context,
        assetName: String,
        expectedHash: String?,
        expectedBytes: Long? = null,
    ): String {
        val file = File(context.filesDir, assetName)
        val versionFile = File(context.filesDir, "$assetName.sha256")
        val cachedHash = runCatching {
            if (versionFile.isFile) versionFile.readText(Charsets.UTF_8).trim() else null
        }.getOrNull()
        val sizeValid = file.isFile && file.length() > 0L && (expectedBytes == null || file.length() == expectedBytes)
        if (sizeValid && expectedHash != null && cachedHash == expectedHash) {
            return file.absolutePath
        }
        val tmp = File(context.filesDir, "$assetName.tmp")
        val digest = MessageDigest.getInstance("SHA-256")
        var writtenBytes = 0L
        context.assets.open(assetName).use { input ->
            FileOutputStream(tmp, false).use { output ->
                val buf = ByteArray(STREAM_BUFFER_BYTES)
                while (true) {
                    val read = input.read(buf)
                    if (read < 0) break
                    if (read > 0) {
                        digest.update(buf, 0, read)
                        output.write(buf, 0, read)
                        writtenBytes += read
                    }
                }
            }
        }
        if (expectedBytes != null && writtenBytes != expectedBytes) {
            tmp.delete()
            error("ONNX asset $assetName size mismatch: expected=$expectedBytes actual=$writtenBytes")
        }
        val actualHash = digest.digest().joinToString("") { "%02x".format(it) }
        if (expectedHash != null && actualHash != expectedHash) {
            tmp.delete()
            error("ONNX asset $assetName SHA-256 mismatch")
        }
        if (file.exists() && !file.delete()) {
            tmp.delete()
            error("Unable to replace staged ONNX asset $assetName")
        }
        check(tmp.renameTo(file)) { "Unable to stage ONNX asset $assetName" }
        if (expectedHash != null) versionFile.writeText(expectedHash, Charsets.UTF_8)
        return file.absolutePath
    }
}
