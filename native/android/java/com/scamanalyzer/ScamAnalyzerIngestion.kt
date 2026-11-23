package com.scamanalyzer

import android.content.Context
import android.content.Intent
import android.media.MediaRecorder
import android.net.Uri
import android.os.Environment
import android.telecom.CallScreeningService
import android.telecom.Call.Details
import android.accessibilityservice.AccessibilityService
import android.view.accessibility.AccessibilityEvent
import java.io.File
import java.util.concurrent.ConcurrentLinkedQueue

/**
 * Android ingestion adapters (architecture design notes section 1.1).
 *
 * Three compliant pathways for Android 10–16 (API 29–35+):
 *   1. Post-Call Recording & Transcript Watcher (FileObserver + READ_MEDIA_AUDIO)
 *   2. Pre-Call & In-Call Telecom Companion (CallScreeningService + InCallService)
 *   3. Live Audio Capture (AccessibilityService + VOICE_RECOGNITION / Speaker Loopback)
 *
 * Wire these into your Android app; they hand captured audio to the Python/Rust
 * core pipeline (via Chaquopy or a gRPC/WebSocket bridge to the local engine).
 */
object ScamAnalyzerIngestion {

    private val pendingAudio = ConcurrentLinkedQueue<Uri>()

    // ------------------------------------------------------------------
    // 1. Post-Call OEM Dialer Recording Watcher
    // ------------------------------------------------------------------
    class CallRecordingFileObserver(
        context: Context,
        watchDir: File,
        onRecording: (Uri) -> Unit
    ) : android.os.FileObserver(watchDir.absolutePath,
        android.os.FileObserver.CREATE or android.os.FileObserver.CLOSE_WRITE) {

        override fun onEvent(event: Int, path: String?) {
            if (path == null) return
            val file = File(watchDir, path)
            if (file.extension == "amr" || file.extension == "m4a" || file.extension == "wav") {
                val uri = Uri.fromFile(file)
                pendingAudio.offer(uri)
                onRecording(uri)
            }
        }
    }

    fun startCallRecordingWatcher(
        context: Context,
        watchDir: File = File(Environment.getExternalStorageDirectory(), "Recordings"),
        onRecording: (Uri) -> Unit
    ): CallRecordingFileObserver {
        val observer = CallRecordingFileObserver(context, watchDir, onRecording)
        observer.startWatching()
        return observer
    }

    // ------------------------------------------------------------------
    // 2. Telecom Companion — CallScreeningService
    // ------------------------------------------------------------------
    class ScamCallScreeningService : CallScreeningService() {
        override fun onScreenCall(callDetails: Details) {
            val number = callDetails.callAddress?.schemeSpecificPart ?: ""
            // Check network-level caller ID verification before the phone rings
            val verified = callDetails.callerNumberVerificationStatus
            if (!isContact(number) && verified != CallScreeningService.Call.Details.VERIFICATION_STATUS_VERIFIED) {
                // Reject/silence suspected spam and offer analysis
                rejectCall()
            }
        }

        private fun isContact(number: String): Boolean = false // query ContactsProvider

        private fun rejectCall() {
            // addDisallowedCallResponse or silence per telecom API
        }
    }

    // ------------------------------------------------------------------
    // 3. Live Audio Capture — AccessibilityService + Speaker Loopback
    // ------------------------------------------------------------------
    class ScamAccessibilityService : AccessibilityService() {
        override fun onAccessibilityEvent(event: AccessibilityEvent) {}
        override fun onInterrupt() {}

        /**
         * When the user taps a live-verification trigger during a suspicious call,
         * capture room audio via MediaRecorder (MIC source) at 16 kHz mono PCM.
         * Fallback when VOICE_RECOGNITION is restricted by the OEM.
         */
        fun startSpeakerphoneCapture(outputFile: File) {
            val recorder = MediaRecorder().apply {
                setAudioSource(MediaRecorder.AudioSource.MIC)
                setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
                setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
                setAudioSamplingRate(16000)
                setAudioChannels(1)
                setOutputFile(outputFile.absolutePath)
                prepare()
                start()
            }
            // recorder is stopped by the UI when the user ends the verification
        }
    }
}
