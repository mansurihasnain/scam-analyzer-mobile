package com.scamanalyzer

import android.app.Notification
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat

/**
 * Foreground service that owns the analysis pipeline lifecycle.
 *
 * On Android, the Python/Rust inference core is invoked here (via Chaquopy
 * embedded Python, or a gRPC/WebSocket bridge to a local Rust core). Stage 4
 * (SLM explainer) runs only when Stage 3 escalates (tau >= 0.70), keeping
 * active RAM within the 272–687 MB Phase-1 budget (architecture design notes).
 */
class ScamAnalyzerPipelineService : Service() {

    private var pipeline: Any? = null // placeholder for the bound engine

    override fun onCreate() {
        super.onCreate()
        startForeground(
            1,
            NotificationCompat.Builder(this, "scam_analyzer_channel")
                .setContentTitle("Scam Analyzer")
                .setContentText("Monitoring calls locally")
                .setSmallIcon(android.R.drawable.ic_dialog_alert)
                .build()
        )
        // Initialize the native/Rust core pipeline here
        // pipeline = ScamAnalyzerEngine.init(context = this)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val uri = intent?.data
        if (uri != null) {
            // A post-call recording arrived from the ingestion watcher
            analyzeRecording(uri)
        }
        return START_STICKY
    }

    private fun analyzeRecording(uri: android.net.Uri) {
        // 1. Decode to 16 kHz mono PCM (ExoPlayer / MediaExtractor)
        // 2. Call the pipeline: four-stage gated funnel
        // 3. Post result to the UI via a callback / broadcast
        val result = runAnalysis(uri)
        notifyResult(result)
    }

    private fun runAnalysis(uri: android.net.Uri): ScamAnalyzerResult {
        // TODO: bind to the Python/Rust core (Chaquopy / gRPC / WebSocket)
        return ScamAnalyzerResult(
            overallRiskScore = 0,
            threatVerdict = "Analysis pending",
            phase = "fast_path",
            escalated = false,
            deepfakeVerdict = null,
            deepfakeScore = null,
            tactics = emptyList(),
            realityChecks = emptyList(),
            verificationSteps = emptyList(),
            rawJson = "{}"
        )
    }

    private fun notifyResult(result: ScamAnalyzerResult) {
        val intent = Intent(this, ScamAnalyzerResultActivity::class.java).apply {
            putExtra("result_json", result.rawJson)
        }
        val pi = PendingIntent.getActivity(this, 0, intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
        NotificationManagerCompat.from(this).notify(
            2,
            NotificationCompat.Builder(this, "scam_analyzer_channel")
                .setContentTitle(result.threatVerdict)
                .setContentText("Risk: ${result.overallRiskScore}/100")
                .setContentIntent(pi)
                .setAutoCancel(true)
                .setSmallIcon(android.R.drawable.ic_dialog_alert)
                .build()
        )
    }

    override fun onBind(intent: Intent?): IBinder? = null
}

class ScamAnalyzerResultActivity : androidx.appcompat.app.AppCompatActivity() {
    override fun onCreate(savedInstanceState: android.os.Bundle?) {
        super.onCreate(savedInstanceState)
        // render the Cognitive Explanation Card from result_json
    }
}
