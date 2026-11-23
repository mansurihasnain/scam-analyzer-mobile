/**
 * Scam Analyzer Mobile — Real-Time Preventive App (React Native)
 *
 * Features:
 *   - Requests microphone permission on setup (iOS + Android)
 *   - Streams 16 kHz mono PCM audio chunks over WebSocket to the local
 *     Python inference server (src/realtime_server.py)
 *   - Receives real-time alerts (caution / critical / benign) and renders
 *       * a non-intrusive caution banner (fast path, medium risk)
 *       * a full-screen critical overlay with the cognitive explanation card
 *           (deep path, high risk) — preventive alert BEFORE the victim acts
 *   - Works with the four-stage gated pipeline: VAD turn detection → ASR →
 *       PII excision → semantic triage → Stage 4 SLM explainer
 */

import React, { useState, useEffect, useRef } from "react";
import {
  SafeAreaView,
  View,
  Text,
  TouchableOpacity,
  StyleSheet,
  Alert,
  Platform,
  StatusBar,
  Dimensions,
  Animated,
} from "react-native";
import Voice from "@react-native-voice/voice";
import AudioRecord from "react-native-audio-record";
import { check, request, PERMISSIONS, RESULTS } from "react-native-permissions";
import { WebSocket } from "react-native-ws";

const { width: SCREEN_WIDTH, height: SCREEN_HEIGHT } = Dimensions.get("window");

// WebSocket URL — point this at your Python server before building the app.
// Android emulator:  ws://10.0.2.2:8000/ws/analyze
// Physical device:   ws://<YOUR-PC-IP>:8000/ws/analyze
const WS_URL = "ws://<YOUR-PC-IP>:8000/ws/analyze";

const SAMPLE_RATE = 16000;
const CHUNK_MS = 200; // send every 200 ms

type AlertKind = "benign" | "caution" | "critical";

interface ScamAlert {
  kind: AlertKind;
  risk_score: number;
  verdict: string;
  phase: string;
  tactics: Array<{
    tactic: string;
    confidence: number;
    timestamp: string;
    quote: string;
    explanation: string;
  }>;
  explanation?: {
    tactics: Array<{
      tactic: string;
      confidence: number;
      timestamp: string;
      exact_quote: string;
      psychological_explanation: string;
    }>;
    reality_check_facts: string[];
    recommended_verification_steps: string[];
    threat_verdict: string;
  };
  deepfake?: { verdict: string | null; score: number | null };
  timestamp_ms: number;
}

export default function App() {
  const [permissionGranted, setPermissionGranted] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [alert, setAlert] = useState<ScamAlert | null>(null);
  const [status, setStatus] = useState("Requesting permissions…");
  const [rms, setRms] = useState(0);
  const wsRef = useRef<WebSocket | null>(null);
  const audioRef = useRef<any>(null);
  const alertAnim = useRef(new Animated.Value(0)).current;

  // ------------------------------------------------------------------
  // Permissions (asked during setup)
  // ------------------------------------------------------------------
  useEffect(() => {
    requestPermissions();
  }, []);

  const requestPermissions = async () => {
    try {
      if (Platform.OS === "android") {
        const status = await check(PERMISSIONS.ANDROID.RECORD_AUDIO);
        if (status !== RESULTS.GRANTED) {
          const result = await request(PERMISSIONS.ANDROID.RECORD_AUDIO);
          setPermissionGranted(result === RESULTS.GRANTED);
        } else {
          setPermissionGranted(true);
        }
      } else {
        // iOS
        const mic = await check(PERMISSIONS.IOS.MICROPHONE);
        const speech = await check(PERMISSIONS.IOS.SPEECH_RECOGNITION);
        if (mic !== RESULTS.GRANTED || speech !== RESULTS.GRANTED) {
          await request(PERMISSIONS.IOS.MICROPHONE);
          await request(PERMISSIONS.IOS.SPEECH_RECOGNITION);
        }
        setPermissionGranted(true);
      }
      setStatus("Permissions granted. Tap Start to monitor call.");
    } catch (e) {
      setStatus("Permission denied — real-time monitoring unavailable.");
      console.error(e);
    }
  };

  // ------------------------------------------------------------------
  // WebSocket connection to Python streaming server
  // ------------------------------------------------------------------
  useEffect(() => {
    if (!permissionGranted) return;

    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => {
      setStatus("Connected. Monitoring call audio…");
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.cmd === "stats") return;
        handleAlert(msg as ScamAlert);
      } catch (e) {
        console.error("WS parse error", e);
      }
    };

    ws.onerror = (e) => {
      setStatus("WebSocket error — is the Python server running?");
      console.error(e);
    };

    ws.onclose = () => {
      setStatus("Disconnected from analysis server.");
    };

    return () => {
      ws.close();
    };
  }, [permissionGranted]);

  // ------------------------------------------------------------------
  // Audio capture → stream PCM chunks to server
  // ------------------------------------------------------------------
  useEffect(() => {
    if (!isListening || !permissionGranted) return;

    AudioRecord.set(AudioRecord.OPTIONS.SAMPLE_RATE, SAMPLE_RATE);
    AudioRecord.set(AudioRecord.OPTIONS.CHANNELS, 1);
    AudioRecord.set(AudioRecord.OPTIONS.AUDIO_SOURCE, AudioRecord.SOURCE.MIC);
    AudioRecord.set(AudioRecord.OPTIONS.FORMAT, AudioRecord.FORMAT.PCM_16BIT);

    AudioRecord.start();
    setStatus("Listening to call…");

    const interval = setInterval(async () => {
      if (!isListening) return;
      try {
        const buffer = await AudioRecord.getBuffer();
        if (buffer && buffer.length > 0) {
          // Convert Int16Array → Float32Array normalized [-1, 1]
          const int16 = new Int16Array(buffer);
          const float32 = new Float32Array(int16.length);
          for (let i = 0; i < int16.length; i++) {
            float32[i] = int16[i] / 32768;
          }
          // Compute RMS for visual meter
          let sum = 0;
          for (let i = 0; i < float32.length; i++) sum += float32[i] * float32[i];
          const meter = Math.sqrt(sum / float32.length);
          setRms(meter);

          if (wsRef.current?.readyState === WebSocket.OPEN) {
            wsRef.current.send(float32);
          }
        }
      } catch (e) {
        // ignore transient read errors
      }
    }, CHUNK_MS);

    return () => {
      clearInterval(interval);
      AudioRecord.stop();
    };
  }, [isListening, permissionGranted]);

  // ------------------------------------------------------------------
  // Alert handling
  // ------------------------------------------------------------------
  const handleAlert = (a: ScamAlert) => {
    setAlert(a);
    // Animate alert appearance
    alertAnim.setValue(0);
    Animated.timing(alertAnim, {
      toValue: 1,
      duration: 300,
      useNativeDriver: true,
    }).start();

    if (a.kind === "critical") {
      Alert.alert(
        "🚨 SCAM ALERT",
        `${a.verdict}\n\n${a.explanation?.threat_verdict || ""}`,
        [
          { text: "I understand", style: "cancel" },
        ],
      );
    } else if (a.kind === "caution") {
      setStatus(`Caution: ${a.verdict}`);
    } else {
      setStatus("Call appears benign.");
    }
  };

  const startListening = () => {
    setIsListening(true);
    setAlert(null);
    setStatus("Listening to call…");
  };

  const stopListening = () => {
    setIsListening(false);
    setStatus("Stopped.");
  };

  const clearAlert = () => setAlert(null);

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="dark-content" />

      {/* Header */}
      <View style={styles.header}>
        <Text style={styles.headerTitle}>🛡️ Scam Analyzer</Text>
        <Text style={styles.statusText}>{status}</Text>
      </View>

      {/* Permission prompt */}
      {!permissionGranted && (
        <View style={styles.permissionCard}>
          <Text style={styles.permissionTitle}>
            Microphone permission required
          </Text>
          <Text style={styles.permissionSub}>
            The app listens to the ongoing call audio (locally, on-device) to
            detect social-engineering tactics in real time. Nothing is uploaded
            to the cloud.
          </Text>
          <TouchableOpacity style={styles.btnPrimary} onPress={requestPermissions}>
            <Text style={styles.btnText}>Grant Microphone Permission</Text>
          </TouchableOpacity>
        </View>
      )}

      {/* Live meter */}
      {permissionGranted && (
        <View style={styles.meterCard}>
          <Text style={styles.meterLabel}>Live audio level</Text>
          <View style={styles.meterTrack}>
            <Animated.View
              style={[
                styles.meterFill,
                { width: Math.min(rms * 400, 100), opacity: alertAnim },
              ]}
            />
          </View>
          <Text style={styles.rmsText}>{(rms * 100).toFixed(1)}%</Text>
        </View>
      )}

      {/* Controls */}
      {permissionGranted && (
        <View style={styles.controls}>
          <TouchableOpacity
            style={[styles.btn, isListening ? styles.btnActive : styles.btnInactive]}
            onPress={isListening ? stopListening : startListening}
          >
            <Text style={styles.btnText}>
              {isListening ? "⏹ Stop Monitoring" : "▶ Start Monitoring Call"}
            </Text>
          </TouchableOpacity>
        </View>
      )}

      {/* CAUTION BANNER — fast path, medium risk (non-intrusive) */}
      {alert && alert.kind === "caution" && (
        <Animated.View style={[styles.alertBanner, { opacity: alertAnim }]}>
          <Text style={styles.alertText}>⚠️ {alert.verdict}</Text>
          <Text style={styles.alertSub}>
            Risk {alert.risk_score}/100 — verify before sharing any OTP or money.
          </Text>
          <TouchableOpacity style={styles.alertClose} onPress={clearAlert}>
            <Text style={styles.alertCloseText}>Dismiss</Text>
          </TouchableOpacity>
        </Animated.View>
      )}

      {/* CRITICAL OVERLAY — deep path, high risk (preventive full-screen alert) */}
      {alert && alert.kind === "critical" && (
        <Animated.View style={[styles.criticalOverlay, { opacity: alertAnim }]}>
          <View style={styles.criticalCard}>
            <Text style={styles.criticalTitle}>🚨 SCAM DETECTED</Text>
            <Text style={styles.criticalVerdict}>{alert.verdict}</Text>
            <Text style={styles.criticalRisk}>
              Risk Score: {alert.risk_score} / 100
            </Text>

            {alert.explanation && (
              <View style={styles.tacticsBox}>
                <Text style={styles.tacticsTitle}>Tactics detected:</Text>
                {alert.explanation.tactics.map((t, i) => (
                  <View key={i} style={styles.tacticRow}>
                    <Text style={styles.tacticName}>{t.tactic}</Text>
                    <Text style={styles.tacticConf}>({Math.round(t.confidence * 100)}%)</Text>
                  </View>
                ))}
                <Text style={styles.tacticsSub}>
                  "{
                    alert.explanation.tactics[0]?.exact_quote ||
                    alert.tactics[0]?.quote
                  }"
                </Text>
              </View>
            )}

            <View style={styles.realityBox}>
              <Text style={styles.sectionTitle}>Reality check:</Text>
              {alert.explanation?.reality_check_facts?.map((f, i) => (
                <Text key={i} style={styles.realityFact}>
                  • {f}
                </Text>
              ))}
            </View>

            <View style={styles.stepsBox}>
              <Text style={styles.sectionTitle}>Do this now:</Text>
              {alert.explanation?.recommended_verification_steps?.map((s, i) => (
                <Text key={i} style={styles.stepText}>
                  • {s}
                </Text>
              ))}
            </View>

            {alert.deepfake && alert.deepfake.verdict && (
              <View style={styles.deepfakeBox}>
                <Text style={styles.deepfakeText}>
                  🎙 Acoustic forensics: {alert.deepfake.verdict} voice
                  (score: {(alert.deepfake.score || 0).toFixed(2)})
                </Text>
              </View>
            )}

            <TouchableOpacity style={styles.btnDismiss} onPress={clearAlert}>
              <Text style={styles.btnDismissText}>I Understood — Dismiss Alert</Text>
            </TouchableOpacity>
          </View>
        </Animated.View>
      )}

      {/* BENIGN */}
      {alert && alert.kind === "benign" && (
        <View style={styles.benignBanner}>
          <Text style={styles.benignText}>✅ {alert.verdict}</Text>
        </View>
      )}
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: "#f9fafb",
    paddingTop: 10,
  },
  header: {
    paddingHorizontal: 20,
    paddingBottom: 12,
  },
  headerTitle: {
    fontSize: 24,
    fontWeight: "800",
    color: "#111827",
  },
  statusText: {
    fontSize: 13,
    color: "#6b7280",
    marginTop: 4,
  },

  permissionCard: {
    marginHorizontal: 24,
    marginVertical: 16,
    padding: 20,
    backgroundColor: "#fffbeb",
    borderRadius: 12,
    borderLeftWidth: 4,
    borderLeftColor: "#d97706",
  },
  permissionTitle: {
    fontSize: 16,
    fontWeight: "700",
    color: "#92400e",
    marginBottom: 6,
  },
  permissionSub: {
    fontSize: 13,
    color: "#78350f",
    lineHeight: 20,
    marginBottom: 14,
  },
  btnPrimary: {
    backgroundColor: "#d97706",
    paddingVertical: 12,
    borderRadius: 8,
    alignItems: "center",
  },
  btnText: {
    color: "#fff",
    fontWeight: "700",
    fontSize: 15,
  },

  meterCard: {
    marginHorizontal: 24,
    marginVertical: 10,
    padding: 16,
    backgroundColor: "#fff",
    borderRadius: 12,
    borderWidth: 1,
    borderColor: "#e5e7eb",
  },
  meterLabel: {
    fontSize: 13,
    color: "#6b7280",
    marginBottom: 8,
  },
  meterTrack: {
    height: 8,
    backgroundColor: "#e5e7eb",
    borderRadius: 4,
    overflow: "hidden",
    marginBottom: 6,
  },
  meterFill: {
    height: 8,
    backgroundColor: "#10b981",
    borderRadius: 4,
  },
  rmsText: {
    fontSize: 12,
    color: "#6b7280",
    alignSelf: "flex-end",
  },

  controls: {
    marginHorizontal: 24,
    marginBottom: 12,
  },
  btn: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    paddingVertical: 16,
    borderRadius: 12,
    minHeight: 56,
  },
  btnActive: {
    backgroundColor: "#dc2626",
  },
  btnInactive: {
    backgroundColor: "#10b981",
  },

  alertBanner: {
    marginHorizontal: 16,
    marginVertical: 8,
    padding: 14,
    backgroundColor: "#fef3c7",
    borderRadius: 10,
    borderLeftWidth: 4,
    borderLeftColor: "#d97706",
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
  },
  alertText: {
    fontSize: 15,
    fontWeight: "700",
    color: "#92400e",
  },
  alertSub: {
    fontSize: 12,
    color: "#78350f",
    marginTop: 2,
  },
  alertClose: {
    marginLeft: 12,
    padding: 4,
  },
  alertCloseText: {
    fontSize: 12,
    color: "#92400e",
    fontWeight: "700",
  },

  criticalOverlay: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: "rgba(0,0,0,0.55)",
    justifyContent: "center",
    alignItems: "center",
    padding: 20,
    zIndex: 1000,
  },
  criticalCard: {
    backgroundColor: "#fff",
    borderRadius: 16,
    padding: 24,
    maxHeight: SCREEN_HEIGHT * 0.85,
  },
  criticalTitle: {
    fontSize: 22,
    fontWeight: "800",
    color: "#dc2626",
    textAlign: "center",
    marginBottom: 4,
  },
  criticalVerdict: {
    fontSize: 17,
    fontWeight: "700",
    color: "#111827",
    textAlign: "center",
    marginBottom: 8,
  },
  criticalRisk: {
    fontSize: 15,
    color: "#dc2626",
    textAlign: "center",
    marginBottom: 16,
    fontWeight: "700",
  },
  tacticsBox: {
    backgroundColor: "#fef2f2",
    borderRadius: 10,
    padding: 14,
    marginBottom: 14,
  },
  tacticsTitle: {
    fontSize: 14,
    fontWeight: "700",
    color: "#991b1b",
    marginBottom: 8,
  },
  tacticRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    marginBottom: 4,
  },
  tacticName: {
    fontSize: 13,
    color: "#111827",
  },
  tacticConf: {
    fontSize: 13,
    color: "#dc2626",
    fontWeight: "700",
  },
  tacticsSub: {
    fontSize: 13,
    fontStyle: "italic",
    color: "#7f1d1d",
    marginTop: 8,
  },
  realityBox: {
    marginBottom: 14,
  },
  stepsBox: {
    marginBottom: 14,
  },
  sectionTitle: {
    fontSize: 14,
    fontWeight: "700",
    color: "#111827",
    marginBottom: 6,
  },
  realityFact: {
    fontSize: 13,
    color: "#374151",
    marginBottom: 4,
  },
  stepText: {
    fontSize: 13,
    color: "#374151",
    marginBottom: 4,
  },
  deepfakeBox: {
    backgroundColor: "#eff6ff",
    borderRadius: 8,
    padding: 10,
    marginBottom: 16,
    alignItems: "center",
  },
  deepfakeText: {
    fontSize: 13,
    color: "#1e40af",
    fontWeight: "600",
  },
  btnDismiss: {
    backgroundColor: "#dc2626",
    paddingVertical: 14,
    borderRadius: 10,
    alignItems: "center",
    marginTop: 8,
  },
  btnDismissText: {
    color: "#fff",
    fontWeight: "700",
    fontSize: 15,
  },

  benignBanner: {
    marginHorizontal: 16,
    marginVertical: 8,
    padding: 14,
    backgroundColor: "#d1fae5",
    borderRadius: 10,
    borderLeftWidth: 4,
    borderLeftColor: "#10b981",
  },
  benignText: {
    fontSize: 14,
    fontWeight: "700",
    color: "#065f46",
  },
});
