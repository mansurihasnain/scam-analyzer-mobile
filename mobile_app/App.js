/**
 * Scam Analyzer Mobile — Real-Time Preventive App (React Native)
 *
 * Features:
 *   - Requests microphone / notification permissions on Android & iOS
 *   - Captures 16 kHz mono 16-bit PCM via react-native-audio-record and streams
 *     normalized Float32Array PCM buffers over built-in WebSocket
 *   - Configurable inference server URL (Emulator / LAN PC) + Demo Mode toggle
 *   - Renders non-intrusive caution banners (fast path) and full-screen
 *     cognitive explanation cards (deep path) with turn history
 */

import React, { useState, useEffect, useRef, useCallback } from "react";
import {
  SafeAreaView,
  ScrollView,
  View,
  Text,
  TextInput,
  TouchableOpacity,
  Switch,
  StyleSheet,
  Alert,
  Platform,
  StatusBar,
  Dimensions,
  Animated,
} from "react-native";
import { Buffer } from "buffer";
import AudioRecord from "react-native-audio-record";
import { check, request, PERMISSIONS, RESULTS } from "react-native-permissions";

const { height: SCREEN_HEIGHT } = Dimensions.get("window");

// Default WebSocket URL (override directly in the app UI before connecting):
// Android emulator -> ws://10.0.2.2:8000/ws/analyze
// Physical phone   -> ws://<YOUR-PC-IP>:8000/ws/analyze
const DEFAULT_WS_URL =
  Platform.OS === "android"
    ? "ws://10.0.2.2:8000/ws/analyze"
    : "ws://localhost:8000/ws/analyze";

const SAMPLE_RATE = 16000;

function decodeBase64Pcm16ToFloat32(base64Chunk) {
  const bytes = Buffer.from(base64Chunk, "base64");
  const sampleCount = Math.floor(bytes.length / 2);
  const float32 = new Float32Array(sampleCount);
  let sumSq = 0;
  for (let i = 0; i < sampleCount; i++) {
    const sample = bytes.readInt16LE(i * 2) / 32768.0;
    float32[i] = sample;
    sumSq += sample * sample;
  }
  const rms = sampleCount > 0 ? Math.sqrt(sumSq / sampleCount) : 0;
  return { float32, rms };
}

export default function App() {
  const [permissionGranted, setPermissionGranted] = useState(false);
  const [wsUrl, setWsUrl] = useState(DEFAULT_WS_URL);
  const [wsConnected, setWsConnected] = useState(false);
  const [demoMode, setDemoMode] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [alert, setAlert] = useState(null);
  const [history, setHistory] = useState([]);
  const [status, setStatus] = useState("Requesting permissions…");
  const [rms, setRms] = useState(0);

  const wsRef = useRef(null);
  const audioListenerRef = useRef(null);
  const alertAnim = useRef(new Animated.Value(0)).current;

  const requestPermissions = useCallback(async () => {
    try {
      if (Platform.OS === "android") {
        let mic = await check(PERMISSIONS.ANDROID.RECORD_AUDIO);
        if (mic !== RESULTS.GRANTED) {
          mic = await request(PERMISSIONS.ANDROID.RECORD_AUDIO);
        }
        if (Platform.Version >= 33 && PERMISSIONS.ANDROID.POST_NOTIFICATIONS) {
          const notif = await check(PERMISSIONS.ANDROID.POST_NOTIFICATIONS);
          if (notif !== RESULTS.GRANTED) {
            await request(PERMISSIONS.ANDROID.POST_NOTIFICATIONS);
          }
        }
        const ok = mic === RESULTS.GRANTED;
        setPermissionGranted(ok);
        setStatus(
          ok
            ? "Permissions granted. Connect & tap Start Monitoring Call."
            : "Microphone permission denied."
        );
      } else {
        let mic = await check(PERMISSIONS.IOS.MICROPHONE);
        if (mic !== RESULTS.GRANTED) {
          mic = await request(PERMISSIONS.IOS.MICROPHONE);
        }
        const ok = mic === RESULTS.GRANTED;
        setPermissionGranted(ok);
        setStatus(
          ok
            ? "Permissions granted. Connect & tap Start Monitoring Call."
            : "Microphone permission denied."
        );
      }
    } catch (e) {
      setStatus("Permission check failed — monitoring unavailable.");
      console.error(e);
    }
  }, []);

  useEffect(() => {
    requestPermissions();
  }, [requestPermissions]);

  const handleIncomingAlert = useCallback(
    (incoming) => {
      setAlert(incoming);
      setHistory((prev) => [incoming, ...prev].slice(0, 10));

      alertAnim.setValue(0);
      Animated.timing(alertAnim, {
        toValue: 1,
        duration: 260,
        useNativeDriver: true,
      }).start();

      if (incoming.kind === "critical") {
        Alert.alert(
          "SCAM ALERT",
          `${incoming.verdict}\nRisk Score: ${incoming.risk_score}/100`,
          [{ text: "View Details", style: "cancel" }]
        );
      } else if (incoming.kind === "caution") {
        setStatus(`Caution (${incoming.risk_score}/100): ${incoming.verdict}`);
      } else {
        setStatus("Monitoring call — no scam tactics detected.");
      }
    },
    [alertAnim]
  );

  const connectWebSocket = useCallback(() => {
    if (wsRef.current) {
      try {
        wsRef.current.close();
      } catch (e) {
        // ignore
      }
    }

    const ws = new WebSocket(wsUrl.trim());
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;

    ws.onopen = () => {
      setWsConnected(true);
      setStatus("Connected to analysis server.");
      try {
        ws.send(JSON.stringify({ cmd: "config", demo_mode: demoMode }));
      } catch (e) {
        // ignore
      }
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.cmd) return;
        handleIncomingAlert(msg);
      } catch (e) {
        console.error("WS parse error", e);
      }
    };

    ws.onerror = () => {
      setWsConnected(false);
      setStatus("WebSocket error — verify server IP and port.");
    };

    ws.onclose = () => {
      setWsConnected(false);
      setStatus("Disconnected from analysis server.");
    };
  }, [wsUrl, demoMode, handleIncomingAlert]);

  useEffect(() => {
    if (!permissionGranted) return;
    connectWebSocket();
    return () => {
      if (wsRef.current) {
        try {
          wsRef.current.close();
        } catch (e) {
          // ignore
        }
      }
    };
  }, [permissionGranted, connectWebSocket]);

  const toggleDemoMode = (value) => {
    setDemoMode(value);
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ cmd: "config", demo_mode: value }));
    }
  };

  useEffect(() => {
    if (!isListening || !permissionGranted) return;

    AudioRecord.init({
      sampleRate: SAMPLE_RATE,
      channels: 1,
      bitsPerSample: 16,
      audioSource: 6, // VOICE_RECOGNITION (clean mic capture)
      wavFile: "scam_analyzer_capture.wav",
    });

    audioListenerRef.current = AudioRecord.on("data", (base64Chunk) => {
      if (!base64Chunk) return;
      const { float32, rms: level } = decodeBase64Pcm16ToFloat32(base64Chunk);
      setRms(level);
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.send(float32.buffer);
      }
    });

    AudioRecord.start();
    setStatus("Listening to speakerphone audio…");

    return () => {
      try {
        if (audioListenerRef.current && audioListenerRef.current.remove) {
          audioListenerRef.current.remove();
        }
        AudioRecord.stop();
      } catch (e) {
        // ignore stop errors on teardown
      }
      setRms(0);
    };
  }, [isListening, permissionGranted]);

  const startListening = () => {
    if (!wsConnected) {
      connectWebSocket();
    }
    setAlert(null);
    setIsListening(true);
  };

  const stopListening = () => {
    setIsListening(false);
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ cmd: "finish" }));
    }
    setStatus("Stopped monitoring.");
  };

  const meterPercent = `${Math.min(Math.round(rms * 400), 100)}%`;

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="dark-content" />

      <ScrollView contentContainerStyle={styles.scrollContent}>
        {/* Header */}
        <View style={styles.header}>
          <View style={styles.headerRow}>
            <Text style={styles.headerTitle}>Scam Analyzer</Text>
            <View
              style={[
                styles.badge,
                wsConnected ? styles.badgeOnline : styles.badgeOffline,
              ]}
            >
              <Text style={styles.badgeText}>
                {wsConnected ? "Connected" : "Offline"}
              </Text>
            </View>
          </View>
          <Text style={styles.statusText}>{status}</Text>
        </View>

        {/* Server configuration */}
        <View style={styles.card}>
          <Text style={styles.cardLabel}>Inference Server WebSocket URL</Text>
          <TextInput
            style={styles.input}
            value={wsUrl}
            onChangeText={setWsUrl}
            autoCapitalize="none"
            autoCorrect={false}
            editable={!isListening}
            placeholder="ws://192.168.1.10:8000/ws/analyze"
          />
          <View style={styles.rowBetween}>
            <TouchableOpacity
              style={styles.btnSecondary}
              onPress={connectWebSocket}
              disabled={isListening}
            >
              <Text style={styles.btnSecondaryText}>Reconnect</Text>
            </TouchableOpacity>
            <View style={styles.switchRow}>
              <Text style={styles.switchLabel}>Demo script mode</Text>
              <Switch value={demoMode} onValueChange={toggleDemoMode} />
            </View>
          </View>
        </View>

        {/* Permission prompt */}
        {!permissionGranted && (
          <View style={styles.permissionCard}>
            <Text style={styles.permissionTitle}>
              Microphone permission required
            </Text>
            <Text style={styles.permissionSub}>
              The app listens to ongoing speakerphone call audio locally on your
              LAN/device to detect social-engineering tactics in real time.
            </Text>
            <TouchableOpacity style={styles.btnPrimary} onPress={requestPermissions}>
              <Text style={styles.btnText}>Grant Microphone Permission</Text>
            </TouchableOpacity>
          </View>
        )}

        {/* Live meter & Controls */}
        {permissionGranted && (
          <>
            <View style={styles.card}>
              <View style={styles.rowBetween}>
                <Text style={styles.cardLabel}>Live microphone level</Text>
                <Text style={styles.rmsText}>{(rms * 100).toFixed(1)}%</Text>
              </View>
              <View style={styles.meterTrack}>
                <View style={[styles.meterFill, { width: meterPercent }]} />
              </View>
            </View>

            <View style={styles.controls}>
              <TouchableOpacity
                style={[styles.btn, isListening ? styles.btnActive : styles.btnInactive]}
                onPress={isListening ? stopListening : startListening}
              >
                <Text style={styles.btnText}>
                  {isListening ? "Stop Monitoring" : "Start Monitoring Call"}
                </Text>
              </TouchableOpacity>
            </View>
          </>
        )}

        {/* CAUTION BANNER */}
        {alert && alert.kind === "caution" && (
          <Animated.View style={[styles.alertBanner, { opacity: alertAnim }]}>
            <View style={{ flex: 1 }}>
              <Text style={styles.alertText}>{alert.verdict}</Text>
              <Text style={styles.alertSub}>
                Risk {alert.risk_score}/100 — verify independently before sharing any OTP or money.
              </Text>
            </View>
            <TouchableOpacity style={styles.alertClose} onPress={() => setAlert(null)}>
              <Text style={styles.alertCloseText}>Dismiss</Text>
            </TouchableOpacity>
          </Animated.View>
        )}

        {/* BENIGN BANNER */}
        {alert && alert.kind === "benign" && (
          <View style={styles.benignBanner}>
            <Text style={styles.benignText}>
              Safe ({alert.risk_score}/100): {alert.verdict}
            </Text>
          </View>
        )}

        {/* Turn History */}
        {history.length > 0 && (
          <View style={styles.card}>
            <Text style={styles.cardLabel}>Recent Turn Assessments</Text>
            {history.map((item, idx) => (
              <TouchableOpacity
                key={`${item.timestamp_ms}-${idx}`}
                style={styles.historyRow}
                onPress={() => setAlert(item)}
              >
                <Text style={styles.historyVerdict} numberOfLines={1}>
                  {item.verdict}
                </Text>
                <Text style={styles.historyScore}>{item.risk_score}/100</Text>
              </TouchableOpacity>
            ))}
          </View>
        )}
      </ScrollView>

      {/* CRITICAL OVERLAY */}
      {alert && alert.kind === "critical" && (
        <Animated.View style={[styles.criticalOverlay, { opacity: alertAnim }]}>
          <View style={styles.criticalCard}>
            <ScrollView showsVerticalScrollIndicator>
              <Text style={styles.criticalTitle}>SCAM DETECTED</Text>
              <Text style={styles.criticalVerdict}>{alert.verdict}</Text>
              <Text style={styles.criticalRisk}>
                Risk Score: {alert.risk_score} / 100
              </Text>

              {alert.explanation && (
                <View style={styles.tacticsBox}>
                  <Text style={styles.tacticsTitle}>Tactics detected:</Text>
                  {alert.explanation.tactics.map((t, i) => (
                    <View key={i} style={styles.tacticItem}>
                      <View style={styles.tacticRow}>
                        <Text style={styles.tacticName}>{t.tactic}</Text>
                        <Text style={styles.tacticConf}>
                          {Math.round(t.confidence * 100)}%
                        </Text>
                      </View>
                      <Text style={styles.tacticsSub}>
                        "{t.exact_quote}" [{t.timestamp}]
                      </Text>
                      <Text style={styles.tacticExplain}>
                        {t.psychological_explanation}
                      </Text>
                    </View>
                  ))}
                </View>
              )}

              {alert.explanation?.reality_check_facts?.length > 0 && (
                <View style={styles.realityBox}>
                  <Text style={styles.sectionTitle}>Reality check:</Text>
                  {alert.explanation.reality_check_facts.map((f, i) => (
                    <Text key={i} style={styles.realityFact}>
                      • {f}
                    </Text>
                  ))}
                </View>
              )}

              {alert.explanation?.recommended_verification_steps?.length > 0 && (
                <View style={styles.stepsBox}>
                  <Text style={styles.sectionTitle}>Do this now:</Text>
                  {alert.explanation.recommended_verification_steps.map((s, i) => (
                    <Text key={i} style={styles.stepText}>
                      • {s}
                    </Text>
                  ))}
                </View>
              )}

              {alert.deepfake && alert.deepfake.verdict && (
                <View style={styles.deepfakeBox}>
                  <Text style={styles.deepfakeText}>
                    Acoustic forensics: {alert.deepfake.verdict} voice (score:{" "}
                    {(alert.deepfake.score || 0).toFixed(2)})
                  </Text>
                </View>
              )}
            </ScrollView>

            <TouchableOpacity style={styles.btnDismiss} onPress={() => setAlert(null)}>
              <Text style={styles.btnDismissText}>I Understood — Dismiss Alert</Text>
            </TouchableOpacity>
          </View>
        </Animated.View>
      )}
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: "#f8fafc" },
  scrollContent: { paddingBottom: 28 },
  header: { paddingHorizontal: 20, paddingTop: 14, paddingBottom: 10 },
  headerRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
  },
  headerTitle: { fontSize: 24, fontWeight: "800", color: "#0f172a" },
  statusText: { fontSize: 13, color: "#64748b", marginTop: 4 },
  badge: { paddingHorizontal: 10, paddingVertical: 4, borderRadius: 12 },
  badgeOnline: { backgroundColor: "#dcfce7" },
  badgeOffline: { backgroundColor: "#fee2e2" },
  badgeText: { fontSize: 12, fontWeight: "700", color: "#0f172a" },

  card: {
    marginHorizontal: 20,
    marginVertical: 8,
    padding: 16,
    backgroundColor: "#ffffff",
    borderRadius: 12,
    borderWidth: 1,
    borderColor: "#e2e8f0",
  },
  cardLabel: { fontSize: 13, fontWeight: "600", color: "#475569", marginBottom: 8 },
  input: {
    borderWidth: 1,
    borderColor: "#cbd5e1",
    borderRadius: 8,
    paddingHorizontal: 10,
    paddingVertical: 8,
    fontSize: 13,
    color: "#0f172a",
    marginBottom: 10,
  },
  rowBetween: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
  },
  btnSecondary: {
    backgroundColor: "#e2e8f0",
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 8,
  },
  btnSecondaryText: { fontSize: 13, fontWeight: "700", color: "#1e293b" },
  switchRow: { flexDirection: "row", alignItems: "center", gap: 8 },
  switchLabel: { fontSize: 13, color: "#334155", marginRight: 6 },

  permissionCard: {
    marginHorizontal: 20,
    marginVertical: 12,
    padding: 18,
    backgroundColor: "#fffbeb",
    borderRadius: 12,
    borderLeftWidth: 4,
    borderLeftColor: "#d97706",
  },
  permissionTitle: { fontSize: 16, fontWeight: "700", color: "#92400e", marginBottom: 6 },
  permissionSub: { fontSize: 13, color: "#78350f", lineHeight: 20, marginBottom: 14 },
  btnPrimary: {
    backgroundColor: "#d97706",
    paddingVertical: 12,
    borderRadius: 8,
    alignItems: "center",
  },
  btnText: { color: "#ffffff", fontWeight: "700", fontSize: 15 },

  meterTrack: {
    height: 8,
    backgroundColor: "#e2e8f0",
    borderRadius: 4,
    overflow: "hidden",
  },
  meterFill: { height: 8, backgroundColor: "#10b981", borderRadius: 4 },
  rmsText: { fontSize: 12, color: "#64748b", marginBottom: 8 },

  controls: { marginHorizontal: 20, marginVertical: 10 },
  btn: {
    alignItems: "center",
    justifyContent: "center",
    paddingVertical: 16,
    borderRadius: 12,
    minHeight: 54,
  },
  btnActive: { backgroundColor: "#dc2626" },
  btnInactive: { backgroundColor: "#10b981" },

  alertBanner: {
    marginHorizontal: 20,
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
  alertText: { fontSize: 15, fontWeight: "700", color: "#92400e" },
  alertSub: { fontSize: 12, color: "#78350f", marginTop: 2 },
  alertClose: { marginLeft: 12, padding: 6 },
  alertCloseText: { fontSize: 12, color: "#92400e", fontWeight: "700" },

  benignBanner: {
    marginHorizontal: 20,
    marginVertical: 8,
    padding: 14,
    backgroundColor: "#d1fae5",
    borderRadius: 10,
    borderLeftWidth: 4,
    borderLeftColor: "#10b981",
  },
  benignText: { fontSize: 14, fontWeight: "700", color: "#065f46" },

  historyRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    paddingVertical: 8,
    borderTopWidth: 1,
    borderTopColor: "#f1f5f9",
  },
  historyVerdict: { flex: 1, fontSize: 13, color: "#1e293b", marginRight: 8 },
  historyScore: { fontSize: 13, fontWeight: "700", color: "#475569" },

  criticalOverlay: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: "rgba(15,23,42,0.65)",
    justifyContent: "center",
    alignItems: "center",
    padding: 18,
    zIndex: 1000,
  },
  criticalCard: {
    width: "100%",
    backgroundColor: "#ffffff",
    borderRadius: 16,
    padding: 20,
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
    fontSize: 16,
    fontWeight: "700",
    color: "#0f172a",
    textAlign: "center",
    marginBottom: 6,
  },
  criticalRisk: {
    fontSize: 15,
    color: "#dc2626",
    textAlign: "center",
    marginBottom: 14,
    fontWeight: "700",
  },
  tacticsBox: {
    backgroundColor: "#fef2f2",
    borderRadius: 10,
    padding: 12,
    marginBottom: 12,
  },
  tacticsTitle: { fontSize: 14, fontWeight: "700", color: "#991b1b", marginBottom: 8 },
  tacticItem: { marginBottom: 10 },
  tacticRow: { flexDirection: "row", justifyContent: "space-between" },
  tacticName: { fontSize: 13, fontWeight: "700", color: "#0f172a" },
  tacticConf: { fontSize: 13, color: "#dc2626", fontWeight: "700" },
  tacticsSub: { fontSize: 12, fontStyle: "italic", color: "#7f1d1d", marginTop: 2 },
  tacticExplain: { fontSize: 12, color: "#374151", marginTop: 2 },

  realityBox: { marginBottom: 12 },
  stepsBox: { marginBottom: 12 },
  sectionTitle: { fontSize: 14, fontWeight: "700", color: "#0f172a", marginBottom: 4 },
  realityFact: { fontSize: 13, color: "#334155", marginBottom: 4 },
  stepText: { fontSize: 13, color: "#334155", marginBottom: 4 },
  deepfakeBox: {
    backgroundColor: "#eff6ff",
    borderRadius: 8,
    padding: 10,
    marginBottom: 12,
    alignItems: "center",
  },
  deepfakeText: { fontSize: 13, color: "#1e40af", fontWeight: "600" },
  btnDismiss: {
    backgroundColor: "#dc2626",
    paddingVertical: 14,
    borderRadius: 10,
    alignItems: "center",
    marginTop: 8,
  },
  btnDismissText: { color: "#ffffff", fontWeight: "700", fontSize: 15 },
});
