//
//  ScamAnalyzerIngestion.swift
//  iOS ingestion adapters (architecture design notes section 1.2).
//
//  Three compliant pathways for iOS 18–26:
//    1. Native Call Recording & Transcript Share Extension (Voice Memos / Notes, App Group)
//    2. Speakerphone Acoustic Loopback (SpeechDetector iOS 26 / SFSpeechRecognizer fallback)
//    3. VoIP & Enterprise Line Integration (CallKit + WebRTC)
//

import Foundation
import AVFoundation
import Speech
import CallKit

/// Result handed to the shared Python/Rust inference core.
public struct ScamAnalyzerResult {
    public let overallRiskScore: Int
    public let threatVerdict: String
    public let phase: String            // "fast_path" | "deep_path"
    public let escalated: Bool
    public let deepfakeVerdict: String?
    public let deepfakeScore: Double?
    public let tactics: [[String: Any]]
    public let realityChecks: [String]
    public let verificationSteps: [String]
}

public typealias AnalysisCallback = (ScamAnalyzerResult) -> Void

/// Main ingestion coordinator. Instantiate from your app delegate / app extension.
public final class ScamAnalyzerIngestion {
    public static let shared = ScamAnalyzerIngestion()
    private init() {}

    /// Callback set by the host app to receive analysis results.
    public var onAnalysisResult: AnalysisCallback?

    /// Send an analyzed result to the UI layer.
    public func deliver(result: ScamAnalyzerResult) {
        DispatchQueue.main.async {
            self.onAnalysisResult?(result)
        }
    }

    // ------------------------------------------------------------------
    // 1. Voice Memos / Notes Share Extension (post-call / mid-call transcript)
    // ------------------------------------------------------------------
    /// Call this from your Share Extension's `didSelectPost()` after reading the
    /// shared transcript/audio from the App Group container.
    public func ingestSharedTranscript(_ transcript: String, audioURL: URL?) {
        // Hand the sanitized transcript to the Stage 3+ pipeline.
        // The Python/Rust core performs PII excision, triage and (if escalated)
        // the Stage 4 SLM explanation.
        let audioSamples = audioURL.flatMap { loadPCM($0) } ?? []
        runPipeline(samples: audioSamples, sampleRate: 16000, transcript: transcript)
    }

    // ------------------------------------------------------------------
    // 2. Speakerphone Acoustic Loopback (iOS 26 SpeechDetector / SFSpeechRecognizer)
    // ------------------------------------------------------------------
    private var recognitionTask: SFSpeechRecognitionTask?
    private let audioEngine = AVAudioEngine()
    private let speechRecognizer = SFSpeechRecognizer(locale: Locale(identifier: "en-IN"))

    /// Start live transcription when the user places the iPhone on speaker during
    /// a suspicious call. Requires microphone permission.
    public func startSpeakerphoneTranscription(locale: Locale = Locale(identifier: "en-IN")) {
        guard SFSpeechRecognizer.authorizationStatus() == .authorized else {
            print("Speech recognition not authorized")
            return
        }
        guard AVAudioSession.sharedInstance().recordPermission == .granted else {
            print("Microphone permission not granted")
            return
        }

        let recognizer = SFSpeechRecognizer(locale: locale) ?? speechRecognizer
        guard recognizer.isAvailable else { return }

        let request = SFSpeechAudioBufferRecognitionRequest()
        let inputNode = audioEngine.inputNode
        let format = inputNode.outputFormat(forBus: 0)

        recognitionTask = recognizer.recognitionTask(with: request) { result, error in
            if let result = result {
                let transcript = result.bestTranscription.formattedString
                // Feed each finalized utterance to the pipeline
                if result.isFinal {
                    self.runPipeline(samples: [], sampleRate: 16000, transcript: transcript)
                }
            }
            if error != nil {
                self.stopSpeakerphoneTranscription()
            }
        }

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
            request.append(buffer)
        }

        audioEngine.prepare()
        do { try audioEngine.start() } catch { print("Audio engine start failed: \(error)") }
    }

    public func stopSpeakerphoneTranscription() {
        audioEngine.stop()
        audioEngine.inputNode.removeTap(onBus: 0)
        recognitionTask?.cancel()
        recognitionTask = nil
    }

    // ------------------------------------------------------------------
    // 3. CallKit VoIP Interception (app-managed VoIP calls only)
    // ------------------------------------------------------------------
    /// For VoIP/simulated "digital arrest" video calls your app manages via
    /// PushKit + CallKit. Tee the audio track into the local analysis ring buffer
    /// after `provider(_:didActivate:)` fires.
    public func handleVoIPAudioStream(_ audioStream: Any) {
        // Route the PCM frames into the same runPipeline() entry point.
        print("VoIP audio stream captured for analysis")
    }

    // ------------------------------------------------------------------
    // Shared pipeline entry point
    // ------------------------------------------------------------------
    private func runPipeline(samples: [Float], sampleRate: Int, transcript: String) {
        // Bridge to the Python/Rust inference core. On iOS this is typically a
        // gRPC/WebSocket call to a local on-device engine, or a PythonKit call
        // if embedding CPython. The core returns a ScamAnalyzerResult.
        //
        // Example (pseudocode — replace with your actual bridge):
        // let result = PythonCore.analyze(samples: samples, transcript: transcript)
        // deliver(result: result)

        // Placeholder deterministic result so the UI compiles standalone:
        let placeholder = ScamAnalyzerResult(
            overallRiskScore: 0,
            threatVerdict: "Analysis pending",
            phase: "fast_path",
            escalated: false,
            deepfakeVerdict: nil,
            deepfakeScore: nil,
            tactics: [],
            realityChecks: [],
            verificationSteps: []
        )
        deliver(result: placeholder)
    }

    /// Load a shared audio file as Float PCM (16 kHz mono).
    private func loadPCM(_ url: URL) -> [Float]? {
        guard let file = try? AVAudioFile(forReading: url) else { return nil }
        let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)
        guard let buf = AVAudioPCMBuffer(pcmFormat: format,
                                         frameCapacity: UInt32(file.length)) else { return nil }
        do { try file.read(into: buf) } catch { return nil }
        guard let floatData = buf.floatChannelData?[0] else { return nil }
        return Array(UnsafeBufferPointer(start: floatData, count: Int(buf.frameLength)))
    }
}
