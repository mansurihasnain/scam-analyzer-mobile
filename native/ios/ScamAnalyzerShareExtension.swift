//
//  ScamAnalyzerShareExtension.swift
//  iOS Share Extension entry point (Voice Memos / Notes -> Scam Analyzer)
//
//  Architecture design notes section 1.2: Starting iOS 18.1, Voice Memos and Notes support
//  built-in on-device transcription. The user shares a recording/transcript into
//  your extension; it reads from the App Group container and runs the pipeline
//  locally without microphone permissions in the host app.
//

import UIKit
import Social
import MobileCoreServices

class ScamAnalyzerShareExtension: SLComposeServiceViewController {

    private let appGroupID = "group.com.scamanalyzer"

    override func isContentValid() -> Bool {
        return true
    }

    override func didSelectPost() {
        // 1. Read the shared item (transcript text or audio URL) from the extension context
        guard let item = extensionContext?.inputItems.first as? NSExtensionItem,
              let attachments = item.attachments else {
            complete()
            return
        }

        for attachment in attachments where attachment.hasItemConformingToTypeIdentifier(kUTTypeText as String) {
            attachment.loadItem(forTypeIdentifier: kUTTypeText as String, options: nil) { (url, error) in
                if let url = url as? URL,
                   let text = try? String(contentsOf: url) {
                    // 2. Hand to the shared ingestion coordinator (runs pipeline locally)
                    ScamAnalyzerIngestion.shared.ingestSharedTranscript(text, audioURL: nil)
                }
                DispatchQueue.main.async { self.complete() }
            }
        }

        for attachment in attachments where attachment.hasItemConformingToTypeIdentifier(kUTTypeAudio as String) {
            attachment.loadItem(forTypeIdentifier: kUTTypeAudio as String, options: nil) { (url, error) in
                if let url = url as? URL {
                    ScamAnalyzerIngestion.shared.ingestSharedTranscript("", audioURL: url)
                }
                DispatchQueue.main.async { self.complete() }
            }
        }
    }

    private func complete() {
        self.extensionContext?.completeRequest(returningItems: [], completionHandler: nil)
    }

    override func configurationItems() -> [Any]! {
        return []
    }
}
