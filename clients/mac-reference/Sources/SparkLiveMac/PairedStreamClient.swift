// SPDX-License-Identifier: Apache-2.0
import AppKit
@preconcurrency import AVFoundation
import Foundation

/// Connects to SparkLive's atomic paired `0x03` binary WebSocket (`/ws/stream?paired=1&pcm_rate=44100`)
/// and plays 25 fps JPEG frames locked 1:1 with 44.1 kHz mono int16 PCM audio.
@MainActor
final class PairedStreamClient: ObservableObject {
    @Published var currentFrame: NSImage?
    @Published var connected = false
    @Published var connecting = false
    @Published var speaking = false
    @Published var statusText = "Disconnected"
    @Published var lastTranscript = ""
    @Published var fps: Double = 0
    @Published var activeMood = "warm"

    private let session: URLSession = {
        let cfg = URLSessionConfiguration.default
        cfg.waitsForConnectivity = false
        return URLSession(configuration: cfg)
    }()

    private var baseHTTPURL = ""
    private var streamTask: URLSessionWebSocketTask?
    private var callTask: URLSessionWebSocketTask?
    private var readStreamLoop: Task<Void, Never>?
    private var readCallLoop: Task<Void, Never>?
    private var streamingAssistantText = ""
    private var fpsWindowStart = CFAbsoluteTimeGetCurrent()
    private var fpsFrameCount = 0

    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let audioFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 44100, channels: 1, interleaved: false)!
    private var audioStarted = false

    func connect(baseURL: String, entity: String) {
        disconnect()
        let clean = baseURL.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard !clean.isEmpty else { return }
        baseHTTPURL = clean
        let wsBase = clean.replacingOccurrences(of: "https://", with: "wss://")
            .replacingOccurrences(of: "http://", with: "ws://")

        let entQ = entity.isEmpty ? "" : "&entity=\(entity.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? entity)"
        guard let streamURL = URL(string: "\(wsBase)/ws/stream?paired=1&pcm_rate=44100\(entQ)"),
              let callURL = URL(string: "\(wsBase)/ws/call") else {
            statusText = "Invalid URL"
            return
        }

        startAudioOutput()
        connecting = true
        statusText = "Connecting…"
        fpsWindowStart = CFAbsoluteTimeGetCurrent()
        fpsFrameCount = 0

        let st = session.webSocketTask(with: streamURL)
        let ct = session.webSocketTask(with: callURL)
        streamTask = st
        callTask = ct
        st.resume()
        ct.resume()

        readStreamLoop = Task { [weak self] in
            while !Task.isCancelled {
                do {
                    let msg = try await st.receive()
                    if case .data(let data) = msg {
                        self?.handlePairedPacket(data)
                    }
                } catch {
                    await MainActor.run {
                        guard self?.streamTask === st else { return }
                        self?.connecting = false
                        self?.connected = false
                        self?.speaking = false
                        self?.fps = 0
                        self?.statusText = "Stream closed"
                    }
                    break
                }
            }
        }

        readCallLoop = Task { [weak self] in
            while !Task.isCancelled {
                do {
                    let msg = try await ct.receive()
                    if case .string(let text) = msg {
                        self?.handleCallEvent(text)
                    }
                } catch {
                    break
                }
            }
        }
    }

    func disconnect() {
        readStreamLoop?.cancel()
        readCallLoop?.cancel()
        readStreamLoop = nil
        readCallLoop = nil
        streamTask?.cancel(with: .goingAway, reason: nil)
        callTask?.cancel(with: .goingAway, reason: nil)
        streamTask = nil
        callTask = nil
        connecting = false
        connected = false
        speaking = false
        fps = 0
        statusText = "Disconnected"
        if audioStarted {
            player.stop()
        }
    }

    func sendText(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let ct = callTask else { return }
        let payload: [String: Any] = ["type": "user.text", "text": trimmed]
        if let data = try? JSONSerialization.data(withJSONObject: payload),
           let str = String(data: data, encoding: .utf8) {
            ct.send(.string(str)) { _ in }
        }
    }

    func sendMicPCM16k(_ data: Data) {
        callTask?.send(.data(data)) { _ in }
    }

    func bargeIn() {
        if audioStarted {
            player.stop()
            player.play()
        }
        guard let ct = callTask else { return }
        ct.send(.string("{\"type\":\"user.barge_in\"}")) { _ in }
    }

    func setMood(_ mood: String) {
        activeMood = mood
        guard let url = URL(string: "\(baseHTTPURL)/v1/live/direct") else { return }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: ["mood": mood])
        session.dataTask(with: req).resume()
    }

    private func startAudioOutput() {
        guard !audioStarted else {
            if !player.isPlaying { player.play() }
            return
        }
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: audioFormat)
        do {
            try engine.start()
            player.play()
            audioStarted = true
        } catch {
            statusText = "Audio init error"
        }
    }

    private func handlePairedPacket(_ data: Data) {
        // Atomic 0x03 frame format: [0x03:u8][seq:u32 LE][flags:u8][pcm_len:u32 LE][pcm44][jpeg]
        guard data.count > 10, data[0] == 0x03 else { return }
        if !connected {
            connecting = false
            connected = true
            statusText = "Live"
        }

        let flags = data[5]
        let pcmLen = data.withUnsafeBytes { raw in
            raw.loadUnaligned(fromByteOffset: 6, as: UInt32.self).littleEndian
        }
        let pcmStart = 10
        let pcmEnd = pcmStart + Int(pcmLen)
        guard pcmEnd <= data.count else { return }

        speaking = (flags & 1) != 0
        if pcmLen >= 2 {
            enqueuePCM16(data[pcmStart..<pcmEnd])
        }
        if pcmEnd < data.count {
            let jpeg = data.subdata(in: pcmEnd..<data.count)
            if let img = NSImage(data: jpeg) {
                currentFrame = img
                fpsFrameCount += 1
                let now = CFAbsoluteTimeGetCurrent()
                let dt = now - fpsWindowStart
                if dt >= 1.0 {
                    fps = Double(fpsFrameCount) / dt
                    fpsFrameCount = 0
                    fpsWindowStart = now
                }
            }
        }
    }

    private func enqueuePCM16(_ pcmSlice: Data.SubSequence) {
        let sampleCount = pcmSlice.count / 2
        guard sampleCount > 0,
              let buf = AVAudioPCMBuffer(pcmFormat: audioFormat, frameCapacity: AVAudioFrameCount(sampleCount)),
              let dst = buf.floatChannelData?[0] else { return }
        buf.frameLength = AVAudioFrameCount(sampleCount)
        pcmSlice.withUnsafeBytes { raw in
            for i in 0..<sampleCount {
                let sample = raw.loadUnaligned(fromByteOffset: i * 2, as: Int16.self).littleEndian
                dst[i] = Float(sample) / 32768.0
            }
        }
        if !player.isPlaying { player.play() }
        player.scheduleBuffer(buf, completionHandler: nil)
    }

    private func handleCallEvent(_ text: String) {
        guard let data = text.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = obj["type"] as? String else { return }
        if type == "user.transcript", let t = obj["text"] as? String {
            streamingAssistantText = ""
            lastTranscript = "You: \(t)"
        } else if type == "assistant.text_delta", let delta = obj["text"] as? String {
            streamingAssistantText += delta
            lastTranscript = "Avatar: \(streamingAssistantText)"
        } else if type == "assistant.turn_end", let t = obj["text"] as? String {
            streamingAssistantText = ""
            lastTranscript = "Avatar: \(t)"
        } else if type == "call.barge_in" {
            streamingAssistantText = ""
            if audioStarted {
                player.stop()
                player.play()
            }
        }
    }
}
