// SPDX-License-Identifier: Apache-2.0
import AppKit
import SwiftUI

@main
struct SparkLiveMacApp: App {
    var body: some Scene {
        WindowGroup("SparkLive") {
            ContentView()
                .frame(minWidth: 400, minHeight: 560)
        }
        .windowResizability(.contentSize)
    }
}

struct ContentView: View {
    @StateObject private var stream = PairedStreamClient()
    @StateObject private var mic = VoiceCaptureEngine()
    @State private var gatewayURL = "http://127.0.0.1:8790"
    @State private var entitySlug = ""
    @State private var draft = ""
    @State private var floatOnTop = false

    private let moods = ["warm", "curious", "playful", "excited", "soft", "thoughtful"]

    var body: some View {
        VStack(spacing: 12) {
            HStack(spacing: 8) {
                TextField("Gateway URL", text: $gatewayURL)
                    .textFieldStyle(.roundedBorder)
                TextField("Avatar", text: $entitySlug)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 90)
                Button(stream.connected || stream.connecting ? "Disconnect" : "Connect") {
                    if stream.connected || stream.connecting {
                        mic.stop()
                        stream.disconnect()
                    } else {
                        stream.connect(baseURL: gatewayURL, entity: entitySlug)
                    }
                }
                .buttonStyle(.borderedProminent)
            }

            ZStack(alignment: .bottomLeading) {
                RoundedRectangle(cornerRadius: 18)
                    .fill(Color.black)
                if let img = stream.currentFrame {
                    Image(nsImage: img)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .clipShape(RoundedRectangle(cornerRadius: 18))
                } else {
                    VStack(spacing: 6) {
                        Image(systemName: "sparkles")
                            .font(.system(size: 28))
                            .foregroundStyle(.secondary)
                        Text(stream.statusText)
                            .foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }

                RoundedRectangle(cornerRadius: 18)
                    .strokeBorder(
                        stream.speaking ? Color.green.opacity(0.85) : (stream.connected ? Color.cyan.opacity(0.35) : Color.white.opacity(0.08)),
                        lineWidth: stream.speaking ? 2.5 : 1
                    )
                    .animation(.easeInOut(duration: 0.2), value: stream.speaking)

                HStack(spacing: 8) {
                    Circle()
                        .fill(stream.speaking ? Color.green : (stream.connected ? Color.cyan : Color.gray))
                        .frame(width: 8, height: 8)
                    Text(stream.speaking ? "Speaking" : stream.statusText)
                        .font(.caption.monospaced())
                        .foregroundStyle(.white)
                    if stream.connected && stream.fps > 0 {
                        Text(String(format: "%.0f fps", stream.fps))
                            .font(.caption2.monospaced())
                            .foregroundStyle(.white.opacity(0.7))
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(.ultraThinMaterial, in: Capsule())
                .padding(10)
            }
            .frame(width: 376, height: 376)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(moods, id: \.self) { mood in
                        Button(mood.capitalized) {
                            stream.setMood(mood)
                        }
                        .buttonStyle(.bordered)
                        .tint(stream.activeMood == mood ? .cyan : .gray)
                        .controlSize(.small)
                        .disabled(!stream.connected)
                    }
                }
            }

            if !stream.lastTranscript.isEmpty {
                Text(stream.lastTranscript)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            HStack(spacing: 8) {
                Button(mic.active ? "Mute Mic" : "Live Mic") {
                    if mic.active {
                        mic.stop()
                    } else {
                        mic.start { pcm in
                            Task { @MainActor in
                                stream.sendMicPCM16k(pcm)
                            }
                        }
                    }
                }
                .disabled(!stream.connected)

                Button("Interrupt") {
                    stream.bargeIn()
                }
                .disabled(!stream.connected)

                Spacer()

                Toggle("Float", isOn: $floatOnTop)
                    .toggleStyle(.checkbox)
                    .onChange(of: floatOnTop) { _, pinned in
                        let win = NSApplication.shared.keyWindow ?? NSApplication.shared.windows.first
                        win?.level = pinned ? .floating : .normal
                    }
            }

            HStack(spacing: 8) {
                TextField("Say or type a message…", text: $draft)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit(submitDraft)
                Button("Send", action: submitDraft)
                    .disabled(!stream.connected || draft.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(14)
        .preferredColorScheme(.dark)
    }

    private func submitDraft() {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        draft = ""
        stream.sendText(text)
    }
}
