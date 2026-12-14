// SPDX-License-Identifier: Apache-2.0
@preconcurrency import AVFoundation
import Foundation

/// Captures microphone audio with macOS hardware Voice Processing (AEC) enabled,
/// downsamples to 16 kHz mono int16 PCM, and streams chunks to SparkLive `/ws/call`.
final class VoiceCaptureEngine: ObservableObject {
    @Published var active = false
    private let engine = AVAudioEngine()
    private let targetFormat = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
    private var converter: AVAudioConverter?
    private var tapInstalled = false

    func start(onPCM: @escaping @Sendable (Data) -> Void) {
        stop()
        let input = engine.inputNode
        try? input.setVoiceProcessingEnabled(true)
        let hwFormat = input.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0, hwFormat.channelCount > 0 else { return }

        // Ensure mono float32 intermediate format if hardware input is multi-channel (e.g. MacBook Pro mic array)
        let monoFloat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: hwFormat.sampleRate, channels: 1, interleaved: false)!
        guard let conv = AVAudioConverter(from: monoFloat, to: targetFormat) else { return }
        converter = conv

        input.installTap(onBus: 0, bufferSize: 1024, format: hwFormat) { [targetFormat, monoFloat] buf, _ in
            let srcBuf: AVAudioPCMBuffer
            if hwFormat.channelCount == 1 && hwFormat.commonFormat == .pcmFormatFloat32 {
                srcBuf = buf
            } else {
                guard let downmix = AVAudioPCMBuffer(pcmFormat: monoFloat, frameCapacity: buf.frameLength),
                      let dst = downmix.floatChannelData?[0],
                      let srcChannels = buf.floatChannelData else { return }
                downmix.frameLength = buf.frameLength
                let nCh = Int(hwFormat.channelCount)
                let nFr = Int(buf.frameLength)
                let inv = 1.0 / Float(max(1, nCh))
                for i in 0..<nFr {
                    var sum: Float = 0
                    for ch in 0..<nCh { sum += srcChannels[ch][i] }
                    dst[i] = sum * inv
                }
                srcBuf = downmix
            }

            let ratio = targetFormat.sampleRate / monoFloat.sampleRate
            let outFrames = AVAudioFrameCount(Double(srcBuf.frameLength) * ratio + 32)
            guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outFrames) else { return }
            var err: NSError?
            var consumed = false
            conv.convert(to: outBuf, error: &err) { _, status in
                if consumed {
                    status.pointee = .noDataNow
                    return nil
                }
                consumed = true
                status.pointee = .haveData
                return srcBuf
            }
            if err == nil, outBuf.frameLength > 0, let ptr = outBuf.int16ChannelData?[0] {
                let bytes = Data(bytes: ptr, count: Int(outBuf.frameLength) * 2)
                onPCM(bytes)
            }
        }
        tapInstalled = true
        do {
            try engine.start()
            DispatchQueue.main.async { self.active = true }
        } catch {
            stop()
        }
    }

    func stop() {
        if tapInstalled {
            engine.inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }
        if engine.isRunning {
            engine.stop()
        }
        converter = nil
        DispatchQueue.main.async { self.active = false }
    }
}
