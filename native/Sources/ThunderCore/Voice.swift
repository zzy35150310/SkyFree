import Foundation
import AVFoundation
import Speech

public struct VoiceError: Error, LocalizedError, Equatable, Sendable {
    public let code: String
    public let message: String
    public let guidance: String?

    public init(code: String, message: String, guidance: String? = nil) {
        self.code = code
        self.message = message
        self.guidance = guidance
    }

    public var errorDescription: String? { message }
}

public enum VoicePermissions {
    public static let speechSettingsCommand =
        #"open "x-apple.systempreferences:com.apple.preference.security?Privacy_SpeechRecognition""#
    public static let microphoneSettingsCommand =
        #"open "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone""#

    public static let speechGuidance =
        "请在“系统设置 → 隐私与安全性 → 语音识别”中允许终端/Thunder 使用语音识别，或运行：\(speechSettingsCommand)"
    public static let microphoneGuidance =
        "请在“系统设置 → 隐私与安全性 → 麦克风”中允许终端/Thunder 使用麦克风，或运行：\(microphoneSettingsCommand)"

    public static func speechStatus() -> PermissionState {
        switch SFSpeechRecognizer.authorizationStatus() {
        case .authorized:
            return .granted
        case .denied:
            return .denied
        case .restricted:
            return .restricted
        case .notDetermined:
            return .notDetermined
        @unknown default:
            return .unknown
        }
    }

    public static func microphoneStatus() -> PermissionState {
        Permissions.microphoneStatus()
    }

    @discardableResult
    public static func requestSpeech(timeout: TimeInterval = 15) -> PermissionState {
        let current = speechStatus()
        if current != .notDetermined { return current }
        let semaphore = DispatchSemaphore(value: 0)
        let box = ResultBox<PermissionState>(.unknown)
        SFSpeechRecognizer.requestAuthorization { status in
            let mapped: PermissionState
            switch status {
            case .authorized: mapped = .granted
            case .denied: mapped = .denied
            case .restricted: mapped = .restricted
            case .notDetermined: mapped = .notDetermined
            @unknown default: mapped = .unknown
            }
            box.set(mapped)
            semaphore.signal()
        }
        if semaphore.wait(timeout: .now() + timeout) == .timedOut {
            return speechStatus()
        }
        return box.get()
    }

    @discardableResult
    public static func requestMicrophone(timeout: TimeInterval = 15) -> PermissionState {
        let current = microphoneStatus()
        if current != .notDetermined { return current }
        let semaphore = DispatchSemaphore(value: 0)
        let box = ResultBox<PermissionState>(.unknown)
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            box.set(granted ? .granted : .denied)
            semaphore.signal()
        }
        if semaphore.wait(timeout: .now() + timeout) == .timedOut {
            return microphoneStatus()
        }
        return box.get()
    }

    public static func ensureSpeech(locale: String) throws {
        let status = requestSpeech()
        switch status {
        case .granted:
            return
        case .denied, .restricted:
            throw VoiceError(
                code: "permission_denied",
                message: "语音识别权限未授权（\(locale)）",
                guidance: speechGuidance
            )
        case .notDetermined:
            throw VoiceError(
                code: "permission_denied",
                message: "尚未获得语音识别权限（\(locale)）",
                guidance: speechGuidance
            )
        case .unknown:
            throw VoiceError(
                code: "permission_denied",
                message: "无法确认语音识别权限状态",
                guidance: speechGuidance
            )
        }
    }

    public static func ensureMicrophone() throws {
        let status = requestMicrophone()
        switch status {
        case .granted:
            return
        case .denied, .restricted:
            throw VoiceError(
                code: "permission_denied",
                message: "麦克风权限未授权",
                guidance: microphoneGuidance
            )
        case .notDetermined:
            throw VoiceError(
                code: "permission_denied",
                message: "尚未获得麦克风权限",
                guidance: microphoneGuidance
            )
        case .unknown:
            throw VoiceError(
                code: "permission_denied",
                message: "无法确认麦克风权限状态",
                guidance: microphoneGuidance
            )
        }
    }

    public static func ensureSpeechAndMicrophone(locale: String = "zh-CN") throws {
        try ensureSpeech(locale: locale)
        try ensureMicrophone()
    }
}

private final class ResultBox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: T

    init(_ value: T) {
        self.value = value
    }

    func set(_ newValue: T) {
        lock.lock()
        value = newValue
        lock.unlock()
    }

    func get() -> T {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
}

public struct VoicePermissionSnapshot: Codable, Equatable, Sendable {
    public var speech: PermissionState
    public var microphone: PermissionState

    public init(speech: PermissionState, microphone: PermissionState) {
        self.speech = speech
        self.microphone = microphone
    }
}

/// Offline-capable recognizer for audio files (WAV/AIFF/MP3 etc.).
public enum SpeechFileTranscriber {
    public static func transcribe(
        fileURL: URL,
        locale: String = "zh-CN",
        timeout: TimeInterval = 30,
        requireOnDevice: Bool = false
    ) throws -> String {
        guard FileManager.default.fileExists(atPath: fileURL.path) else {
            throw VoiceError(code: "invalid_request", message: "音频文件不存在：\(fileURL.path)")
        }
        try VoicePermissions.ensureSpeech(locale: locale)
        guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: locale)) else {
            throw VoiceError(code: "speech_unavailable", message: "不支持的语言/区域：\(locale)")
        }
        guard recognizer.isAvailable else {
            throw VoiceError(
                code: "speech_unavailable",
                message: "语音识别服务当前不可用（语言 \(locale)）",
                guidance: VoicePermissions.speechGuidance
            )
        }
        let request = SFSpeechURLRecognitionRequest(url: fileURL)
        request.shouldReportPartialResults = false
        if recognizer.supportsOnDeviceRecognition {
            request.requiresOnDeviceRecognition = requireOnDevice
        }
        let semaphore = DispatchSemaphore(value: 0)
        let lock = NSLock()
        var finalText: String?
        var failure: VoiceError?
        var finished = false
        var task: SFSpeechRecognitionTask?

        task = recognizer.recognitionTask(with: request) { result, error in
            lock.lock()
            defer { lock.unlock() }
            if finished { return }
            if let error {
                let ns = error as NSError
                if ns.domain == "kAFAssistantErrorDomain" && (ns.code == 1110 || ns.code == 203 || ns.code == 216) {
                    // No speech detected / cancelled: treat as empty transcript.
                    finalText = ""
                } else {
                    failure = VoiceError(
                        code: "recognition_failed",
                        message: "语音识别失败：\(error.localizedDescription)",
                        guidance: nil
                    )
                }
                finished = true
                semaphore.signal()
                return
            }
            if let result, result.isFinal {
                finalText = result.bestTranscription.formattedString
                finished = true
                semaphore.signal()
            }
        }

        let waited = semaphore.wait(timeout: .now() + timeout)
        task?.cancel()
        lock.lock()
        defer { lock.unlock() }
        if let failure { throw failure }
        if let finalText {
            return finalText.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if waited == .timedOut {
            throw VoiceError(code: "recognition_failed", message: "语音识别超时（\(Int(timeout)) 秒）")
        }
        return ""
    }
}

/// Live microphone recognition via AVAudioEngine + SFSpeechRecognizer.
public final class LiveSpeechRecognizer: @unchecked Sendable {
    private let lock = NSLock()
    private let engine = AVAudioEngine()
    private var recognizer: SFSpeechRecognizer?
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var latestText = ""
    private var finalText: String?
    private var failure: VoiceError?
    private var running = false
    private var tapInstalled = false
    private var onPartial: ((String) -> Void)?
    private var onFinal: ((String) -> Void)?
    private var finalSemaphore = DispatchSemaphore(value: 0)
    private var finalSignaled = false

    public init() {}

    public var isRunning: Bool {
        lock.lock()
        defer { lock.unlock() }
        return running
    }

    public var currentText: String {
        lock.lock()
        defer { lock.unlock() }
        return latestText
    }

    public var lastError: VoiceError? {
        lock.lock()
        defer { lock.unlock() }
        return failure
    }

    public func start(
        locale: String = "zh-CN",
        onPartial: ((String) -> Void)? = nil,
        onFinal: ((String) -> Void)? = nil
    ) throws {
        lock.lock()
        let alreadyRunning = running
        lock.unlock()
        if alreadyRunning {
            throw VoiceError(code: "voice_busy", message: "语音识别已在运行，请先调用 voice_stop")
        }
        try VoicePermissions.ensureSpeechAndMicrophone(locale: locale)
        guard let rec = SFSpeechRecognizer(locale: Locale(identifier: locale)) else {
            throw VoiceError(code: "speech_unavailable", message: "不支持的语言/区域：\(locale)")
        }
        guard rec.isAvailable else {
            throw VoiceError(
                code: "speech_unavailable",
                message: "语音识别服务当前不可用（语言 \(locale)）",
                guidance: VoicePermissions.speechGuidance
            )
        }
        let req = SFSpeechAudioBufferRecognitionRequest()
        req.shouldReportPartialResults = true
        if rec.supportsOnDeviceRecognition {
            req.requiresOnDeviceRecognition = true
        }
        req.taskHint = .dictation

        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw VoiceError(
                code: "no_audio",
                message: "未检测到可用的麦克风输入设备",
                guidance: VoicePermissions.microphoneGuidance
            )
        }
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
            req.append(buffer)
        }
        engine.prepare()
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)
            throw VoiceError(
                code: "no_audio",
                message: "无法启动麦克风采集：\(error.localizedDescription)",
                guidance: VoicePermissions.microphoneGuidance
            )
        }

        lock.lock()
        self.recognizer = rec
        self.request = req
        self.latestText = ""
        self.finalText = nil
        self.failure = nil
        self.running = true
        self.tapInstalled = true
        self.onPartial = onPartial
        self.onFinal = onFinal
        self.finalSignaled = false
        self.finalSemaphore = DispatchSemaphore(value: 0)
        lock.unlock()

        let recognitionTask = rec.recognitionTask(with: req) { [weak self] result, error in
            self?.handle(result: result, error: error)
        }
        lock.lock()
        self.task = recognitionTask
        lock.unlock()
    }

    private func handle(result: SFSpeechRecognitionResult?, error: Error?) {
        lock.lock()
        let partialCallback = onPartial
        let finalCallback = onFinal
        var partialText: String?
        var finishedText: String?

        if let result {
            let text = result.bestTranscription.formattedString
            latestText = text
            partialText = text
            if result.isFinal {
                finalText = text
                finishedText = text
                signalFinalLocked()
            }
        }
        if let error {
            let ns = error as NSError
            let benign = ns.domain == "kAFAssistantErrorDomain" && (ns.code == 1110 || ns.code == 203 || ns.code == 216)
            if finalText == nil {
                if !latestText.isEmpty {
                    finalText = latestText
                    finishedText = latestText
                    if !benign {
                        failure = VoiceError(
                            code: "recognition_failed",
                            message: "语音识别失败：\(error.localizedDescription)"
                        )
                    }
                } else if !benign {
                    failure = VoiceError(
                        code: "recognition_failed",
                        message: "语音识别失败：\(error.localizedDescription)"
                    )
                }
                signalFinalLocked()
            }
        }
        lock.unlock()

        if let partialText, let partialCallback {
            partialCallback(partialText)
        }
        if let finishedText, let finalCallback {
            finalCallback(finishedText)
        }
    }

    private func signalFinalLocked() {
        if !finalSignaled {
            finalSignaled = true
            finalSemaphore.signal()
        }
    }

    /// Stop recording and return the final transcript (waits up to `timeout`).
    public func stop(timeout: TimeInterval = 3.0) -> String {
        lock.lock()
        let wasRunning = running
        let req = request
        let sem = finalSemaphore
        let installed = tapInstalled
        lock.unlock()

        guard wasRunning else { return currentText }

        req?.endAudio()
        if engine.isRunning { engine.stop() }
        if installed { engine.inputNode.removeTap(onBus: 0) }

        _ = sem.wait(timeout: .now() + timeout)

        lock.lock()
        let text = (finalText ?? latestText).trimmingCharacters(in: .whitespacesAndNewlines)
        running = false
        tapInstalled = false
        self.request = nil
        task?.cancel()
        task = nil
        recognizer = nil
        onPartial = nil
        onFinal = nil
        lock.unlock()
        return text
    }

    public func cancel() {
        lock.lock()
        let req = request
        let installed = tapInstalled
        running = false
        tapInstalled = false
        request = nil
        task?.cancel()
        task = nil
        recognizer = nil
        onPartial = nil
        onFinal = nil
        signalFinalLocked()
        lock.unlock()
        req?.endAudio()
        if engine.isRunning { engine.stop() }
        if installed { engine.inputNode.removeTap(onBus: 0) }
    }
}

/// Daemon-facing facade combining permissions, file transcription and live capture.
public final class VoiceService: @unchecked Sendable {
    private let live = LiveSpeechRecognizer()
    private let lock = NSLock()

    public init() {}

    public var isListening: Bool { live.isRunning }

    public func permissions(request: Bool = false) -> VoicePermissionSnapshot {
        if request {
            _ = VoicePermissions.requestSpeech()
            _ = VoicePermissions.requestMicrophone()
        }
        return VoicePermissionSnapshot(
            speech: VoicePermissions.speechStatus(),
            microphone: VoicePermissions.microphoneStatus()
        )
    }

    public func transcribe(
        fileURL: URL,
        locale: String = "zh-CN",
        timeout: TimeInterval = 30
    ) throws -> String {
        try SpeechFileTranscriber.transcribe(fileURL: fileURL, locale: locale, timeout: timeout)
    }

    public func start(
        locale: String = "zh-CN",
        onPartial: ((String) -> Void)? = nil,
        onFinal: ((String) -> Void)? = nil
    ) throws {
        lock.lock()
        defer { lock.unlock() }
        try live.start(locale: locale, onPartial: onPartial, onFinal: onFinal)
    }

    public func stop(timeout: TimeInterval = 3.0) -> String {
        lock.lock()
        defer { lock.unlock() }
        return live.stop(timeout: timeout)
    }

    public func cancel() {
        lock.lock()
        defer { lock.unlock() }
        live.cancel()
    }

    public var lastError: VoiceError? { live.lastError }
}
