import Foundation

public enum DaemonClientError: Error, LocalizedError, Equatable {
    case binaryNotFound
    case notRunning
    case timeout(String)
    case rpc(RPCError)
    case processFailed(String)
    case invalidResponse

    public var errorDescription: String? {
        switch self {
        case .binaryNotFound:
            return "未找到 thunder-agentd 可执行文件"
        case .notRunning:
            return "thunder-agentd 未运行"
        case .timeout(let type):
            return "请求超时: \(type)"
        case .rpc(let error):
            return "\(error.code): \(error.message)"
        case .processFailed(let message):
            return "daemon 进程错误: \(message)"
        case .invalidResponse:
            return "daemon 返回了无法解析的响应"
        }
    }
}

public enum DaemonConnectionState: Equatable, Sendable {
    case stopped
    case starting
    case running(pid: Int32)
    case unavailable
    case crashed(String)

    public var label: String {
        switch self {
        case .stopped: return "未连接"
        case .starting: return "启动中"
        case .running(let pid): return "已连接 (pid \(pid))"
        case .unavailable: return "未找到 daemon"
        case .crashed(let reason): return "已断开: \(reason)"
        }
    }
}

public struct DaemonClientConfiguration: Sendable {
    public var binaryURL: URL?
    public var arguments: [String]
    public var requestTimeout: TimeInterval
    public var autoRestart: Bool
    public var restartDelay: TimeInterval
    public var maxRestartDelay: TimeInterval

    public init(
        binaryURL: URL? = DaemonBinaryLocator.resolve(),
        arguments: [String] = [],
        requestTimeout: TimeInterval = 10,
        autoRestart: Bool = true,
        restartDelay: TimeInterval = 0.5,
        maxRestartDelay: TimeInterval = 5
    ) {
        self.binaryURL = binaryURL
        self.arguments = arguments
        self.requestTimeout = requestTimeout
        self.autoRestart = autoRestart
        self.restartDelay = restartDelay
        self.maxRestartDelay = maxRestartDelay
    }
}

/// Spawns `thunder-agentd` and speaks newline-delimited JSON over stdin/stdout.
public final class DaemonClient: @unchecked Sendable {
    public typealias EventHandler = (DaemonEvent) -> Void
    public typealias LogHandler = (String) -> Void
    public typealias StateHandler = (DaemonConnectionState) -> Void

    public var onEvent: EventHandler?
    public var onLog: LogHandler?
    public var onConnectionState: StateHandler?

    private let configuration: DaemonClientConfiguration
    private let queue = DispatchQueue(label: "com.thunderagent.daemon-client")
    private let callbackQueue: DispatchQueue

    private struct PendingRequest {
        let type: String
        let continuation: CheckedContinuation<JSONValue, Error>
        let timeoutWork: DispatchWorkItem
    }

    private var process: Process?
    private var stdinPipe: Pipe?
    private var stdoutPipe: Pipe?
    private var stderrPipe: Pipe?
    private var stdoutBuffer = Data()
    private var pending: [String: PendingRequest] = [:]
    private var nextRequestID = 0
    private var restartAttempt = 0
    private var restartGeneration = 0
    private var started = false
    private var intentionallyStopped = false

    public init(
        configuration: DaemonClientConfiguration = DaemonClientConfiguration(),
        callbackQueue: DispatchQueue = .main
    ) {
        self.configuration = configuration
        self.callbackQueue = callbackQueue
    }

    // MARK: - Lifecycle

    public func start() {
        queue.async { [weak self] in
            guard let self, !self.started else { return }
            self.started = true
            self.intentionallyStopped = false
            self.restartAttempt = 0
            self.launchLocked()
        }
    }

    public func stop() {
        queue.async { [weak self] in
            guard let self else { return }
            self.started = false
            self.intentionallyStopped = true
            self.restartGeneration += 1
            self.teardownProcessLocked(reason: "stopped", notify: false)
            self.failPendingLocked(with: DaemonClientError.notRunning)
            self.notifyState(.stopped)
        }
    }

    private func launchLocked() {
        guard process == nil else { return }
        guard let binaryURL = configuration.binaryURL else {
            notifyLog("未找到 thunder-agentd（可用 THUNDER_AGENTD_BIN 指定路径）")
            notifyState(.unavailable)
            scheduleRestartLocked()
            return
        }
        notifyState(.starting)

        let proc = Process()
        proc.executableURL = binaryURL
        proc.arguments = configuration.arguments
        let stdinPipe = Pipe()
        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        proc.standardInput = stdinPipe
        proc.standardOutput = stdoutPipe
        proc.standardError = stderrPipe

        stdoutPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else { return }
            self?.queue.async { self?.consumeLocked(data) }
        }
        stderrPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return }
            for line in text.split(whereSeparator: \.isNewline) where !line.isEmpty {
                self?.notifyLog("daemon stderr: \(line)")
            }
        }
        proc.terminationHandler = { [weak self] finished in
            self?.queue.async { self?.processTerminatedLocked(finished) }
        }

        self.process = proc
        self.stdinPipe = stdinPipe
        self.stdoutPipe = stdoutPipe
        self.stderrPipe = stderrPipe
        self.stdoutBuffer.removeAll(keepingCapacity: true)

        do {
            try proc.run()
            restartAttempt = 0
            notifyLog("已启动 thunder-agentd: \(binaryURL.path) (pid \(proc.processIdentifier))")
            notifyState(.running(pid: proc.processIdentifier))
        } catch {
            self.process = nil
            self.stdinPipe = nil
            self.stdoutPipe = nil
            self.stderrPipe = nil
            notifyLog("启动 thunder-agentd 失败: \(error.localizedDescription)")
            notifyState(.crashed(error.localizedDescription))
            scheduleRestartLocked()
        }
    }

    private func processTerminatedLocked(_ finished: Process) {
        guard process === finished else { return }
        let status = finished.terminationStatus
        teardownProcessLocked(reason: "terminated", notify: false)
        failPendingLocked(with: DaemonClientError.processFailed("daemon exited (\(status))"))
        if intentionallyStopped || !started {
            notifyState(.stopped)
            return
        }
        notifyState(.crashed("exit \(status)"))
        scheduleRestartLocked()
    }

    private func teardownProcessLocked(reason: String, notify: Bool) {
        stdoutPipe?.fileHandleForReading.readabilityHandler = nil
        stderrPipe?.fileHandleForReading.readabilityHandler = nil
        if let proc = process, proc.isRunning {
            proc.terminationHandler = nil
            proc.terminate()
        }
        process = nil
        stdinPipe = nil
        stdoutPipe = nil
        stderrPipe = nil
        stdoutBuffer.removeAll(keepingCapacity: true)
    }

    private func scheduleRestartLocked() {
        guard configuration.autoRestart, started, !intentionallyStopped else { return }
        restartGeneration += 1
        let generation = restartGeneration
        let delay = min(
            configuration.maxRestartDelay,
            configuration.restartDelay * pow(2, Double(min(restartAttempt, 6)))
        )
        restartAttempt += 1
        notifyLog(String(format: "将在 %.1f 秒后重启 daemon", delay))
        queue.asyncAfter(deadline: .now() + delay) { [weak self] in
            guard let self else { return }
            guard self.started, !self.intentionallyStopped,
                  self.restartGeneration == generation, self.process == nil else { return }
            self.launchLocked()
        }
    }

    // MARK: - Reading

    private func consumeLocked(_ data: Data) {
        stdoutBuffer.append(data)
        while let newlineIndex = stdoutBuffer.firstIndex(of: 0x0A) {
            let lineData = stdoutBuffer.subdata(in: stdoutBuffer.startIndex..<newlineIndex)
            stdoutBuffer.removeSubrange(stdoutBuffer.startIndex...newlineIndex)
            guard let line = String(data: lineData, encoding: .utf8) else { continue }
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            handleLineLocked(trimmed)
        }
    }

    private func handleLineLocked(_ line: String) {
        guard let message = ProtocolCodec.parseLine(line) else {
            notifyLog("无法解析的 daemon 输出: \(line.prefix(200))")
            return
        }
        switch message {
        case .response(let response):
            guard let id = response.id, let entry = pending.removeValue(forKey: id) else { return }
            entry.timeoutWork.cancel()
            if response.ok {
                entry.continuation.resume(returning: response.result ?? .null)
            } else {
                let error = response.error ?? RPCError(code: "unknown", message: "unknown error")
                entry.continuation.resume(throwing: DaemonClientError.rpc(error))
            }
        case .event(let event):
            let handler = onEvent
            callbackQueue.async { handler?(event) }
        }
    }

    // MARK: - Sending

    public func send(_ request: RPCRequest, timeout: TimeInterval? = nil) async throws -> JSONValue {
        try await withCheckedThrowingContinuation { continuation in
            queue.async { [weak self] in
                guard let self else {
                    continuation.resume(throwing: DaemonClientError.notRunning)
                    return
                }
                guard let process = self.process, process.isRunning else {
                    continuation.resume(throwing: DaemonClientError.notRunning)
                    return
                }
                self.nextRequestID += 1
                let id = request.id ?? "req-\(self.nextRequestID)"
                let line = RPCRequest(id: id, type: request.type, params: request.params).encodedLine()
                let effectiveTimeout = timeout ?? self.configuration.requestTimeout
                let timeoutWork = DispatchWorkItem { [weak self] in
                    guard let self else { return }
                    self.queue.async {
                        if let entry = self.pending.removeValue(forKey: id) {
                            entry.timeoutWork.cancel()
                            entry.continuation.resume(throwing: DaemonClientError.timeout(request.type))
                        }
                    }
                }
                self.pending[id] = PendingRequest(
                    type: request.type,
                    continuation: continuation,
                    timeoutWork: timeoutWork
                )
                self.queue.asyncAfter(deadline: .now() + effectiveTimeout, execute: timeoutWork)
                do {
                    try self.writeLineLocked(line)
                } catch {
                    if let entry = self.pending.removeValue(forKey: id) {
                        entry.timeoutWork.cancel()
                        entry.continuation.resume(throwing: DaemonClientError.processFailed(error.localizedDescription))
                    }
                }
            }
        }
    }

    private func writeLineLocked(_ line: String) throws {
        guard let handle = stdinPipe?.fileHandleForWriting else {
            throw DaemonClientError.notRunning
        }
        try handle.write(contentsOf: Data((line + "\n").utf8))
    }

    private func failPendingLocked(with error: Error) {
        let entries = pending
        pending.removeAll()
        for (_, entry) in entries {
            entry.timeoutWork.cancel()
            entry.continuation.resume(throwing: error)
        }
    }

    // MARK: - Convenience API

    public func ping(timeout: TimeInterval? = nil) async throws -> JSONValue {
        try await send(.ping(), timeout: timeout)
    }

    public func fetchPermissions(request: Bool = false) async throws -> PermissionSnapshot {
        let result = try await send(.permissions(request: request))
        guard let snapshot = ProtocolCodec.parsePermissions(result: result) else {
            throw DaemonClientError.invalidResponse
        }
        return snapshot
    }

    public func exec(action: JSONValue, epoch: Int? = nil) async throws -> JSONValue {
        try await send(.exec(action: action, epoch: epoch))
    }

    public func cancel(epoch: Int? = nil) async throws -> JSONValue {
        try await send(.cancel(epoch: epoch))
    }

    public func registerHotkey(id: String, accelerator: String) async throws -> JSONValue {
        try await send(.hotkey(op: "register", id: id, accelerator: accelerator))
    }

    public func unregisterHotkey(id: String) async throws -> JSONValue {
        try await send(.hotkey(op: "unregister", id: id))
    }

    public func streamStart(fps: Double = 5, format: String = "jpeg") async throws -> JSONValue {
        try await send(.streamStart(fps: fps, format: format))
    }

    public func streamStop(streamID: String? = nil) async throws -> JSONValue {
        try await send(.streamStop(streamID: streamID))
    }

    // MARK: - Callback helpers

    private func notifyLog(_ message: String) {
        let handler = onLog
        callbackQueue.async { handler?(message) }
    }

    private func notifyState(_ state: DaemonConnectionState) {
        let handler = onConnectionState
        callbackQueue.async { handler?(state) }
    }
}
