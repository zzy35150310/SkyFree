import Foundation
import CoreGraphics

public final class Daemon: @unchecked Sendable {
    private let captureManager = CaptureManager()
    private let axCache = AXElementCache()
    private let epochController = EpochController()
    private lazy var executor = ActionExecutor(axCache: axCache, epochController: epochController)
    private let hotkeys = HotkeyManager()
    private let voice = VoiceService()
    private let overlay = OverlayManager()

    private let writeLock = NSLock()
    private var lastPermissions: PermissionSnapshot?
    private var permissionTimer: Timer?
    private var signalSources: [DispatchSourceSignal] = []
    private let startedAt = Date()
    private var started = false

    public init() {}

    public func start() {
        guard !started else { return }
        started = true

        hotkeys.onEvent = { [weak self] name, data in
            self?.emit(event: name, data: data)
        }
        // Event tap + global hotkeys are opt-in: only start when a hotkey is registered,
        // so the app does not ask for Input Monitoring on launch.

        let initial = Permissions.snapshot(request: false)
        lastPermissions = initial

        let timer = Timer(timeInterval: 2.0, repeats: true) { [weak self] _ in
            self?.pollPermissions()
        }
        RunLoop.main.add(timer, forMode: .common)
        permissionTimer = timer

        installSignalHandlers()

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            self?.readLoop()
        }
    }

    private func installSignalHandlers() {
        for sig in [SIGINT, SIGTERM] {
            signal(sig, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: sig, queue: .main)
            source.setEventHandler { [weak self] in
                self?.shutdown()
            }
            source.resume()
            signalSources.append(source)
        }
    }

    private func readLoop() {
        while let line = readLine(strippingNewline: true) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            handleLine(trimmed)
        }
        DispatchQueue.main.async { [weak self] in
            self?.shutdown()
        }
    }

    private func handleLine(_ line: String) {
        let request: Request
        do {
            request = try ProtocolCodec.decodeRequest(line: line)
        } catch let error as ProtocolError {
            writeResponse(ProtocolCodec.errorResponse(id: nil, code: error.code, message: error.message))
            return
        } catch {
            writeResponse(ProtocolCodec.errorResponse(id: nil, code: "invalid_json", message: error.localizedDescription))
            return
        }

        let response = process(request)
        writeResponse(response)

        if request.type == "shutdown" {
            DispatchQueue.main.async { [weak self] in
                self?.shutdown()
            }
        }
    }

    private func process(_ request: Request) -> Response {
        let id = request.id
        let params: JSONValue = request.params ?? .object([:])

        switch request.type {
        case "ping":
            let result = JSONValue.object([
                "pong": .bool(true),
                "version": .string(thunderDaemonVersion),
                "pid": .number(Double(getpid())),
                "uptime_ms": .number((Date().timeIntervalSince(startedAt) * 1000).rounded())
            ])
            return ProtocolCodec.okResponse(id: id, result: result)

        case "permissions":
            let wantsRequest = params["request"]?.boolValue ?? false
            let snapshot = Permissions.snapshot(request: wantsRequest)
            updatePermissions(snapshot, emit: true)
            if wantsRequest && !hotkeys.eventTapActive {
                DispatchQueue.main.async { [weak self] in
                    self?.hotkeys.reinstallEventTap()
                }
            }
            do {
                return ProtocolCodec.okResponse(id: id, result: try JSONValue.fromEncodable(snapshot))
            } catch {
                return ProtocolCodec.errorResponse(id: id, code: "internal_error", message: error.localizedDescription)
            }

        case "capture":
            let format = ImageFormat(rawValue: params["format"]?.stringValue?.lowercased() ?? "png") ?? .png
            let options = CaptureOptions(
                displayIndex: params["display"]?.intValue ?? params["display_index"]?.intValue,
                windowID: (params["window_id"]?.intValue ?? params["window"]?.intValue).map { UInt32($0) },
                includeCursor: params["include_cursor"]?.boolValue ?? false,
                path: params["path"]?.stringValue,
                format: format,
                jpegQuality: params["quality"]?.doubleValue ?? 0.8
            )
            do {
                let result = try captureManager.capture(options)
                return ProtocolCodec.okResponse(id: id, result: try JSONValue.fromEncodable(result))
            } catch let error as CaptureError {
                return ProtocolCodec.errorResponse(id: id, code: error.code, message: error.localizedDescription)
            } catch {
                return ProtocolCodec.errorResponse(id: id, code: "capture_failed", message: error.localizedDescription)
            }

        case "ax_snapshot":
            let pid = params["pid"]?.intValue.map { Int32($0) }
            let maxNodes = params["max_nodes"]?.intValue ?? 300
            let maxDepth = params["max_depth"]?.intValue ?? 8
            do {
                let result = try AXTree.snapshot(
                    pid: pid,
                    maxNodes: maxNodes,
                    maxDepth: maxDepth,
                    cache: axCache
                )
                return ProtocolCodec.okResponse(id: id, result: try JSONValue.fromEncodable(result))
            } catch let error as AXTreeError {
                let code: String
                switch error {
                case .notTrusted:
                    code = "permission_denied"
                case .noFrontmostApplication, .appNotRunning:
                    code = "not_found"
                }
                return ProtocolCodec.errorResponse(id: id, code: code, message: error.localizedDescription)
            } catch {
                return ProtocolCodec.errorResponse(id: id, code: "ax_failed", message: error.localizedDescription)
            }

        case "exec":
            let actionValue = params["action"] ?? request.params ?? .null
            let action: Action
            do {
                action = try Action.parse(actionValue)
            } catch {
                return ProtocolCodec.errorResponse(id: id, code: "invalid_request", message: error.localizedDescription)
            }
            let epoch = params["epoch"]?.intValue
            do {
                let outcome = try executor.execute(action, epoch: epoch)
                return ProtocolCodec.okResponse(id: id, result: try JSONValue.fromEncodable(outcome))
            } catch let error as ActionError {
                return ProtocolCodec.errorResponse(id: id, code: error.code, message: error.localizedDescription)
            } catch {
                return ProtocolCodec.errorResponse(id: id, code: "action_failed", message: error.localizedDescription)
            }

        case "cancel":
            let epoch = params["epoch"]?.intValue
            let current = epochController.cancel(epoch: epoch)
            let result = JSONValue.object([
                "cancelled": .bool(true),
                "epoch": .number(Double(current))
            ])
            return ProtocolCodec.okResponse(id: id, result: result)

        case "hotkey":
            return handleHotkey(id: id, params: params)

        case "overlay_show":
            let annotations: [OverlayAnnotation]
            do {
                annotations = try OverlayAnnotation.parseList(params["annotations"] ?? .null)
            } catch let error as OverlayError {
                return ProtocolCodec.errorResponse(id: id, code: "invalid_request", message: error.localizedDescription)
            } catch {
                return ProtocolCodec.errorResponse(id: id, code: "invalid_request", message: error.localizedDescription)
            }
            let durationMs = params["duration_ms"]?.intValue
            if let durationMs, durationMs < 0 {
                return ProtocolCodec.errorResponse(
                    id: id,
                    code: "invalid_request",
                    message: "'duration_ms' must be >= 0"
                )
            }
            runOnMainSync { [overlay = self.overlay] in
                overlay.show(annotations: annotations, durationMs: durationMs)
            }
            return ProtocolCodec.okResponse(
                id: id,
                result: .object([
                    "ok": .bool(true),
                    "count": .number(Double(annotations.count))
                ])
            )

        case "overlay_clear":
            runOnMainSync { [overlay = self.overlay] in
                overlay.clear()
            }
            return ProtocolCodec.okResponse(id: id, result: .object(["ok": .bool(true)]))

        case "overlay_cursor":
            guard let x = params["x"]?.doubleValue, let y = params["y"]?.doubleValue else {
                return ProtocolCodec.errorResponse(id: id, code: "invalid_request", message: "overlay_cursor requires x and y")
            }
            let cursorID = params["id"]?.stringValue ?? "agent"
            let label = params["label"]?.stringValue
            let color = params["color"]?.stringValue
            let fontSize = params["font_size"]?.doubleValue
            runOnMainSync { [overlay = self.overlay] in
                overlay.showCursor(id: cursorID, x: x, y: y, label: label, color: color, fontSize: fontSize)
            }
            return ProtocolCodec.okResponse(id: id, result: .object(["ok": .bool(true), "id": .string(cursorID)]))

        case "overlay_cursor_animate":
            let cursorID = params["id"]?.stringValue ?? "agent"
            let label = params["label"]?.stringValue
            let color = params["color"]?.stringValue
            let durationMs = params["duration_ms"]?.intValue ?? 300
            guard let rawPoints = params["points"]?.arrayValue, !rawPoints.isEmpty else {
                return ProtocolCodec.errorResponse(id: id, code: "invalid_request", message: "overlay_cursor_animate requires non-empty points")
            }
            var points: [CGPoint] = []
            for item in rawPoints {
                if let x = item["x"]?.doubleValue, let y = item["y"]?.doubleValue {
                    points.append(CGPoint(x: x, y: y))
                } else if let pair = item.arrayValue, pair.count >= 2,
                          let x = pair[0].doubleValue, let y = pair[1].doubleValue {
                    points.append(CGPoint(x: x, y: y))
                }
            }
            guard !points.isEmpty else {
                return ProtocolCodec.errorResponse(id: id, code: "invalid_request", message: "overlay_cursor_animate points must contain x/y")
            }
            runOnMainSync { [overlay = self.overlay] in
                overlay.animateCursor(id: cursorID, points: points, durationMs: durationMs, label: label, color: color)
            }
            return ProtocolCodec.okResponse(id: id, result: .object(["ok": .bool(true), "id": .string(cursorID), "points": .number(Double(points.count))]))

        case "overlay_cursors_clear":
            runOnMainSync { [overlay = self.overlay] in
                overlay.clearCursors()
            }
            return ProtocolCodec.okResponse(id: id, result: .object(["ok": .bool(true)]))

        case "stream_start":
            let format = ImageFormat(rawValue: params["format"]?.stringValue?.lowercased() ?? "jpeg") ?? .jpeg
            let options = StreamOptions(
                displayIndex: params["display"]?.intValue ?? params["display_index"]?.intValue,
                windowID: (params["window_id"]?.intValue ?? params["window"]?.intValue).map { UInt32($0) },
                fps: params["fps"]?.doubleValue ?? 10,
                includeCursor: params["include_cursor"]?.boolValue ?? false,
                format: format,
                jpegQuality: params["quality"]?.doubleValue ?? 0.6
            )
            do {
                let result = try captureManager.startStream(options: options) { [weak self] frame in
                    guard let self else { return }
                    if let value = try? JSONValue.fromEncodable(frame) {
                        self.emit(event: "frame", data: value)
                    }
                }
                return ProtocolCodec.okResponse(id: id, result: try JSONValue.fromEncodable(result))
            } catch let error as CaptureError {
                return ProtocolCodec.errorResponse(id: id, code: error.code, message: error.localizedDescription)
            } catch {
                return ProtocolCodec.errorResponse(id: id, code: "capture_failed", message: error.localizedDescription)
            }

        case "stream_stop":
            let streamID = params["stream_id"]?.stringValue
            do {
                let stopped = try captureManager.stopStream(id: streamID)
                return ProtocolCodec.okResponse(
                    id: id,
                    result: .object(["stopped": .number(Double(stopped))])
                )
            } catch let error as CaptureError {
                return ProtocolCodec.errorResponse(id: id, code: error.code, message: error.localizedDescription)
            } catch {
                return ProtocolCodec.errorResponse(id: id, code: "capture_failed", message: error.localizedDescription)
            }

        case "voice_permissions":
            let wantsRequest = params["request"]?.boolValue ?? false
            let snapshot = voice.permissions(request: wantsRequest)
            guard let value = try? JSONValue.fromEncodable(snapshot) else {
                return ProtocolCodec.errorResponse(id: id, code: "internal_error", message: "failed to encode voice permissions")
            }
            return ProtocolCodec.okResponse(id: id, result: value)

        case "voice_transcribe":
            guard let path = params["file"]?.stringValue ?? params["path"]?.stringValue, !path.isEmpty else {
                return ProtocolCodec.errorResponse(
                    id: id,
                    code: "invalid_request",
                    message: "voice_transcribe requires 'file' or 'path'"
                )
            }
            let locale = params["locale"]?.stringValue ?? "zh-CN"
            let timeout = params["timeout"]?.doubleValue ?? 30
            do {
                let text = try voice.transcribe(
                    fileURL: URL(fileURLWithPath: path),
                    locale: locale,
                    timeout: timeout
                )
                return ProtocolCodec.okResponse(
                    id: id,
                    result: .object([
                        "text": .string(text),
                        "locale": .string(locale),
                        "source": .string("file")
                    ])
                )
            } catch let error as VoiceError {
                return voiceErrorResponse(id: id, error: error)
            } catch {
                return ProtocolCodec.errorResponse(id: id, code: "recognition_failed", message: error.localizedDescription)
            }

        case "voice_start":
            let locale = params["locale"]?.stringValue ?? "zh-CN"
            do {
                try voice.start(
                    locale: locale,
                    onPartial: { [weak self] text in
                        self?.emit(event: "voice_partial", data: .object([
                            "text": .string(text),
                            "locale": .string(locale)
                        ]))
                    },
                    onFinal: { [weak self] text in
                        self?.emit(event: "voice_final", data: .object([
                            "text": .string(text),
                            "locale": .string(locale)
                        ]))
                    }
                )
                return ProtocolCodec.okResponse(
                    id: id,
                    result: .object(["started": .bool(true), "locale": .string(locale)])
                )
            } catch let error as VoiceError {
                return voiceErrorResponse(id: id, error: error)
            } catch {
                return ProtocolCodec.errorResponse(id: id, code: "no_audio", message: error.localizedDescription)
            }

        case "voice_stop":
            let timeout = params["timeout"]?.doubleValue ?? 3.0
            let text = voice.stop(timeout: timeout)
            var result: [String: JSONValue] = [
                "text": .string(text),
                "stopped": .bool(true)
            ]
            if let error = voice.lastError {
                result["error"] = .object([
                    "code": .string(error.code),
                    "message": .string(error.message),
                    "guidance": error.guidance.map { .string($0) } ?? .null
                ])
            }
            return ProtocolCodec.okResponse(id: id, result: .object(result))

        case "shutdown":
            return ProtocolCodec.okResponse(
                id: id,
                result: .object(["ok": .bool(true), "shutting_down": .bool(true)])
            )

        default:
            return ProtocolCodec.errorResponse(
                id: id,
                code: "unknown_type",
                message: "Unknown request type '\(request.type)'"
            )
        }
    }

    private func runOnMainSync(_ block: @escaping () -> Void) {
        if Thread.isMainThread {
            block()
        } else {
            DispatchQueue.main.sync(execute: block)
        }
    }

    private func voiceErrorResponse(id: JSONValue?, error: VoiceError) -> Response {
        var details: [String: JSONValue] = [:]
        if let guidance = error.guidance {
            details["guidance"] = .string(guidance)
        }
        return ProtocolCodec.errorResponse(
            id: id,
            code: error.code,
            message: error.message,
            details: details.isEmpty ? nil : .object(details)
        )
    }

    private func handleHotkey(id: JSONValue?, params: JSONValue) -> Response {
        let op = (params["op"]?.stringValue ?? params["action"]?.stringValue ?? "list").lowercased()
        switch op {
        case "register":
            guard let hotkeyID = params["id"]?.stringValue,
                  let accelerator = params["accelerator"]?.stringValue else {
                return ProtocolCodec.errorResponse(
                    id: id,
                    code: "invalid_request",
                    message: "hotkey register requires 'id' and 'accelerator'"
                )
            }
            var info: HotkeyInfo?
            var failure: Error?
            DispatchQueue.main.sync {
                do {
                    hotkeys.start()
                    info = try hotkeys.register(id: hotkeyID, accelerator: accelerator)
                } catch {
                    failure = error
                }
            }
            if let failure {
                return ProtocolCodec.errorResponse(id: id, code: "hotkey_failed", message: failure.localizedDescription)
            }
            guard let info, let value = try? JSONValue.fromEncodable(info) else {
                return ProtocolCodec.errorResponse(id: id, code: "internal_error", message: "failed to encode hotkey info")
            }
            return ProtocolCodec.okResponse(id: id, result: value)

        case "unregister":
            guard let hotkeyID = params["id"]?.stringValue else {
                return ProtocolCodec.errorResponse(
                    id: id,
                    code: "invalid_request",
                    message: "hotkey unregister requires 'id'"
                )
            }
            var failure: Error?
            DispatchQueue.main.sync {
                do {
                    try hotkeys.unregister(id: hotkeyID)
                } catch {
                    failure = error
                }
            }
            if let failure {
                return ProtocolCodec.errorResponse(id: id, code: "not_found", message: failure.localizedDescription)
            }
            return ProtocolCodec.okResponse(
                id: id,
                result: .object(["unregistered": .string(hotkeyID)])
            )

        case "reinstall_tap", "refresh_tap":
            DispatchQueue.main.async { [weak self] in
                self?.hotkeys.reinstallEventTap()
            }
            return ProtocolCodec.okResponse(id: id, result: .object(["ok": .bool(true)]))

        case "list":
            var infos: [HotkeyInfo] = []
            var tapActive = false
            DispatchQueue.main.sync {
                infos = hotkeys.list()
                tapActive = hotkeys.eventTapActive
            }
            let encoded = (try? JSONValue.fromEncodable(infos)) ?? .array([])
            return ProtocolCodec.okResponse(
                id: id,
                result: .object([
                    "hotkeys": encoded,
                    "event_tap": .bool(tapActive)
                ])
            )

        default:
            return ProtocolCodec.errorResponse(
                id: id,
                code: "invalid_request",
                message: "Unknown hotkey op '\(op)'"
            )
        }
    }

    private func updatePermissions(_ snapshot: PermissionSnapshot, emit shouldEmit: Bool) {
        let previous = lastPermissions
        lastPermissions = snapshot
        guard shouldEmit, let previous, previous != snapshot else { return }
        guard let currentValue = try? JSONValue.fromEncodable(snapshot),
              let previousValue = try? JSONValue.fromEncodable(previous) else {
            return
        }
        self.emit(event: "permission_changed", data: .object([
            "permissions": currentValue,
            "previous": previousValue
        ]))
    }

    private func pollPermissions() {
        let snapshot = Permissions.snapshot(request: false)
        updatePermissions(snapshot, emit: true)
    }

    public func emit(event: String, data: JSONValue?) {
        let message = EventMessage(event: event, data: data)
        guard let line = try? ProtocolCodec.encodeEvent(message) else { return }
        writeRaw(line)
    }

    private func writeResponse(_ response: Response) {
        guard let line = try? ProtocolCodec.encodeResponse(response) else { return }
        writeRaw(line)
    }

    private func writeRaw(_ line: String) {
        let data = Data((line + "\n").utf8)
        writeLock.lock()
        defer { writeLock.unlock() }
        FileHandle.standardOutput.write(data)
    }

    public func shutdown() {
        voice.cancel()
        captureManager.stopAllStreams()
        hotkeys.stop()
        runOnMainSync { [overlay = self.overlay] in
            overlay.clear()
        }
        permissionTimer?.invalidate()
        permissionTimer = nil
        exit(0)
    }
}
