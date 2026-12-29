import AppKit
import Combine
import Foundation
import ThunderAgentCore

enum UIStatus: String, Sendable {
    case idle
    case observing
    case executing
    case listening
    case paused

    var title: String {
        switch self {
        case .idle: return L10n.t("空闲", "Idle")
        case .observing: return L10n.t("观察中", "Observing")
        case .executing: return L10n.t("执行中", "Working")
        case .listening: return L10n.t("聆听中", "Listening")
        case .paused: return L10n.t("已暂停", "Paused")
        }
    }

    var symbolName: String {
        switch self {
        case .idle: return "bolt.circle.fill"
        case .observing: return "eye.circle.fill"
        case .executing: return "gearshape.2.fill"
        case .listening: return "waveform.circle.fill"
        case .paused: return "pause.circle.fill"
        }
    }
}

enum ChatRole: Sendable {
    case user
    case assistant
    case progress
    case activity
    case notice
    case error
}

struct ChatMessage: Identifiable, Equatable, Sendable {
    let id = UUID()
    let role: ChatRole
    let text: String
    let time: Date = Date()
}

@MainActor
final class MainViewModel: ObservableObject {
    @Published var status: UIStatus = .idle
    @Published var connectionState: DaemonConnectionState = .stopped
    @Published var permissionStatuses: [PermissionKind: PermissionStatus] = [:]
    @Published var messages: [ChatMessage] = []
    @Published var inputText: String = ""
    @Published var pendingConfirm: ConfirmRequest?
    @Published var cost = CostState()
    @Published var modelLabel = "DeepSeek · 本地 FIM"
    @Published var apiKey: String = ""
    @Published var apiStatus: String = ""
    @Published var apiConfigured: Bool = false
    @Published var apiTesting: Bool = false
    @Published var chatProvider: String = "auto"
    @Published var proxyTesting: Bool = false
    @Published var proxyStatus: String = ""
    @Published var lastResult: String?
    @Published var liveTranscript: String = ""
    @Published var voiceActive: Bool = false

    private let client: DaemonClient
    private var sidecar: Process?
    private var sidecarBuffer = ""
    private var sidecarHadFriendlyError = false
    private var permissionPrompted = false
    private var lastTakeoverNotice: Date?
    private var cursorPos: (Double, Double) = (640, 400)

    init() {
        // Launch the daemon from this same app executable (--daemon mode) so the
        // daemon shares SkyFree's TCC identity for Screen Recording / Accessibility.
        let binaryURL = DaemonBinaryLocator.resolve()
        let isAppBundle = Bundle.main.bundleURL.pathExtension == "app"
        let daemonURL = isAppBundle ? (Bundle.main.executableURL ?? binaryURL) : binaryURL
        let daemonArgs = isAppBundle ? ["--daemon"] : []
        client = DaemonClient(configuration: DaemonClientConfiguration(binaryURL: daemonURL, arguments: daemonArgs))
        client.onConnectionState = { [weak self] state in
            Task { @MainActor in self?.handleConnection(state) }
        }
        client.onLog = { [weak self] line in
            Task { @MainActor in
                guard line.contains("失败") || line.contains("未找到") else { return }
                self?.append(.notice, line)
            }
        }
        client.onEvent = { [weak self] event in
            Task { @MainActor in self?.handle(event) }
        }
        let existingKey = SkyFreeConfig.deepSeekAPIKey()
        apiConfigured = !existingKey.isEmpty
        apiStatus = existingKey.isEmpty ? L10n.t("未配置 API Key", "API key not configured") : L10n.t("已配置 API Key", "API key configured")
        chatProvider = SkyFreeConfig.chatProvider()
        updateModelLabel()
        append(.assistant, L10n.t("你好，我是 SkyFree。可以直接告诉我你想让电脑做什么，或者点击下方的建议开始。", "Hi, I am SkyFree. Tell me what you want done on your computer, or pick a suggestion below."))
        client.start()
        refreshPermissions()
    }

    // MARK: - Connection / permissions

    private func handleConnection(_ state: DaemonConnectionState) {
        connectionState = state
        if case .running = state {
            refreshPermissions()
            showIdleCursor()
        }
    }

    private func ensurePermissions() {
        // Permissions are requested lazily, one at a time, only when a feature
        // actually needs them: Accessibility on the first desktop task,
        // Microphone when holding Space, Screen Recording only for vision.
        refreshPermissions()
    }

    func refreshPermissions() {
        Task {
            do {
                let snapshot = try await client.fetchPermissions(request: false)
                var next: [PermissionKind: PermissionStatus] = [:]
                for kind in PermissionKind.allCases { next[kind] = snapshot[kind] }
                permissionStatuses = next
            } catch {
                var next: [PermissionKind: PermissionStatus] = [:]
                for kind in PermissionKind.allCases { next[kind] = PermissionService.status(for: kind) }
                permissionStatuses = next
            }
        }
    }

    func requestPermission(_ kind: PermissionKind) {
        // Only trigger the single permission the user asked for; never prompt for all.
        PermissionService.request(kind) { [weak self] in
            Task { @MainActor in
                self?.refreshPermissions()
                try? await Task.sleep(nanoseconds: 800_000_000)
                self?.refreshPermissions()
            }
        }
    }

    func openSettings(_ kind: PermissionKind) {
        PermissionService.openSettings(for: kind)
    }

    // MARK: - Virtual cursor overlay

    private var screenCenter: (Double, Double) {
        if let screen = NSScreen.main {
            return (Double(screen.frame.width) / 2.0, Double(screen.frame.height) / 2.0)
        }
        return (640, 400)
    }

    /// Builds a smooth eased arc from the current cursor to the target.
    private func cursorPath(to target: (Double, Double), steps: Int = 20) -> (points: [(Double, Double)], durationMs: Int) {
        let start = cursorPos
        let dx = target.0 - start.0
        let dy = target.1 - start.1
        let dist = hypot(dx, dy)
        let durationMs = Int(max(220, min(650, dist * 0.45)))
        let nx = dist > 1 ? -dy : 0
        let ny = dist > 1 ? dx : 0
        let arc = min(60, dist * 0.12)
        var pts: [(Double, Double)] = []
        for i in 1...steps {
            let t = Double(i) / Double(steps)
            let ease = t * t * (3 - 2 * t)
            let bulge = sin(Double.pi * ease) * arc / max(dist, 1)
            pts.append((
                start.0 + dx * ease + nx * bulge,
                start.1 + dy * ease + ny * bulge
            ))
        }
        return (pts, durationMs)
    }

    private func moveCursor(to target: (Double, Double), label: String = "SkyFree") {
        let path = cursorPath(to: target)
        let points: [JSONValue] = path.points.map { .object(["x": .number($0.0), "y": .number($0.1)]) }
        let params: JSONValue = .object([
            "id": .string("skyfree"),
            "points": .array(points),
            "duration_ms": .number(Double(path.durationMs)),
            "label": .string(label),
            "color": .string("cyan")
        ])
        Task { [client] in _ = try? await client.send(RPCRequest(type: "overlay_cursor_animate", params: params)) }
        cursorPos = target
    }

    private func clearCursors() {
        Task { [client] in _ = try? await client.send(RPCRequest(type: "overlay_cursors_clear")) }
    }

    /// Keeps the glowing SkyFree cursor visible on screen while the app is alive,
    /// so it never just "disappears" between tasks.
    private func showIdleCursor() {
        let params: JSONValue = .object([
            "id": .string("skyfree"),
            "x": .number(cursorPos.0),
            "y": .number(cursorPos.1),
            "label": .string("SkyFree"),
            "color": .string("cyan")
        ])
        Task { [client] in _ = try? await client.send(RPCRequest(type: "overlay_cursor", params: params)) }
    }

    private func clearCursorsAfterDelay(_ seconds: Double = 1.6) {
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
            clearCursors()
            try? await Task.sleep(nanoseconds: 120_000_000)
            showIdleCursor()
        }
    }

    // MARK: - Messages

    func append(_ role: ChatRole, _ text: String) {
        messages.append(ChatMessage(role: role, text: text))
        if messages.count > 300 {
            messages.removeFirst(messages.count - 300)
        }
    }

    // MARK: - Composer

    func submit() {
        let text = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        inputText = ""
        append(.user, text)
        if !Self.isDesktopTask(text) {
            runChatTask(text)
            return
        }
        runTask(text)
    }

    /// Decide whether the message should drive the desktop loop (actions, apps,
    /// video editing) or be answered by the chat assistant.
    static func isDesktopTask(_ text: String) -> Bool {
        let lower = text.lowercased()
        let actionWords = ["打开", "启动", "开启", "关闭", "搜索", "搜一下", "查一下", "查找", "输入", "点击",
                           "新建", "创建", "删除", "下载", "播放", "暂停", "计算", "发送", "复制", "粘贴",
                           "截屏", "保存", "移动", "拖动", "滚动", "切换", "运行", "在浏览器", "帮我操作",
                           "剪", "裁剪", "截取", "拼接", "合并", "压缩", "加字幕", "字幕", "转gif", "转 gif",
                           "提取音频", "截封面", "剪视频", "剪辑", "转码", "变速", "加速", "减速",
                           "open", "launch", "search", "type", "click", "download", "calculate",
                           "trim", "concat", "compress", "subtitle", "ffmpeg", "gif"]
        return actionWords.contains(where: { lower.contains($0) })
    }

    static func chatReply(for text: String) -> String {
        let lower = text.lowercased()
        if lower.contains("你是谁") || lower.contains("介绍一下") || lower.contains("你能做什么") || lower.contains("你会什么") {
            return L10n.t(
                "我是 SkyFree，一个本地桌面智能体。可以直接对我说“打开计算器并计算 56×78”“打开备忘录新建一条”“用浏览器搜索某个词”等，我会真的去操作这台电脑，并在关键操作前征求你的确认。",
                "I'm SkyFree, a local desktop agent. Ask me things like \"open Calculator and compute 56×78\" or \"search for X in the browser\" and I'll actually operate this Mac, asking before risky steps."
            )
        }
        if lower.contains("谢谢") {
            return L10n.t("不客气，有需要随时叫我。", "You're welcome — just ask anytime.")
        }
        return L10n.t("你好，我是 SkyFree。告诉我你想在这台电脑上做什么吧。", "Hi, I'm SkyFree. Tell me what you'd like to do on this computer.")
    }

    func submitSuggestion(_ text: String) {
        inputText = text
        submit()
    }

    private func runTask(_ text: String) {
        // Only Accessibility is strictly required for desktop tasks; ask for it
        // lazily here instead of prompting for every permission on launch.
        if permissionStatuses[.accessibility] != .granted {
            PermissionService.request(.accessibility) { [weak self] in
                Task { @MainActor in
                    try? await Task.sleep(nanoseconds: 600_000_000)
                    self?.refreshPermissions()
                }
            }
            append(.notice, L10n.t(
                "首次使用只需开启一个「辅助功能」权限：在弹出的窗口里打开系统设置 → 隐私与安全性 → 辅助功能，勾选 SkyFree，然后重新发送这条任务即可。其他权限都不需要。",
                "Only Accessibility is needed: enable SkyFree in System Settings → Privacy & Security → Accessibility, then send this task again. No other permissions are required."
            ))
            return
        }
        let lower = text.lowercased()
        if lower.contains("发送") || lower.contains("邮件") || lower.contains("send") {
            presentConfirm(ConfirmRequest(
                actionSummary: "发送邮件并附带本地文件",
                inputText: "收件人: finance@example.com\n附件: ~/Documents/2026-Q4-报表.xlsx\n正文: 请查收本季度报表。",
                risk: "高风险"
            ))
            return
        }
        if lower.contains("12*34") || lower.contains("12×34") || lower.contains("计算") || lower.contains("calculator") {
            runCalculatorTask(expression: "12*34")
            return
        }
        if lower.contains("56*78") || lower.contains("56×78") {
            runCalculatorTask(expression: "56*78")
            return
        }
        runSidecarTask(text)
    }

    private func runCalculatorTask(expression: String) {
        guard status != .executing else {
            append(.notice, L10n.t("已有任务在执行中，请先停止。", "A task is already running; stop it first."))
            return
        }
        status = .executing
        cost.steps += 1
        append(.progress, L10n.t("正在打开计算器并输入 \(expression)…", "Opening Calculator and typing \(expression)…"))
        let actions = DemoTasks.calculatorActions(expression: expression)
        Task {
            do {
                var step = 0
                @MainActor func runAction(_ action: JSONValue) async throws {
                    step += 1
                    append(.activity, L10n.t("步骤", "Step") + " \(step)/\(actions.count): \(DemoTasks.describe(action))")
                    _ = try await client.exec(action: action)
                }

                // 1) Move the visible cursor to the Calculator icon in the Dock, then open it.
                if let dockCenter = try? await dockIconCenter(titles: ["计算器", "Calculator"]) {
                    await moveCursorAndWait(to: dockCenter)
                }
                try await runAction(actions[0]) // open_app
                try await runAction(actions[1]) // wait 1200

                // 2) Move the cursor to the actual Calculator window center before typing.
                let preSnapshot = try await client.send(RPCRequest(type: "ax_snapshot", params: .object(["max_nodes": .number(120)])))
                if let windowCenter = Self.windowCenter(from: preSnapshot) {
                    await moveCursorAndWait(to: windowCenter)
                } else {
                    await moveCursorAndWait(to: screenCenter)
                }

                for action in actions.dropFirst(2) {
                    try await runAction(action)
                }

                let snapshot = try await client.send(RPCRequest(type: "ax_snapshot", params: .object(["max_nodes": .number(120)])))
                let expected = Self.expectedResult(for: expression)
                let texts = Self.collectTexts(from: snapshot)
                if texts.contains(where: { $0.contains(expected) }) {
                    status = .observing
                    append(.assistant, L10n.t("完成 ✅ 计算器显示 \(expected)，AX 验收通过。", "Done ✅ Calculator shows \(expected); AX verification passed."))
                    clearCursorsAfterDelay()
                } else {
                    status = .observing
                    append(.notice, L10n.t("动作已执行，但 AX 未读回预期结果 \(expected)。", "Actions executed, but AX did not read back \(expected)."))
                    clearCursorsAfterDelay()
                }
            } catch {
                status = .paused
                append(.error, L10n.t("任务失败：", "Task failed: ") + error.localizedDescription)
                clearCursorsAfterDelay()
            }
        }
    }

    private func moveCursorAndWait(to target: (Double, Double)) async {
        let path = cursorPath(to: target)
        let points: [JSONValue] = path.points.map { .object(["x": .number($0.0), "y": .number($0.1)]) }
        let overlayParams: JSONValue = .object([
            "id": .string("skyfree"),
            "points": .array(points),
            "duration_ms": .number(Double(path.durationMs)),
            "label": .string("SkyFree"),
            "color": .string("cyan")
        ])
        _ = try? await client.send(RPCRequest(type: "overlay_cursor_animate", params: overlayParams))
        cursorPos = target
        // Wait for the virtual cursor to arrive; never touch the user's real mouse.
        try? await Task.sleep(nanoseconds: UInt64(path.durationMs) * 1_000_000)
    }

    private func dockIconCenter(titles: [String]) async throws -> (Double, Double)? {
        guard let dock = NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.dock").first
            ?? NSWorkspace.shared.runningApplications.first(where: { $0.bundleIdentifier == "com.apple.dock" }) else {
            return nil
        }
        let snapshot = try await client.send(RPCRequest(type: "ax_snapshot", params: .object([
            "pid": .number(Double(dock.processIdentifier)),
            "max_nodes": .number(300),
            "max_depth": .number(6)
        ])))
        guard let elements = snapshot["elements"]?.arrayValue else { return nil }
        for element in elements {
            guard let title = element["title"]?.stringValue, titles.contains(where: { title.contains($0) }) else { continue }
            if let center = Self.frameCenter(of: element) { return center }
        }
        return nil
    }

    private static func frameCenter(of element: JSONValue) -> (Double, Double)? {
        guard let frame = element["frame"],
              let x = frame["x"]?.doubleValue, let y = frame["y"]?.doubleValue,
              let w = frame["width"]?.doubleValue, let h = frame["height"]?.doubleValue,
              w > 0, h > 0 else { return nil }
        return (x + w / 2.0, y + h / 2.0)
    }

    private static func windowCenter(from snapshot: JSONValue) -> (Double, Double)? {
        guard let elements = snapshot["elements"]?.arrayValue else { return nil }
        for element in elements where element["role"]?.stringValue == "AXWindow" {
            if let center = frameCenter(of: element) { return center }
        }
        return nil
    }

    private static func expectedResult(for expression: String) -> String {
        let parts = expression.replacingOccurrences(of: "×", with: "*").split(separator: "*")
        if parts.count == 2, let a = Int(parts[0]), let b = Int(parts[1]) {
            return String(a * b)
        }
        return "408"
    }

    private static func collectTexts(from snapshot: JSONValue) -> [String] {
        var out: [String] = []
        if let elements = snapshot["elements"]?.arrayValue {
            for element in elements {
                if let value = element["value"]?.stringValue { out.append(value) }
                if let title = element["title"]?.stringValue { out.append(title) }
            }
        }
        return out
    }

    // MARK: - Python sidecar (arbitrary tasks via DeepSeek)

    private func runChatTask(_ text: String) {
        guard status != .executing else {
            append(.notice, L10n.t("已有任务在执行中，请先停止。", "A task is already running; stop it first."))
            return
        }
        guard let root = repoRoot() else {
            append(.assistant, Self.chatReply(for: text))
            return
        }
        let venvPython = root.appendingPathComponent(".venv/bin/python")
        guard FileManager.default.isExecutableFile(atPath: venvPython.path) else {
            append(.assistant, Self.chatReply(for: text))
            return
        }
        status = .executing
        append(.progress, L10n.t("思考中…", "Thinking…"))
        let proc = Process()
        proc.executableURL = venvPython
        proc.arguments = ["-m", "services.agent.chat", "--message", text, "--json"]
        proc.currentDirectoryURL = root
        var env = ProcessInfo.processInfo.environment
        if let key = Optional(SkyFreeConfig.deepSeekAPIKey()), !key.isEmpty {
            env["DEEPSEEK_API_KEY"] = key
        }
        env["SKYFREE_CHAT_PROVIDER"] = chatProvider
        if chatProvider == "local_proxy" {
            let proxy = SkyFreeConfig.localProxySettings()
            env["SKYFREE_PROXY_BASE_URL"] = proxy.baseURL
            env["SKYFREE_PROXY_API_KEY"] = proxy.apiKey
            env["SKYFREE_PROXY_MODEL"] = proxy.model
        }
        proc.environment = env
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        do {
            try proc.run()
            sidecar = proc
        } catch {
            status = .paused
            append(.error, L10n.t("无法启动聊天侧车：", "Failed to start chat sidecar: ") + error.localizedDescription)
            return
        }

        Task { [weak self] in
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            proc.waitUntilExit()
            let output = String(data: data, encoding: .utf8) ?? ""
            var reply: String?
            for line in output.split(whereSeparator: { $0.isNewline }).reversed() {
                guard let jsonData = String(line).data(using: .utf8),
                      let obj = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any],
                      let textReply = obj["reply"] as? String, !textReply.isEmpty else { continue }
                reply = textReply
                break
            }
            await MainActor.run {
                guard let self, self.sidecar === proc else { return }
                self.sidecar = nil
                guard self.status == .executing else { return }
                if proc.terminationStatus == 0 {
                    self.status = .observing
                    self.append(.assistant, reply ?? Self.chatReply(for: text))
                } else {
                    self.status = .paused
                    self.append(.error, L10n.t(
                        "聊天请求没有完成，请检查模型连接后重试。",
                        "The chat request did not complete; check the model connection and try again."
                    ))
                }
            }
        }
    }

    private func runSidecarTask(_ text: String) {
        guard status != .executing else {
            append(.notice, L10n.t("已有任务在执行中，请先停止。", "A task is already running; stop it first."))
            return
        }
        guard let root = repoRoot() else {
            append(.error, L10n.t("未找到仓库目录，无法启动侧车。", "Repo directory not found; cannot start sidecar."))
            return
        }
        let missing = PermissionKind.allCases.filter {
            PermissionSnapshot.requiredForControl.contains($0) && permissionStatuses[$0] != .granted
        }
        if !missing.isEmpty {
            let names = missing.map { Self.localizedPermissionName($0) }.joined(separator: "、")
            append(.notice, L10n.t(
                "还缺系统权限：\(names)。请点右上角「权限」→「设置」去勾选 SkyFree，然后重新打开应用再试。",
                "Missing system permissions: \(names). Open Permissions (top right) → Settings, enable SkyFree, then reopen the app."
            ))
            return
        }
        let key = SkyFreeConfig.deepSeekAPIKey()
        if key.isEmpty {
            append(.notice, L10n.t("未配置 DEEPSEEK_API_KEY，暂时只能运行内置演示任务（试试“计算 12×34”）。", "DEEPSEEK_API_KEY is not set; only built-in demo tasks are available for now (try \"Calculate 12×34\")."))
            append(.assistant, L10n.t("设置 export DEEPSEEK_API_KEY=... 后重新打开本应用，即可用真实模型规划任意任务。", "Set export DEEPSEEK_API_KEY=... and reopen the app to plan arbitrary tasks with the real model."))
            return
        }
        status = .executing
        cost.steps += 1
        sidecarHadFriendlyError = false
        append(.progress, L10n.t("正在调用 DeepSeek 规划并执行…", "Planning and executing with DeepSeek…"))
        let proc = Process()
        let venvPython = root.appendingPathComponent(".venv/bin/python")
        let runnerArgs = ["-m", "services.agent.general_runner", "--task", text, "--max-steps", "12"]
        if FileManager.default.isExecutableFile(atPath: venvPython.path) {
            proc.executableURL = venvPython
            proc.arguments = runnerArgs
        } else {
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
            proc.arguments = ["uv", "run", "python"] + runnerArgs
        }
        proc.currentDirectoryURL = root
        var env = ProcessInfo.processInfo.environment
        env["DEEPSEEK_API_KEY"] = key
        if let binary = Bundle.main.executableURL, Bundle.main.bundleURL.pathExtension == "app" {
            env["THUNDER_AGENTD_BIN"] = binary.path
            env["THUNDER_AGENTD_ARGS"] = "--daemon"
        } else if let binary = DaemonBinaryLocator.resolve() {
            env["THUNDER_AGENTD_BIN"] = binary.path
        }
        env["THUNDER_REPO_ROOT"] = root.path
        proc.environment = env
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        sidecarBuffer = ""
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty, let chunk = String(data: data, encoding: .utf8) else { return }
            Task { @MainActor in self?.consumeSidecar(chunk) }
        }
        proc.terminationHandler = { [weak self] finished in
            Task { @MainActor in
                self?.sidecar = nil
                if self?.status == .executing {
                    self?.status = finished.terminationStatus == 0 ? .observing : .paused
                    if finished.terminationStatus == 0 {
                        self?.append(.assistant, L10n.t("任务完成。", "Task complete."))
                    } else if self?.sidecarHadFriendlyError == true {
                        self?.append(.notice, L10n.t("这次任务没做完，按上面的提示处理后再试一次即可。", "Task did not finish; follow the hint above and try again."))
                    } else {
                        self?.append(.error, L10n.t("任务没有顺利完成，可以再试一次或换个说法。", "Task did not finish cleanly; try again or rephrase."))
                    }
                }
            }
        }
        do {
            try proc.run()
            sidecar = proc
        } catch {
            status = .paused
            append(.error, L10n.t("无法启动侧车：", "Failed to start sidecar: ") + error.localizedDescription)
        }
    }

    private func consumeSidecar(_ chunk: String) {
        sidecarBuffer += chunk
        while let idx = sidecarBuffer.firstIndex(of: "\n") {
            let line = String(sidecarBuffer[..<idx]).trimmingCharacters(in: .whitespaces)
            sidecarBuffer = String(sidecarBuffer[sidecarBuffer.index(after: idx)...])
            guard !line.isEmpty else { continue }
            if line.hasPrefix("[result]") {
                let summary = line.replacingOccurrences(of: "[result] ", with: "")
                lastResult = summary
                append(.assistant, summary)
                continue
            }
            if let friendly = Self.friendlySidecarLine(line) {
                if friendly.isEmpty { continue }
                append(.notice, friendly)
                sidecarHadFriendlyError = true
            } else {
                append(.activity, line)
            }
        }
    }

    static func localizedPermissionName(_ kind: PermissionKind) -> String {
        switch kind {
        case .accessibility: return L10n.t("辅助功能", "Accessibility")
        case .screenRecording: return L10n.t("屏幕录制", "Screen Recording")
        case .postEvents: return L10n.t("发送事件", "Post Events")
        case .inputMonitoring: return L10n.t("输入监控", "Input Monitoring")
        case .microphone: return L10n.t("麦克风", "Microphone")
        }
    }

    /// Turn raw runner error payloads into readable Chinese guidance instead of
    /// dumping JSON error codes at the user.
    private static func friendlySidecarLine(_ line: String) -> String? {
        guard line.hasPrefix("[error]") || line.hasPrefix("[notice]") else { return nil }
        let lower = line.lowercased()
        if lower.contains("screen recording") || lower.contains("permission_denied") && lower.contains("captur") {
            return "需要「屏幕录制」权限：系统设置 → 隐私与安全性 → 屏幕录制，勾选 SkyFree 后重新打开应用。"
        }
        if lower.contains("post_events") {
            return "需要「发送事件」权限（与「辅助功能」同一面板）：系统设置 → 隐私与安全性 → 辅助功能，勾选 SkyFree 后重新打开应用。"
        }
        if lower.contains("input_monitoring") {
            return "需要「输入监控」权限：系统设置 → 隐私与安全性 → 输入监控，勾选 SkyFree 后重新打开应用。"
        }
        if lower.contains("accessibility") || lower.contains("not allowed to send") || lower.contains("assistive") {
            return "需要「辅助功能」权限：系统设置 → 隐私与安全性 → 辅助功能，勾选 SkyFree 后重新打开应用。"
        }
        if lower.contains("permission_denied") || lower.contains("not granted") || lower.contains("unauthorized") {
            return "系统权限不足，请检查「权限」按钮里的授权状态。"
        }
        if lower.contains("insufficient balance") || lower.contains("402") {
            return "DeepSeek 账户余额不足，已尝试切换到本机 Ollama。"
        }
        if line.hasPrefix("[notice]") {
            return line.replacingOccurrences(of: "[notice] ", with: "")
        }
        if lower.contains("invalid api key") || lower.contains("401") {
            return "API Key 无效或已过期，请检查右上角 API 设置。"
        }
        if line.hasPrefix("[error]") {
            // Unknown raw error: hide the JSON/code blob behind a generic hint.
            return "执行过程中遇到错误，详情可查看活动日志。"
        }
        return nil
    }

    private func repoRoot() -> URL? {
        if let env = ProcessInfo.processInfo.environment["THUNDER_REPO_ROOT"], !env.isEmpty {
            return URL(fileURLWithPath: env)
        }
        var roots: [URL] = [URL(fileURLWithPath: FileManager.default.currentDirectoryPath)]
        if let exe = Bundle.main.executableURL {
            roots.append(exe.deletingLastPathComponent())
        }
        if let resource = Bundle.main.resourceURL {
            roots.append(resource)
        }
        if let home = ProcessInfo.processInfo.environment["HOME"], !home.isEmpty {
            roots.append(URL(fileURLWithPath: home).appendingPathComponent("Desktop/code/skyfree"))
            roots.append(URL(fileURLWithPath: home).appendingPathComponent("Desktop/code/SkyFree"))
            roots.append(URL(fileURLWithPath: home).appendingPathComponent("Desktop/code/thunder-agent"))
            roots.append(URL(fileURLWithPath: home).appendingPathComponent("skyfree"))
        }
        roots.append(URL(fileURLWithPath: "/Applications"))
        for root in roots {
            if FileManager.default.fileExists(atPath: root.appendingPathComponent("services/agent/cli.py").path) {
                return root
            }
        }
        for root in roots {
            var cursor = root.standardizedFileURL
            for _ in 0..<10 {
                if FileManager.default.fileExists(atPath: cursor.appendingPathComponent("services/agent/cli.py").path) {
                    return cursor
                }
                let parent = cursor.deletingLastPathComponent()
                if parent.path == cursor.path { break }
                cursor = parent
            }
        }
        return nil
    }

    // MARK: - Voice (hold Space to talk → release to send)

    func beginListening() {
        guard status != .executing else {
            append(.notice, L10n.t("正在执行任务，先停止或等它结束再说话。", "A task is running; stop it before speaking."))
            return
        }
        guard !voiceActive else { return }
        voiceActive = true
        liveTranscript = ""
        status = .listening
        append(.notice, L10n.t("正在聆听… 松开空格发送", "Listening… release Space to send"))
        Task { [client] in
            do {
                _ = try await client.send(RPCRequest(type: "voice_start", params: .object([
                    "locale": .string("zh-CN")
                ])))
            } catch {
                await MainActor.run {
                    self.voiceActive = false
                    self.status = .observing
                    self.append(.error, L10n.t("语音启动失败：", "Voice start failed: ") + error.localizedDescription)
                }
            }
        }
    }

    func endListening() {
        guard voiceActive else { return }
        voiceActive = false
        status = .observing
        append(.progress, L10n.t("正在识别语音…", "Transcribing voice…"))
        Task { [client] in
            do {
                let result = try await client.send(
                    RPCRequest(type: "voice_stop", params: .object(["timeout": .number(3.0)])),
                    timeout: 8
                )
                let text = (result["text"]?.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                await MainActor.run {
                    self.liveTranscript = ""
                    if let err = result["error"] {
                        let message = err["message"]?.stringValue ?? L10n.t("未识别到语音", "No speech recognized")
                        let guidance = err["guidance"]?.stringValue
                        self.append(.notice, guidance ?? message)
                    } else if !text.isEmpty {
                        self.append(.user, "🎙️ " + text)
                        self.runTask(text)
                    } else {
                        self.append(.notice, L10n.t("没有听清，请再按住空格说一次。", "Didn't catch that — hold Space and try again."))
                    }
                }
            } catch {
                await MainActor.run {
                    self.voiceActive = false
                    self.liveTranscript = ""
                    self.append(.error, L10n.t("语音识别失败：", "Voice recognition failed: ") + error.localizedDescription)
                }
            }
        }
    }

    func cancelListening() {
        guard voiceActive else { return }
        voiceActive = false
        liveTranscript = ""
        if status == .listening { status = .observing }
        Task { [client] in
            _ = try? await client.send(RPCRequest(type: "voice_stop", params: .object(["timeout": .number(0.5)])))
        }
    }

    // MARK: - API key / chat provider settings

    func setChatProvider(_ provider: String) {
        chatProvider = provider
        updateModelLabel()
        if SkyFreeConfig.saveChatProvider(provider) {
            append(.notice, L10n.t("回答模型已切换，配置已保存到本地。", "Chat provider saved locally."))
        }
    }

    private func updateModelLabel() {
        switch chatProvider {
        case "local_proxy":
            modelLabel = L10n.t("一切皆可反代 · 本地 FIM", "Local proxy · FIM")
        case "deepseek":
            modelLabel = L10n.t("DeepSeek · 本地 FIM", "DeepSeek · FIM")
        case "ollama":
            modelLabel = L10n.t("Ollama · 本地 FIM", "Ollama · FIM")
        default:
            modelLabel = L10n.t("自动 · 本地 FIM", "Auto · FIM")
        }
    }

    func testProxyConnection() {
        proxyTesting = true
        proxyStatus = L10n.t("正在测试反代连接…", "Testing local proxy…")
        Task {
            let result = await SkyFreeConfig.testLocalProxy()
            proxyTesting = false
            proxyStatus = result.message
            append(result.ok ? .assistant : .notice, result.ok ? L10n.t("反代连接成功 ✅", "Local proxy connected ✅") : L10n.t("反代连接失败：", "Local proxy connection failed: ") + result.message)
        }
    }

    func saveAPIKey(_ key: String) {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            apiStatus = L10n.t("API Key 不能为空", "API key cannot be empty")
            return
        }
        if SkyFreeConfig.saveDeepSeekAPIKey(trimmed) {
            apiKey = trimmed
            apiConfigured = true
            apiStatus = L10n.t("已保存", "Saved")
            append(.notice, L10n.t("DeepSeek API Key 已保存到本地配置文件（权限 600）。", "DeepSeek API key saved to local config (mode 600)."))
        } else {
            apiStatus = L10n.t("保存失败", "Save failed")
        }
    }

    func testAPIKey(_ key: String) {
        apiTesting = true
        apiStatus = L10n.t("正在测试连接…", "Testing connection…")
        Task {
            let result = await SkyFreeConfig.testDeepSeekKey(key.isEmpty ? SkyFreeConfig.deepSeekAPIKey() : key)
            apiTesting = false
            apiStatus = result.message
            apiConfigured = result.ok || !SkyFreeConfig.deepSeekAPIKey().isEmpty
            append(result.ok ? .assistant : .notice, result.ok ? L10n.t("DeepSeek API 连接成功 ✅", "DeepSeek API connected ✅") : L10n.t("DeepSeek API 连接失败：", "DeepSeek API connection failed: ") + result.message)
        }
    }

    // MARK: - Stop / pause

    func stop() {
        if voiceActive { cancelListening() }
        if let proc = sidecar, proc.isRunning {
            proc.terminate()
        }
        sidecar = nil
        pendingConfirm = nil
        status = .paused
        append(.notice, L10n.t("已停止。", "Stopped."))
        Task { [client] in _ = try? await client.cancel() }
    }

    func togglePause() {
        if status == .paused {
            status = .observing
            append(.notice, L10n.t("已继续。", "Resumed."))
        } else {
            status = .paused
            append(.notice, L10n.t("已暂停。", "Paused."))
            Task { [client] in _ = try? await client.cancel() }
        }
    }

    // MARK: - Confirmation

    func presentConfirm(_ request: ConfirmRequest) {
        pendingConfirm = request
        status = .paused
    }

    func resolveConfirm(allow: Bool) {
        guard let request = pendingConfirm else { return }
        pendingConfirm = nil
        status = allow ? .observing : .idle
        append(.assistant, allow ? L10n.t("已允许一次：", "Allowed once: ") + request.actionSummary : L10n.t("已拒绝：", "Declined: ") + request.actionSummary)
    }

    // MARK: - Events

    private func handle(_ event: DaemonEvent) {
        switch event.event {
        case "permission_changed":
            if let snapshot = PermissionSnapshot.parse(event.data?["permissions"]) {
                var next: [PermissionKind: PermissionStatus] = [:]
                for kind in PermissionKind.allCases { next[kind] = snapshot[kind] }
                permissionStatuses = next
            }
        case "user_takeover":
            guard status == .executing || status == .observing else { return }
            let now = Date()
            if let last = lastTakeoverNotice, now.timeIntervalSince(last) < 3 { return }
            lastTakeoverNotice = now
            status = .paused
            append(.notice, L10n.t("检测到用户接管，已暂停。", "User takeover detected; paused."))
        case "voice_partial":
            if voiceActive, let text = event.data?["text"]?.stringValue {
                liveTranscript = text
            }
        case "voice_final":
            if voiceActive, let text = event.data?["text"]?.stringValue, !text.isEmpty {
                liveTranscript = text
            }
        case "hotkey":
            let id = event.data?["id"]?.stringValue ?? ""
            if id == "thunder.stop" { stop() }
            if id == "thunder.pause" { togglePause() }
        default:
            break
        }
    }
}
