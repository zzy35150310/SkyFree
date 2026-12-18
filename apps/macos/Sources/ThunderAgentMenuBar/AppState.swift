import Combine
import Foundation
import ThunderAgentCore

@MainActor
final class AppState: ObservableObject {
    @Published var status: AgentStatus = .idle
    @Published var connectionState: DaemonConnectionState = .stopped
    @Published var permissionStatuses: [PermissionKind: PermissionStatus] = [:]
    @Published var pendingConfirm: ConfirmRequest?
    @Published var cost = CostState()
    @Published var lastMessage: String?
    @Published var lastResult: String?
    @Published var logLines: [String] = []

    private let hotkeys = HotkeyPlaceholder()
    private let client: DaemonClient
    private var hotkeyAttempted = false

    init() {
        let binaryURL = DaemonBinaryLocator.resolve()
        client = DaemonClient(configuration: DaemonClientConfiguration(binaryURL: binaryURL))

        hotkeys.onTogglePause = { [weak self] in
            Task { @MainActor in self?.togglePause() }
        }
        hotkeys.onHardStop = { [weak self] in
            Task { @MainActor in self?.hardStop() }
        }
        hotkeys.register()

        client.onConnectionState = { [weak self] state in
            Task { @MainActor in self?.handleConnectionState(state) }
        }
        client.onLog = { [weak self] line in
            Task { @MainActor in self?.appendLog(line) }
        }
        client.onEvent = { [weak self] event in
            Task { @MainActor in self?.handle(event) }
        }

        appendLog(binaryURL.map { "使用 daemon: \($0.path)" } ?? "未找到 thunder-agentd 可执行文件")
        client.start()
        refreshPermissions()
    }

    // MARK: - Connection

    private func handleConnectionState(_ state: DaemonConnectionState) {
        connectionState = state
        appendLog("daemon 状态: \(state.label)")
        if case .running = state {
            if status == .idle { status = .observing }
            registerHotkeysIfNeeded()
            refreshPermissions()
        } else if status == .observing {
            status = .idle
        }
    }

    private func registerHotkeysIfNeeded() {
        guard !hotkeyAttempted else { return }
        hotkeyAttempted = true
        Task { [client] in
            do {
                _ = try await client.registerHotkey(id: "thunder.pause", accelerator: HotkeyPlaceholder.pauseAccelerator)
                _ = try await client.registerHotkey(id: "thunder.stop", accelerator: HotkeyPlaceholder.hardStopAccelerator)
                await MainActor.run { self.appendLog("全局热键已通过 daemon 注册") }
            } catch {
                await MainActor.run {
                    self.appendLog("全局热键注册失败（占位保留）: \(error.localizedDescription)")
                }
            }
        }
    }

    // MARK: - Permissions

    func refreshPermissions() {
        Task { await refreshPermissionsFromDaemon(request: false) }
    }

    func requestPermission(_ kind: PermissionKind) {
        Task { await refreshPermissionsFromDaemon(request: true) }
        PermissionService.request(kind) { [weak self] in
            Task { @MainActor in self?.refreshPermissions() }
        }
    }

    func openSettings(_ kind: PermissionKind) {
        PermissionService.openSettings(for: kind)
    }

    private func refreshPermissionsFromDaemon(request: Bool) async {
        do {
            let snapshot = try await client.fetchPermissions(request: request)
            apply(snapshot)
        } catch {
            applyLocalPermissions()
        }
    }

    private func apply(_ snapshot: PermissionSnapshot) {
        var next: [PermissionKind: PermissionStatus] = [:]
        for kind in PermissionKind.allCases {
            next[kind] = snapshot[kind]
        }
        permissionStatuses = next
    }

    private func applyLocalPermissions() {
        var snapshot: [PermissionKind: PermissionStatus] = [:]
        for kind in PermissionKind.allCases {
            snapshot[kind] = PermissionService.status(for: kind)
        }
        permissionStatuses = snapshot
    }

    // MARK: - Tasks

    func runDemoTask() {
        runActions(summary: DemoTasks.demoSummary, actions: DemoTasks.demoActions)
    }

    func runScriptTask() {
        runActions(summary: DemoTasks.scriptSummary, actions: DemoTasks.scriptActions)
    }

    private func runActions(summary: String, actions: [JSONValue]) {
        guard status != .executing else {
            appendLog("已有任务在执行中")
            return
        }
        status = .executing
        lastResult = nil
        lastMessage = summary
        appendLog("开始任务: \(summary)（\(actions.count) 步）")
        Task { [client] in
            var details: [String] = []
            do {
                for (index, action) in actions.enumerated() {
                    await MainActor.run {
                        self.appendLog("步骤 \(index + 1)/\(actions.count): \(DemoTasks.describe(action))")
                    }
                    let outcome = try await client.exec(action: action)
                    let actionName = outcome["action"]?.stringValue ?? "action"
                    let method = outcome["method"]?.stringValue ?? "unknown"
                    let elapsed = outcome["elapsed_ms"]?.doubleValue ?? 0
                    let line = String(format: "%@ via %@ (%.1fms)", actionName, method, elapsed)
                    details.append(line)
                    await MainActor.run { self.appendLog("  ✓ \(line)") }
                }
                await MainActor.run {
                    self.status = .observing
                    self.lastResult = "\(summary)\n" + details.joined(separator: "\n")
                    self.lastMessage = "任务完成：\(summary)"
                    self.appendLog("任务完成: \(summary)")
                }
            } catch {
                await MainActor.run {
                    self.status = .paused
                    self.lastResult = "任务失败：\(error.localizedDescription)\n" + details.joined(separator: "\n")
                    self.lastMessage = "任务失败：\(error.localizedDescription)"
                    self.appendLog("任务失败: \(error.localizedDescription)")
                }
            }
        }
    }

    // MARK: - Pause / stop

    func togglePause() {
        if status == .paused {
            status = .observing
            appendLog("已继续")
        } else {
            status = .paused
            appendLog("已暂停")
            Task { [client] in _ = try? await client.cancel() }
        }
    }

    func hardStop() {
        status = .paused
        pendingConfirm = nil
        lastMessage = "已触发全局急停"
        appendLog("全局急停")
        Task { [client] in _ = try? await client.cancel() }
    }

    // MARK: - Confirmation API

    func presentConfirm(_ request: ConfirmRequest) {
        pendingConfirm = request
        status = .paused
        appendLog("待确认动作: \(request.actionSummary)")
    }

    func simulateConfirm() {
        presentConfirm(ConfirmRequest(
            actionSummary: "发送邮件并附带本地文件",
            inputText: "收件人: finance@example.com\n附件: ~/Documents/2026-Q4-报表.xlsx\n正文: 请查收本季度报表。",
            risk: "高风险"
        ))
    }

    func resolveConfirm(allow: Bool) {
        guard let request = pendingConfirm else { return }
        pendingConfirm = nil
        status = allow ? .observing : .paused
        lastMessage = allow ? "已允许一次：\(request.actionSummary)" : "已拒绝：\(request.actionSummary)"
        appendLog(lastMessage ?? "")
    }

    // MARK: - Cost placeholder

    func resetCost() {
        cost = CostState()
    }

    // MARK: - Events / logging

    private func handle(_ event: DaemonEvent) {
        switch event.event {
        case "permission_changed":
            if let snapshot = PermissionSnapshot.parse(event.data?["permissions"]) {
                apply(snapshot)
            }
        case "hotkey":
            let id = event.data?["id"]?.stringValue ?? ""
            appendLog("收到热键事件: \(id)")
            if id == "thunder.pause" {
                togglePause()
            } else if id == "thunder.stop" {
                hardStop()
            }
        case "user_takeover":
            appendLog("检测到用户接管，已暂停")
            status = .paused
        case "frame":
            break
        default:
            appendLog("事件: \(event.event)")
        }
    }

    private func appendLog(_ line: String) {
        let formatter = Self.timeFormatter
        let stamped = "\(formatter.string(from: Date())) \(line)"
        logLines.append(stamped)
        if logLines.count > 200 {
            logLines.removeFirst(logLines.count - 200)
        }
    }

    private static let timeFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateFormat = "HH:mm:ss"
        return formatter
    }()
}
