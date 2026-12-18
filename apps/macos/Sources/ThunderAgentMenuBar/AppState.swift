import Combine
import Foundation

@MainActor
final class AppState: ObservableObject {
    @Published var status: AgentStatus = .idle
    @Published var permissionStatuses: [PermissionKind: PermissionStatus] = [:]
    @Published var pendingConfirm: ConfirmRequest?
    @Published var cost = CostState()
    @Published var lastMessage: String?

    private let hotkeys = HotkeyPlaceholder()
    private let client = LocalProtocolClient()

    init() {
        refreshPermissions()
        hotkeys.onTogglePause = { [weak self] in
            Task { @MainActor in self?.togglePause() }
        }
        hotkeys.onHardStop = { [weak self] in
            Task { @MainActor in self?.hardStop() }
        }
        hotkeys.register()
        client.onEvent = { [weak self] event in
            Task { @MainActor in self?.handle(event) }
        }
    }

    func refreshPermissions() {
        var snapshot: [PermissionKind: PermissionStatus] = [:]
        for kind in PermissionKind.allCases {
            snapshot[kind] = PermissionService.status(for: kind)
        }
        permissionStatuses = snapshot
    }

    func requestPermission(_ kind: PermissionKind) {
        PermissionService.request(kind) { [weak self] in
            Task { @MainActor in self?.refreshPermissions() }
        }
    }

    func openSettings(_ kind: PermissionKind) {
        PermissionService.openSettings(for: kind)
    }

    func togglePause() {
        status = status == .paused ? .idle : .paused
        client.send(.stateChanged(status))
    }

    func hardStop() {
        status = .paused
        pendingConfirm = nil
        lastMessage = "已触发全局急停"
        client.send(.stateChanged(status))
    }

    func simulateConfirm() {
        let request = ConfirmRequest(
            actionSummary: "发送邮件并附带本地文件",
            inputText: "收件人: finance@example.com\n附件: ~/Documents/2026-Q4-报表.xlsx\n正文: 请查收本季度报表。",
            risk: "高风险"
        )
        pendingConfirm = request
        status = .paused
        client.send(.confirmRequested(request))
    }

    func resolveConfirm(allow: Bool) {
        guard let request = pendingConfirm else { return }
        pendingConfirm = nil
        status = allow ? .executing : .paused
        lastMessage = allow ? "已允许一次：\(request.actionSummary)" : "已拒绝：\(request.actionSummary)"
        client.send(.stateChanged(status))
    }

    func simulateStep() {
        cost.steps += 1
        cost.inputTokens += 320
        cost.outputTokens += 48
        cost.estimatedCostCNY += 0.0012
        client.send(.budgetUpdated(cost))
    }

    func resetCost() {
        cost = CostState()
        client.send(.budgetUpdated(cost))
    }

    private func handle(_ event: ProtocolEvent) {
        switch event {
        case .stateChanged(let status):
            self.status = status
        case .confirmRequested(let request):
            pendingConfirm = request
            status = .paused
        case .budgetUpdated(let cost):
            self.cost = cost
        case .error(let message):
            lastMessage = "协议错误：\(message)"
        }
    }
}
