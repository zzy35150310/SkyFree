import AppKit
import SwiftUI
import ThunderAgentCore

struct MenuBarView: View {
    @EnvironmentObject private var state: AppState
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Text("Thunder Agent · \(state.status.title)")
        Text("Daemon: \(state.connectionState.label)")
            .font(.caption)
            .foregroundStyle(.secondary)

        Divider()

        Button("运行演示任务（12 × 34）") {
            state.runDemoTask()
            openWindow(id: "logs")
        }
        Button("运行脚本任务（56 × 78）") {
            state.runScriptTask()
            openWindow(id: "logs")
        }

        Divider()

        Button("刷新权限") {
            state.refreshPermissions()
        }
        ForEach(PermissionKind.allCases) { kind in
            Text("\(kind.title): \((state.permissionStatuses[kind] ?? .unknown).label)")
                .font(.caption)
        }

        Divider()

        Button(state.status == .paused ? "继续" : "暂停") {
            state.togglePause()
        }
        Button("全局急停") {
            state.hardStop()
        }

        Divider()

        Button("模拟敏感动作") {
            state.simulateConfirm()
            openWindow(id: "confirm")
        }

        Button("确认卡片") {
            openWindow(id: "confirm")
        }

        Button("成本 HUD") {
            openWindow(id: "cost")
        }

        Button("权限引导") {
            openWindow(id: "permissions")
        }

        Button("日志") {
            openWindow(id: "logs")
        }

        if let message = state.lastMessage {
            Divider()
            Text(message)
        }

        Divider()

        Button("退出 Thunder Agent") {
            NSApplication.shared.terminate(nil)
        }
    }
}

struct PermissionGuideView: View {
    @EnvironmentObject private var state: AppState

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("权限引导")
                .font(.title2.bold())
            Text("Thunder Agent 通过 thunder-agentd 查询系统权限。授权后如状态未刷新，请点击刷新。")
                .font(.callout)
                .foregroundStyle(.secondary)

            ForEach(PermissionKind.allCases) { kind in
                PermissionRow(kind: kind)
            }

            HStack {
                Button("刷新状态") {
                    state.refreshPermissions()
                }
                Spacer()
                Text("权限状态由系统 TCC 管理")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(24)
        .frame(width: 540)
    }
}

private struct PermissionRow: View {
    @EnvironmentObject private var state: AppState
    let kind: PermissionKind

    private var status: PermissionStatus {
        state.permissionStatuses[kind] ?? .unknown
    }

    private var statusColor: Color {
        switch status {
        case .granted: return .green
        case .denied, .restricted: return .orange
        case .notDetermined, .unknown: return .secondary
        }
    }

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    Text(kind.title).font(.headline)
                    Text(status.label)
                        .font(.caption)
                        .foregroundStyle(statusColor)
                }
                Text(kind.detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            if status != .granted {
                Button("请求") {
                    state.requestPermission(kind)
                }
            }
            Button("系统设置") {
                state.openSettings(kind)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

struct ConfirmCardView: View {
    @EnvironmentObject private var state: AppState

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("敏感动作确认")
                .font(.title2.bold())

            if let request = state.pendingConfirm {
                HStack {
                    Text("风险等级")
                        .foregroundStyle(.secondary)
                    Text(request.risk)
                        .fontWeight(.semibold)
                        .foregroundStyle(.red)
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("动作摘要")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Text(request.actionSummary)
                        .font(.body)
                        .textSelection(.enabled)
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("实际输入文本")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    ScrollView {
                        Text(request.inputText.isEmpty ? "（无文本输入）" : request.inputText)
                            .font(.system(.body, design: .monospaced))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(maxHeight: 120)
                    .padding(10)
                    .background(Color(nsColor: .textBackgroundColor))
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                }

                Text("此操作仅本次放行，不会记忆为永久授权。")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                HStack {
                    Spacer()
                    Button("拒绝", role: .destructive) {
                        state.resolveConfirm(allow: false)
                    }
                    Button("允许一次") {
                        state.resolveConfirm(allow: true)
                    }
                    .buttonStyle(.borderedProminent)
                }
            } else {
                Text("当前没有待确认动作。")
                    .foregroundStyle(.secondary)
                Button("模拟确认请求") {
                    state.simulateConfirm()
                }
            }
        }
        .padding(24)
        .frame(width: 480)
    }
}

struct CostHUDView: View {
    @EnvironmentObject private var state: AppState

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("成本 HUD")
                .font(.title2.bold())

            HStack {
                Text("状态")
                    .foregroundStyle(.secondary)
                Spacer()
                Label(state.status.title, systemImage: state.status.symbolName)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("步数 \(state.cost.steps) / \(state.cost.maxSteps)")
                ProgressView(value: state.cost.stepFraction)
            }

            HStack(spacing: 20) {
                metric("总 Token", "\(state.cost.totalTokens)")
                metric("输入", "\(state.cost.inputTokens)")
                metric("输出", "\(state.cost.outputTokens)")
            }

            HStack {
                Text("估算费用")
                    .foregroundStyle(.secondary)
                Spacer()
                Text(String(format: "¥%.4f", state.cost.estimatedCostCNY))
                    .font(.title3.monospacedDigit().bold())
            }

            Text("占位：步数 / token / 费用统计待接入真实运行时。")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(24)
        .frame(width: 360)
    }

    private func metric(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.body.monospacedDigit())
        }
    }
}

struct LogsView: View {
    @EnvironmentObject private var state: AppState

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("任务日志 / 结果")
                    .font(.title2.bold())
                Spacer()
                Text(state.connectionState.label)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            if let result = state.lastResult {
                VStack(alignment: .leading, spacing: 4) {
                    Text("最近结果")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Text(result)
                        .font(.system(.callout, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(10)
                        .background(Color(nsColor: .textBackgroundColor))
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                }
            }

            ScrollView {
                LazyVStack(alignment: .leading, spacing: 4) {
                    ForEach(Array(state.logLines.enumerated()), id: \.offset) { _, line in
                        Text(line)
                            .font(.system(.caption, design: .monospaced))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
            .padding(10)
            .background(Color(nsColor: .controlBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: 8))
        }
        .padding(24)
        .frame(width: 640, height: 460)
    }
}
