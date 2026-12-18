import Foundation

enum AgentStatus: String, CaseIterable {
    case idle
    case listening
    case executing
    case paused

    var title: String {
        switch self {
        case .idle: return "空闲"
        case .listening: return "监听中"
        case .executing: return "执行中"
        case .paused: return "已暂停"
        }
    }

    var symbolName: String {
        switch self {
        case .idle: return "bolt.circle"
        case .listening: return "waveform.circle"
        case .executing: return "gearshape.2"
        case .paused: return "pause.circle"
        }
    }
}

enum PermissionKind: String, CaseIterable, Identifiable {
    case accessibility
    case screenRecording
    case microphone

    var id: String { rawValue }

    var title: String {
        switch self {
        case .accessibility: return "辅助功能"
        case .screenRecording: return "屏幕录制"
        case .microphone: return "麦克风"
        }
    }

    var detail: String {
        switch self {
        case .accessibility:
            return "用于读取界面元素并发送点击、键盘事件。"
        case .screenRecording:
            return "用于捕获屏幕帧并执行本地帧差分。"
        case .microphone:
            return "用于语音指令输入（可选）。"
        }
    }

    var settingsURLString: String {
        switch self {
        case .accessibility:
            return "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
        case .screenRecording:
            return "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
        case .microphone:
            return "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
        }
    }
}

enum PermissionStatus: String {
    case granted
    case denied
    case notDetermined

    var label: String {
        switch self {
        case .granted: return "已授权"
        case .denied: return "未授权"
        case .notDetermined: return "未请求"
        }
    }
}

struct ConfirmRequest: Identifiable, Equatable {
    let id: UUID
    let actionSummary: String
    let inputText: String
    let risk: String
    let createdAt: Date

    init(
        id: UUID = UUID(),
        actionSummary: String,
        inputText: String,
        risk: String = "中风险",
        createdAt: Date = Date()
    ) {
        self.id = id
        self.actionSummary = actionSummary
        self.inputText = inputText
        self.risk = risk
        self.createdAt = createdAt
    }
}

struct CostState: Equatable {
    var steps: Int = 0
    var maxSteps: Int = 25
    var inputTokens: Int = 0
    var outputTokens: Int = 0
    var estimatedCostCNY: Double = 0

    var totalTokens: Int { inputTokens + outputTokens }
    var stepFraction: Double {
        guard maxSteps > 0 else { return 0 }
        return min(1, Double(steps) / Double(maxSteps))
    }
}
