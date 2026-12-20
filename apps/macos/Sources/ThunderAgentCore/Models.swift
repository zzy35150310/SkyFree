import Foundation

public enum AgentStatus: String, CaseIterable, Sendable {
    case idle
    case observing
    case executing
    case paused

    public var title: String {
        switch self {
        case .idle: return "空闲"
        case .observing: return "观察中"
        case .executing: return "执行中"
        case .paused: return "已暂停"
        }
    }

    public var symbolName: String {
        switch self {
        case .idle: return "bolt.circle"
        case .observing: return "waveform.circle"
        case .executing: return "gearshape.2"
        case .paused: return "pause.circle"
        }
    }
}

public enum PermissionKind: String, CaseIterable, Identifiable, Sendable {
    case accessibility
    case screenRecording
    case postEvents
    case inputMonitoring
    case microphone

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .accessibility: return "辅助功能"
        case .screenRecording: return "屏幕录制"
        case .postEvents: return "发送事件"
        case .inputMonitoring: return "输入监控"
        case .microphone: return "麦克风"
        }
    }

    public var detail: String {
        switch self {
        case .accessibility:
            return "读取界面元素（点击/键盘还依赖下面的「发送事件」）。"
        case .screenRecording:
            return "捕获屏幕帧并执行本地帧差分。"
        case .postEvents:
            return "向系统发送真实的鼠标点击与键盘输入。"
        case .inputMonitoring:
            return "检测用户接管与全局热键（可选）。"
        case .microphone:
            return "语音指令输入（可选）。"
        }
    }

    public var settingsURLString: String {
        switch self {
        case .accessibility, .postEvents:
            return "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
        case .screenRecording:
            return "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
        case .inputMonitoring:
            return "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
        case .microphone:
            return "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
        }
    }

    public var daemonKey: String {
        switch self {
        case .accessibility: return "accessibility"
        case .screenRecording: return "screen_recording"
        case .postEvents: return "post_events"
        case .inputMonitoring: return "input_monitoring"
        case .microphone: return "microphone"
        }
    }
}

public enum PermissionStatus: String, Sendable {
    case granted
    case denied
    case notDetermined
    case restricted
    case unknown

    public var label: String {
        switch self {
        case .granted: return "已授权"
        case .denied: return "未授权"
        case .notDetermined: return "未请求"
        case .restricted: return "受限制"
        case .unknown: return "未知"
        }
    }

    public init(daemonRawValue: String) {
        switch daemonRawValue {
        case "granted": self = .granted
        case "denied": self = .denied
        case "not_determined": self = .notDetermined
        case "restricted": self = .restricted
        default: self = .unknown
        }
    }
}

public struct PermissionSnapshot: Equatable, Sendable {
    public var accessibility: PermissionStatus
    public var screenRecording: PermissionStatus
    public var microphone: PermissionStatus
    public var inputMonitoring: PermissionStatus
    public var postEvents: PermissionStatus

    public init(
        accessibility: PermissionStatus = .unknown,
        screenRecording: PermissionStatus = .unknown,
        microphone: PermissionStatus = .unknown,
        inputMonitoring: PermissionStatus = .unknown,
        postEvents: PermissionStatus = .unknown
    ) {
        self.accessibility = accessibility
        self.screenRecording = screenRecording
        self.microphone = microphone
        self.inputMonitoring = inputMonitoring
        self.postEvents = postEvents
    }

    public subscript(kind: PermissionKind) -> PermissionStatus {
        switch kind {
        case .accessibility: return accessibility
        case .screenRecording: return screenRecording
        case .postEvents: return postEvents
        case .inputMonitoring: return inputMonitoring
        case .microphone: return microphone
        }
    }

    /// Permissions required for real desktop control (click/key/type).
    public static var requiredForControl: [PermissionKind] { [.accessibility, .postEvents, .screenRecording] }

    public var missingForControl: [PermissionKind] {
        Self.requiredForControl.filter { self[$0] != .granted }
    }

    public static func parse(_ value: JSONValue?) -> PermissionSnapshot? {
        guard case .object(let object)? = value else { return nil }
        func status(_ key: String) -> PermissionStatus {
            guard let raw = object[key]?.stringValue else { return .unknown }
            return PermissionStatus(daemonRawValue: raw)
        }
        return PermissionSnapshot(
            accessibility: status("accessibility"),
            screenRecording: status("screen_recording"),
            microphone: status("microphone"),
            inputMonitoring: status("input_monitoring"),
            postEvents: status("post_events")
        )
    }
}

public struct ConfirmRequest: Identifiable, Equatable, Sendable {
    public let id: UUID
    public let actionSummary: String
    public let inputText: String
    public let risk: String
    public let createdAt: Date

    public init(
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

public struct CostState: Equatable, Sendable {
    public var steps: Int = 0
    public var maxSteps: Int = 25
    public var inputTokens: Int = 0
    public var outputTokens: Int = 0
    public var estimatedCostCNY: Double = 0

    public init(
        steps: Int = 0,
        maxSteps: Int = 25,
        inputTokens: Int = 0,
        outputTokens: Int = 0,
        estimatedCostCNY: Double = 0
    ) {
        self.steps = steps
        self.maxSteps = maxSteps
        self.inputTokens = inputTokens
        self.outputTokens = outputTokens
        self.estimatedCostCNY = estimatedCostCNY
    }

    public var totalTokens: Int { inputTokens + outputTokens }
    public var stepFraction: Double {
        guard maxSteps > 0 else { return 0 }
        return min(1, Double(steps) / Double(maxSteps))
    }
}
