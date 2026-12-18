import Foundation

/// 全局热键占位。
/// 真实实现应通过 Carbon `RegisterEventHotKey` 或 `native/` 中的 HotkeyManager 注册。
final class HotkeyPlaceholder {
    static let pauseAccelerator = "alt+cmd+period"
    static let hardStopAccelerator = "alt+cmd+shift+esc"

    var onTogglePause: (() -> Void)?
    var onHardStop: (() -> Void)?
    private(set) var isRegistered = false

    func register() {
        guard !isRegistered else { return }
        isRegistered = true
        NSLog(
            "[ThunderAgent] 全局热键占位已启用: pause=%@ hardStop=%@",
            Self.pauseAccelerator,
            Self.hardStopAccelerator
        )
    }

    func unregister() {
        isRegistered = false
    }

    func triggerPauseForDemo() {
        onTogglePause?()
    }
}
