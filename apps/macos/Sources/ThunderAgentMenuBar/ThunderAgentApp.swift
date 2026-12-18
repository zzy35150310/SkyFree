import SwiftUI
import ThunderAgentCore

@main
struct ThunderAgentMenuBarApp: App {
    @StateObject private var state: AppState

    init() {
        HeadlessSelfTest.runIfRequested()
        _state = StateObject(wrappedValue: AppState())
    }

    var body: some Scene {
        MenuBarExtra {
            MenuBarView()
                .environmentObject(state)
        } label: {
            Label(state.status.title, systemImage: state.status.symbolName)
        }
        .menuBarExtraStyle(.menu)

        Window("权限引导", id: "permissions") {
            PermissionGuideView()
                .environmentObject(state)
        }

        Window("确认动作", id: "confirm") {
            ConfirmCardView()
                .environmentObject(state)
        }

        Window("成本 HUD", id: "cost") {
            CostHUDView()
                .environmentObject(state)
        }

        Window("日志", id: "logs") {
            LogsView()
                .environmentObject(state)
        }
    }
}
