import AppKit
import SwiftUI
import ThunderAgentCore
import ThunderCore

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }
}

@main
struct SkyFreeApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @StateObject private var vm = MainViewModel()
    @State private var languageVersion = 0

    init() {
        // Multi-call binary: when launched through the bundled
        // Contents/Resources/thunder-agentd symlink (or with --daemon), this same
        // signed executable runs the JSONL daemon. Sharing the app's executable
        // identity means the Screen Recording / Accessibility grants the user
        // gives to SkyFree also cover the daemon.
        let argv0 = (CommandLine.arguments.first ?? "") as NSString
        let name = argv0.lastPathComponent.lowercased()
        if name.contains("thunder-agentd") || CommandLine.arguments.contains("--daemon") {
            let daemon = ThunderCore.Daemon()
            daemon.start()
            RunLoop.main.run()
            exit(0)
        }
    }

    var body: some Scene {
        WindowGroup("SkyFree") {
            MainView()
                .environmentObject(vm)
                .id(languageVersion)
        }
        .windowStyle(.titleBar)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(replacing: .newItem) {}
            CommandMenu(L10n.t("任务", "Task")) {
                Button(L10n.t("发送", "Send")) { vm.submit() }
                    .keyboardShortcut(.return, modifiers: .command)
                Button(L10n.t("暂停 / 继续", "Pause / Resume")) { vm.togglePause() }
                    .keyboardShortcut("p", modifiers: [.command, .shift])
                Button(L10n.t("停止", "Stop")) { vm.stop() }
                    .keyboardShortcut(".", modifiers: .command)
                Divider()
                Button(L10n.t("刷新权限", "Refresh permissions")) { vm.refreshPermissions() }
                Button(L10n.t("小窗模式", "Mini mode")) {
                    MiniWindowController.shared.show(viewModel: vm)
                }
                .keyboardShortcut("m", modifiers: [.command, .shift])
            }
            CommandMenu(L10n.t("语言", "Language")) {
                Button("中文") {
                    L10n.setLanguage(.chinese)
                    languageVersion += 1
                }
                Button("English") {
                    L10n.setLanguage(.english)
                    languageVersion += 1
                }
            }
        }

        MenuBarExtra("SkyFree", systemImage: vm.status.symbolName) {
            Button(L10n.t("显示主窗口", "Show Main Window")) {
                NSApp.activate(ignoringOtherApps: true)
            }
            Button(L10n.t("暂停 / 继续", "Pause / Resume")) { vm.togglePause() }
            Button(L10n.t("停止", "Stop")) { vm.stop() }
            Divider()
            Button(L10n.t("退出", "Quit")) { NSApplication.shared.terminate(nil) }
        }
    }
}
