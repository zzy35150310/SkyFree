import AppKit
import SwiftUI

@MainActor
final class MiniWindowController: NSObject, ObservableObject {
    static let shared = MiniWindowController()

    private var panel: MiniPanel?
    private weak var viewModel: MainViewModel?

    func show(viewModel: MainViewModel) {
        self.viewModel = viewModel
        if let panel {
            panel.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }
        let panel = MiniPanel(
            contentRect: NSRect(x: 0, y: 0, width: 560, height: 96),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.level = .floating
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.isMovableByWindowBackground = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.hidesOnDeactivate = false
        let host = NSHostingView(rootView: MiniInputView(onExpand: { [weak self] in
            self?.hide()
            NSApp.activate(ignoringOtherApps: true)
        }, onClose: { [weak self] in
            self?.hide()
        }).environmentObject(viewModel))
        host.frame = panel.contentView?.bounds ?? .zero
        host.autoresizingMask = [.width, .height]
        panel.contentView = host
        panel.center()
        self.panel = panel
        panel.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func hide() {
        panel?.orderOut(nil)
    }
}

final class MiniPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

struct MiniInputView: View {
    @EnvironmentObject private var vm: MainViewModel
    @FocusState private var focused: Bool
    let onExpand: () -> Void
    let onClose: () -> Void

    var body: some View {
        ZStack {
            VisualEffectBlur(material: .hudWindow, blendingMode: .behindWindow)
                .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .fill(.white.opacity(0.06))
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .strokeBorder(
                    LinearGradient(colors: [.white.opacity(0.45), .white.opacity(0.08)],
                                   startPoint: .topLeading, endPoint: .bottomTrailing),
                    lineWidth: 1
                )
            HStack(spacing: 10) {
                Circle()
                    .fill(statusColor)
                    .frame(width: 9, height: 9)
                    .padding(.leading, 6)

                TextField(L10n.t("告诉 SkyFree 你想做什么…（回车发送）", "Tell SkyFree what to do… (Enter sends)"), text: $vm.inputText)
                    .textFieldStyle(.plain)
                    .font(.system(size: 15))
                    .focused($focused)
                    .onSubmit { vm.submit() }

                if vm.status == .listening {
                    Text(vm.liveTranscript.isEmpty ? L10n.t("聆听中…", "Listening…") : vm.liveTranscript)
                        .font(.system(size: 13))
                        .foregroundStyle(.purple)
                        .lineLimit(1)
                }

                HoldToSpeakMiniButton(
                    isListening: vm.status == .listening,
                    onStart: { vm.beginListening() },
                    onEnd: { vm.endListening() }
                )

                Button {
                    vm.submit()
                } label: {
                    Image(systemName: "arrow.up.circle.fill")
                        .font(.system(size: 22))
                }
                .buttonStyle(.plain)
                .disabled(vm.inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .help(L10n.t("发送 (↩)", "Send (↩)"))

                Button {
                    onExpand()
                } label: {
                    Image(systemName: "arrow.up.left.and.arrow.down.right")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .help(L10n.t("展开主窗口", "Expand main window"))

                Button {
                    onClose()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .help(L10n.t("关闭小窗", "Close mini window"))
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 12)
        }
        .frame(width: 560, height: 96)
        .padding(4)
        .onAppear { focused = true }
        .onExitCommand { onClose() }
    }

    private var statusColor: Color {
        switch vm.status {
        case .idle: return .gray
        case .observing: return .blue
        case .executing: return .orange
        case .listening: return .purple
        case .paused: return .yellow
        }
    }
}

private struct HoldToSpeakMiniButton: View {
    let isListening: Bool
    let onStart: () -> Void
    let onEnd: () -> Void
    @State private var pressing = false

    var body: some View {
        Image(systemName: isListening ? "waveform" : "mic.fill")
            .font(.system(size: 14, weight: .semibold))
            .foregroundStyle(isListening ? Color.purple : Color.secondary)
            .padding(6)
            .background((isListening ? Color.purple.opacity(0.18) : Color.clear), in: Circle())
            .contentShape(Circle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { _ in
                        if !pressing {
                            pressing = true
                            onStart()
                        }
                    }
                    .onEnded { _ in
                        if pressing {
                            pressing = false
                            onEnd()
                        }
                    }
            )
            .help(L10n.t("按住说话（主窗口可直接长按空格）", "Hold to talk (or hold Space in the main window)"))
    }
}
