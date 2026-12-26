import AppKit
import SwiftUI
import ThunderAgentCore

struct MainView: View {
    @EnvironmentObject private var vm: MainViewModel
    @State private var showPermissions = false
    @State private var showAPISettings = false

    var body: some View {
        ZStack {
            backgroundGradient
            VStack(spacing: 0) {
                header
                Divider().opacity(0.4)
                transcript
                if let request = vm.pendingConfirm {
                    ApprovalCard(request: request) { allow in
                        vm.resolveConfirm(allow: allow)
                    }
                    .padding(.horizontal, 20)
                    .padding(.bottom, 10)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }
                composer
                footer
            }
        }
        .frame(minWidth: 620, idealWidth: 760, minHeight: 620, idealHeight: 780)
        .preferredColorScheme(nil)
        .popover(isPresented: $showPermissions, arrowEdge: .bottom) {
            PermissionsPopover()
                .environmentObject(vm)
        }
        .popover(isPresented: $showAPISettings, arrowEdge: .bottom) {
            APISettingsPopover()
                .environmentObject(vm)
        }
        .animation(.easeInOut(duration: 0.2), value: vm.pendingConfirm)
    }

    private var backgroundGradient: some View {
        ZStack {
            VisualEffectBlur(material: .hudWindow, blendingMode: .behindWindow)
            LinearGradient(
                colors: [
                    Color.accentColor.opacity(0.14),
                    Color.cyan.opacity(0.06),
                    Color.clear
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            // Liquid-glass highlight sheen
            RadialGradient(
                colors: [.white.opacity(0.18), .clear],
                center: .topLeading,
                startRadius: 20,
                endRadius: 420
            )
        }
        .ignoresSafeArea()
        .background(WindowConfigurator())
    }

    // MARK: - Header

    private var header: some View {
        HStack(spacing: 14) {
            ZStack {
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [Color.accentColor, Color.cyan.opacity(0.85)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .frame(width: 42, height: 42)
                Image(systemName: "bolt.fill")
                    .font(.system(size: 20, weight: .bold))
                    .foregroundStyle(.white)
            }

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 8) {
                    Text("SkyFree")
                        .font(.system(size: 19, weight: .bold, design: .rounded))
                    Text(L10n.t("本地桌面智能体", "Local desktop agent"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Text(subtitle)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Spacer()

            StatusPill(status: vm.status)

            Button {
                showPermissions.toggle()
            } label: {
                HStack(spacing: 5) {
                    Circle()
                        .fill(permissionColor)
                        .frame(width: 8, height: 8)
                    Text(L10n.t("权限", "Permissions"))
                        .font(.caption.weight(.medium))
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(.ultraThinMaterial, in: Capsule())
            }
            .buttonStyle(.plain)
            .help(L10n.t("查看 macOS 权限状态", "View macOS permission status"))

            Button {
                showAPISettings.toggle()
            } label: {
                HStack(spacing: 5) {
                    Circle()
                        .fill(vm.apiConfigured ? Color.green : Color.orange)
                        .frame(width: 8, height: 8)
                    Text("API")
                        .font(.caption.weight(.medium))
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(.ultraThinMaterial, in: Capsule())
            }
            .buttonStyle(.plain)
            .help(L10n.t("DeepSeek API 设置", "DeepSeek API settings"))

            Button {
                MiniWindowController.shared.show(viewModel: vm)
            } label: {
                Image(systemName: "rectangle.compress.vertical")
                    .font(.system(size: 12, weight: .semibold))
                    .padding(7)
                    .background(.ultraThinMaterial, in: Circle())
            }
            .buttonStyle(.plain)
            .help(L10n.t("小窗模式 (⌘⇧M)", "Mini mode (⌘⇧M)"))
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    private var subtitle: String {
        switch vm.connectionState {
        case .running(let pid): return "已连接守护进程 (pid \(pid)) · \(vm.modelLabel)"
        case .starting: return "正在启动守护进程…"
        case .stopped: return "未连接"
        case .unavailable: return "未找到 thunder-agentd"
        case .crashed(let reason): return "守护进程断开：\(reason)"
        }
    }

    private var permissionColor: Color {
        guard let accessibility = vm.permissionStatuses[.accessibility] else { return .gray }
        return accessibility == .granted ? .green : .orange
    }

    // MARK: - Transcript

    private var transcript: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 10) {
                    ForEach(vm.messages) { message in
                        MessageRow(message: message)
                            .id(message.id)
                    }
                    if vm.messages.isEmpty {
                        emptyState
                    }
                }
                .padding(.horizontal, 20)
                .padding(.vertical, 16)
            }
            .onChange(of: vm.messages.count) { _, _ in
                if let last = vm.messages.last {
                    withAnimation(.easeOut(duration: 0.18)) {
                        proxy.scrollTo(last.id, anchor: .bottom)
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var emptyState: some View {
        VStack(spacing: 10) {
            Image(systemName: "sparkles")
                .font(.system(size: 30))
                .foregroundStyle(.secondary)
            Text(L10n.t("说一句话，让它替你在电脑上操作", "Say one thing. Let it work your computer."))
                .font(.headline)
            Text(L10n.t("本地 24fps 差分 · 帧意图模型 · DeepSeek 规划 · 每一步可随时停止", "Local 24fps diff · frame-intent model · DeepSeek planner · stop anytime"))
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.top, 80)
    }

    // MARK: - Composer

    private var composer: some View {
        VStack(spacing: 10) {
            HStack(spacing: 8) {
                suggestionChip(L10n.t("计算 12×34", "Calculate 12×34"))
                suggestionChip(L10n.t("计算 56×78", "Calculate 56×78"))
                suggestionChip(L10n.t("发送邮件（演示确认）", "Send email (approval demo)"))
                Spacer()
            }
            .padding(.horizontal, 20)

            VStack(spacing: 8) {
                ZStack(alignment: .topLeading) {
                    if vm.inputText.isEmpty && vm.status != .listening {
                        Text(L10n.t("告诉 SkyFree 你想做什么…（回车发送 · Shift+回车换行 · 长按空格说话）",
                                    "Tell SkyFree what to do… (Enter sends · Shift+Enter newline · hold Space to talk)"))
                            .foregroundStyle(.tertiary)
                            .padding(.top, 8)
                            .padding(.leading, 5)
                            .allowsHitTesting(false)
                    }
                    ComposerTextView(
                        text: $vm.inputText,
                        isListening: vm.status == .listening,
                        liveTranscript: vm.liveTranscript,
                        onSubmit: { vm.submit() },
                        onVoiceStart: { vm.beginListening() },
                        onVoiceEnd: { vm.endListening() }
                    )
                    .frame(minHeight: 54, maxHeight: 110)
                    .opacity(vm.status == .listening ? 0.02 : 1)

                    if vm.status == .listening {
                        HStack(spacing: 8) {
                            Image(systemName: "waveform")
                                .symbolEffect(.variableColor.iterative, isActive: true)
                                .foregroundStyle(.purple)
                            Text(vm.liveTranscript.isEmpty
                                 ? L10n.t("正在聆听… 松开空格发送", "Listening… release Space to send")
                                 : vm.liveTranscript)
                                .font(.system(size: 14))
                                .foregroundStyle(vm.liveTranscript.isEmpty ? .secondary : .primary)
                                .lineLimit(2)
                        }
                        .padding(.top, 8)
                        .padding(.leading, 5)
                        .allowsHitTesting(false)
                    }
                }
                .padding(10)
                .background(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .fill(Color(nsColor: .textBackgroundColor).opacity(0.42))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(Color.primary.opacity(0.12), lineWidth: 1)
                )

                HStack(spacing: 10) {
                    HoldToSpeakButton(
                        isListening: vm.status == .listening,
                        onStart: { vm.beginListening() },
                        onEnd: { vm.endListening() }
                    )

                    Button {
                        vm.togglePause()
                    } label: {
                        Label(vm.status == .paused ? L10n.t("继续", "Resume") : L10n.t("暂停", "Pause"), systemImage: vm.status == .paused ? "play.fill" : "pause.fill")
                            .font(.system(size: 12, weight: .medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.regular)

                    Spacer()

                    Button {
                        vm.stop()
                    } label: {
                        Label(L10n.t("停止", "Stop"), systemImage: "stop.fill")
                            .font(.system(size: 12, weight: .medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.regular)
                    .keyboardShortcut(".", modifiers: .command)
                    .help("停止当前任务 (⌘.)")

                    Button {
                        vm.submit()
                    } label: {
                        HStack(spacing: 6) {
                            Text(L10n.t("发送", "Send"))
                            Image(systemName: "arrow.up")
                        }
                        .font(.system(size: 13, weight: .semibold))
                        .padding(.horizontal, 6)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .keyboardShortcut(.return, modifiers: .command)
                    .disabled(vm.inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    .help("发送任务 (回车 / ⌘↩)")
                }
            }
            .padding(12)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.08), lineWidth: 1)
            )
            .padding(.horizontal, 20)
            .padding(.bottom, 8)
        }
    }

    private func suggestionChip(_ text: String) -> some View {
        Button {
            vm.submitSuggestion(text)
        } label: {
            Text(text)
                .font(.caption)
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(Color.primary.opacity(0.06), in: Capsule())
        }
        .buttonStyle(.plain)
    }

    // MARK: - Footer

    private var footer: some View {
        HStack(spacing: 14) {
            Label(L10n.t("步数", "Steps") + " \(vm.cost.steps)/\(vm.cost.maxSteps)", systemImage: "list.number")
            Label(L10n.t("Token", "Tokens") + " \(vm.cost.totalTokens)", systemImage: "text.alignleft")
            Label(String(format: "¥%.4f", vm.cost.estimatedCostCNY), systemImage: "yensign.circle")
            Spacer()
            Text(L10n.t("本地优先 · 可随时接管", "Local-first · take over anytime"))
                .foregroundStyle(.secondary)
        }
        .font(.caption)
        .foregroundStyle(.secondary)
        .padding(.horizontal, 20)
        .padding(.bottom, 10)
    }
}

// MARK: - Components

private struct StatusPill: View {
    let status: UIStatus

    private var color: Color {
        switch status {
        case .idle: return .secondary
        case .observing: return .blue
        case .executing: return .orange
        case .listening: return .purple
        case .paused: return .yellow
        }
    }

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: status.symbolName)
                .font(.system(size: 12, weight: .semibold))
            Text(status.title)
                .font(.caption.weight(.semibold))
        }
        .foregroundStyle(color)
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(color.opacity(0.12), in: Capsule())
        .overlay(Capsule().strokeBorder(color.opacity(0.25), lineWidth: 1))
    }
}

private struct MessageRow: View {
    let message: ChatMessage

    var body: some View {
        switch message.role {
        case .user:
            HStack {
                Spacer(minLength: 80)
                Text(message.text)
                    .font(.system(size: 14))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 9)
                    .background(
                        LinearGradient(colors: [Color.accentColor, Color.accentColor.opacity(0.8)],
                                       startPoint: .topLeading, endPoint: .bottomTrailing),
                        in: RoundedRectangle(cornerRadius: 16, style: .continuous)
                    )
                    .textSelection(.enabled)
            }
        case .assistant:
            HStack(alignment: .top, spacing: 10) {
                avatar
                Text(message.text)
                    .font(.system(size: 14))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 9)
                    .background(Color(nsColor: .controlBackgroundColor).opacity(0.5),
                                in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                    .textSelection(.enabled)
                Spacer(minLength: 40)
            }
        case .progress:
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text(message.text)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding(.leading, 44)
        case .activity:
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "terminal")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                Text(message.text)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8))
            .padding(.leading, 44)
        case .notice:
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.system(size: 11))
                    .foregroundStyle(.orange)
                Text(message.text)
                    .font(.caption)
                    .foregroundStyle(.primary)
                    .textSelection(.enabled)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.orange.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.orange.opacity(0.25)))
        case .error:
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "xmark.octagon.fill")
                    .font(.system(size: 11))
                    .foregroundStyle(.red)
                Text(message.text)
                    .font(.caption)
                    .textSelection(.enabled)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.red.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
        }
    }

    private var avatar: some View {
        ZStack {
            Circle()
                .fill(LinearGradient(colors: [Color.accentColor, Color.cyan.opacity(0.8)],
                                     startPoint: .topLeading, endPoint: .bottomTrailing))
                .frame(width: 30, height: 30)
            Image(systemName: "bolt.fill")
                .font(.system(size: 13, weight: .bold))
                .foregroundStyle(.white)
        }
    }
}

private struct HoldToSpeakButton: View {
    let isListening: Bool
    let onStart: () -> Void
    let onEnd: () -> Void
    @State private var pressing = false

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: isListening ? "waveform" : "mic.fill")
                .symbolEffect(.variableColor.iterative, isActive: isListening)
            Text(isListening ? L10n.t("松开结束", "Release to finish") : L10n.t("长按空格说话", "Hold Space to talk"))
                .font(.system(size: 12, weight: .medium))
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .background(
            (isListening ? Color.purple.opacity(0.22) : Color.primary.opacity(0.06)),
            in: Capsule()
        )
        .overlay(Capsule().strokeBorder(isListening ? Color.purple.opacity(0.5) : Color.clear, lineWidth: 1))
        .contentShape(Capsule())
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
    }
}

private struct ApprovalCard: View {
    let request: ConfirmRequest
    let onDecide: (Bool) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "hand.raised.fill")
                    .foregroundStyle(.red)
                Text(L10n.t("需要你的确认", "Needs your approval"))
                    .font(.headline)
                Spacer()
                Text(request.risk)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.red)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Color.red.opacity(0.12), in: Capsule())
            }

            Text(request.actionSummary)
                .font(.callout.weight(.medium))

            if !request.inputText.isEmpty {
                ScrollView {
                    Text(request.inputText)
                        .font(.system(size: 11, design: .monospaced))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .textSelection(.enabled)
                }
                .frame(maxHeight: 86)
                .padding(8)
                .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 8))
            }

            HStack {
                Text(L10n.t("仅本次放行，不会记忆为永久授权", "Allowed once only; never remembered"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Button(L10n.t("不允许", "Don't allow"), role: .destructive) { onDecide(false) }
                    .buttonStyle(.bordered)
                Button(L10n.t("允许一次", "Allow once")) { onDecide(true) }
                    .buttonStyle(.borderedProminent)
            }
        }
        .padding(14)
        .background(Color.red.opacity(0.07), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(Color.red.opacity(0.28), lineWidth: 1)
        )
    }
}

private struct PermissionsPopover: View {
    @EnvironmentObject private var vm: MainViewModel

    static func localizedTitle(_ kind: PermissionKind) -> String {
        switch kind {
        case .accessibility: return L10n.t("辅助功能", "Accessibility")
        case .screenRecording: return L10n.t("屏幕录制", "Screen Recording")
        case .postEvents: return L10n.t("发送事件", "Post Events")
        case .inputMonitoring: return L10n.t("输入监控", "Input Monitoring")
        case .microphone: return L10n.t("麦克风", "Microphone")
        }
    }

    static func localizedDetail(_ kind: PermissionKind) -> String {
        switch kind {
        case .accessibility: return L10n.t("必需 · 读取界面元素并操作应用", "Required · read UI elements and control apps")
        case .screenRecording: return L10n.t("可选 · 仅看图任务需要，不开也能用界面元素模式", "Optional · only for vision tasks; AX mode works without it")
        case .postEvents: return L10n.t("可选 · 发送点击与键盘输入", "Optional · send clicks and key events")
        case .inputMonitoring: return L10n.t("可选 · 检测用户接管与全局热键", "Optional · detect takeover and global hotkeys")
        case .microphone: return L10n.t("可选 · 只在长按空格说话时申请", "Optional · only requested when holding Space to talk")
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text(L10n.t("系统权限（只需「辅助功能」）", "System Permissions (Accessibility only)"))
                    .font(.headline)
                Spacer()
                Button(L10n.t("刷新", "Refresh")) { vm.refreshPermissions() }
                    .buttonStyle(.link)
            }
            ForEach(PermissionKind.allCases) { kind in
                HStack(spacing: 10) {
                    let status = vm.permissionStatuses[kind] ?? .unknown
                    let required = kind == .accessibility
                    Image(systemName: status == .granted ? "checkmark.circle.fill" : (required ? "exclamationmark.circle.fill" : "minus.circle"))
                        .foregroundStyle(status == .granted ? .green : (required ? .orange : .secondary))
                    VStack(alignment: .leading, spacing: 1) {
                        Text(Self.localizedTitle(kind)).font(.callout.weight(.medium))
                        Text(Self.localizedDetail(kind)).font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    if status != .granted {
                        Button(L10n.t("授权", "Grant")) { vm.requestPermission(kind) }
                            .controlSize(.small)
                    }
                    Button(L10n.t("设置", "Settings")) { vm.openSettings(kind) }
                        .controlSize(.small)
                }
            }
            Text(L10n.t("提示：在系统设置里打开开关后，如果状态仍显示未授权，请完全退出并重新打开 SkyFree。", "Tip: after turning the switch on in System Settings, if the status still shows not granted, quit and reopen SkyFree."))
                .font(.caption2)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(16)
        .frame(width: 460)
    }
}


private struct APISettingsPopover: View {
    @EnvironmentObject private var vm: MainViewModel
    @State private var key: String = ""
    @State private var revealed = false

    private var providerBinding: Binding<String> {
        Binding(get: { vm.chatProvider }, set: { vm.setChatProvider($0) })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(L10n.t("模型与 API 设置", "Model & API Settings"))
                .font(.headline)

            VStack(alignment: .leading, spacing: 6) {
                Text(L10n.t("回答模型", "Chat provider"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker("", selection: providerBinding) {
                    Text(L10n.t("自动（DeepSeek → 反代 → Ollama）", "Auto (DeepSeek → proxy → Ollama)")).tag("auto")
                    Text(L10n.t("一切皆可反代（本机 9411）", "Local proxy (9411)")).tag("local_proxy")
                    Text("DeepSeek").tag("deepseek")
                    Text(L10n.t("本地 Ollama", "Local Ollama")).tag("ollama")
                }
                .labelsHidden()
                .pickerStyle(.menu)
            }

            Divider()

            HStack {
                Text(L10n.t("DeepSeek API Key", "DeepSeek API Key"))
                    .font(.subheadline)
                Spacer()
                Circle()
                    .fill(vm.apiConfigured ? Color.green : Color.orange)
                    .frame(width: 8, height: 8)
                Text(vm.apiConfigured ? L10n.t("已配置", "Configured") : L10n.t("未配置", "Not configured"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Text(L10n.t("Key 仅保存在本机 ~/Library/Application Support/SkyFree/config.json（权限 600），不会上传。", "The key is stored only locally in ~/Library/Application Support/SkyFree/config.json (mode 600) and never uploaded."))
                .font(.caption)
                .foregroundStyle(.secondary)

            HStack(spacing: 8) {
                Group {
                    if revealed {
                        TextField("sk-...", text: $key)
                    } else {
                        SecureField("sk-...", text: $key)
                    }
                }
                .textFieldStyle(.roundedBorder)
                Button {
                    revealed.toggle()
                } label: {
                    Image(systemName: revealed ? "eye.slash" : "eye")
                }
                .buttonStyle(.borderless)
            }

            HStack(spacing: 8) {
                Button(L10n.t("保存", "Save")) {
                    vm.saveAPIKey(key)
                }
                .buttonStyle(.borderedProminent)

                Button(L10n.t("测试连接", "Test")) {
                    vm.testAPIKey(key)
                }
                .disabled(vm.apiTesting)

                if vm.apiTesting { ProgressView().controlSize(.small) }

                Spacer()
            }

            if !vm.apiStatus.isEmpty {
                Text(vm.apiStatus)
                    .font(.caption)
                    .foregroundStyle(vm.apiConfigured ? .green : .orange)
            }

            Divider()

            HStack {
                Text(L10n.t("一切皆可反代", "Local proxy"))
                    .font(.subheadline)
                Spacer()
                Button(L10n.t("测试反代", "Test proxy")) {
                    vm.testProxyConnection()
                }
                .disabled(vm.proxyTesting)
                if vm.proxyTesting { ProgressView().controlSize(.small) }
            }
            Text(L10n.t("默认读取 ~/Desktop/一切皆可反代/config.json 的地址与 Key，模型为 doubao-work。", "Reads address and key from ~/Desktop/一切皆可反代/config.json; model is doubao-work."))
                .font(.caption)
                .foregroundStyle(.secondary)
            if !vm.proxyStatus.isEmpty {
                Text(vm.proxyStatus)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(16)
        .frame(width: 440)
        .onAppear {
            if key.isEmpty { key = SkyFreeConfig.deepSeekAPIKey() }
        }
    }
}
