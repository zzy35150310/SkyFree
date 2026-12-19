import AppKit
import SwiftUI

/// Composer text view with two desktop-agent shortcuts baked in:
///   • Enter            → send immediately (Shift+Enter inserts a newline)
///   • Hold Space ≥0.3s → push-to-talk voice; release sends the transcript
///   • Quick tap Space  → normal space character
/// Chinese IME composition (hasMarkedText) is never intercepted.
struct ComposerTextView: NSViewRepresentable {
    @Binding var text: String
    var isListening: Bool
    var liveTranscript: String
    var onSubmit: () -> Void
    var onVoiceStart: () -> Void
    var onVoiceEnd: () -> Void

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSScrollView()
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.wantsLayer = true

        let textView = HoldSpaceTextView()
        textView.delegate = context.coordinator
        textView.isEditable = true
        textView.isSelectable = true
        textView.isRichText = false
        textView.drawsBackground = false
        textView.font = NSFont.systemFont(ofSize: 14)
        textView.textColor = .labelColor
        textView.insertionPointColor = .labelColor
        textView.textContainerInset = NSSize(width: 2, height: 6)
        textView.isVerticallyResizable = true
        textView.isHorizontallyResizable = false
        textView.autoresizingMask = [.width]
        textView.textContainer?.widthTracksTextView = true
        textView.textContainer?.containerSize = NSSize(width: 0, height: CGFloat.greatestFiniteMagnitude)
        textView.minSize = NSSize(width: 0, height: 0)
        textView.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        textView.isAutomaticQuoteSubstitutionEnabled = false
        textView.isAutomaticDashSubstitutionEnabled = false
        textView.isAutomaticTextReplacementEnabled = false
        textView.isContinuousSpellCheckingEnabled = false
        textView.applyHandlers(from: self)
        scroll.documentView = textView
        context.coordinator.textView = textView
        DispatchQueue.main.async { [weak textView] in
            guard let textView, let window = textView.window else { return }
            window.makeFirstResponder(textView)
        }
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let textView = scroll.documentView as? HoldSpaceTextView else { return }
        context.coordinator.parent = self
        textView.applyHandlers(from: self)
        if textView.string != text && !context.coordinator.isPushingFromTextView {
            textView.string = text
            let length = (text as NSString).length
            textView.setSelectedRange(NSRange(location: length, length: 0))
        }
    }

    final class Coordinator: NSObject, NSTextViewDelegate {
        var parent: ComposerTextView
        weak var textView: HoldSpaceTextView?
        var isPushingFromTextView = false

        init(_ parent: ComposerTextView) {
            self.parent = parent
        }

        func textDidChange(_ notification: Notification) {
            guard let tv = notification.object as? NSTextView else { return }
            isPushingFromTextView = true
            parent.text = tv.string
            isPushingFromTextView = false
        }
    }
}

final class HoldSpaceTextView: NSTextView {
    var onSubmit: (() -> Void)?
    var onVoiceStart: (() -> Void)?
    var onVoiceEnd: (() -> Void)?

    private var holdTimer: Timer?
    private var spaceIsDown = false
    private var voiceHolding = false
    private let holdDelay: TimeInterval = 0.3

    func applyHandlers(from view: ComposerTextView) {
        onSubmit = view.onSubmit
        onVoiceStart = view.onVoiceStart
        onVoiceEnd = view.onVoiceEnd
    }

    override func keyDown(with event: NSEvent) {
        // Never intercept while an input method (e.g. Chinese pinyin) is composing.
        if hasMarkedText() {
            super.keyDown(with: event)
            return
        }
        // Space: hold → voice, quick tap → normal space.
        if event.keyCode == 49 {
            if event.isARepeat { return }
            spaceIsDown = true
            voiceHolding = false
            holdTimer?.invalidate()
            let timer = Timer(timeInterval: holdDelay, repeats: false) { [weak self] _ in
                DispatchQueue.main.async {
                    guard let self, self.spaceIsDown else { return }
                    self.voiceHolding = true
                    self.onVoiceStart?()
                }
            }
            RunLoop.main.add(timer, forMode: .common)
            holdTimer = timer
            return
        }
        // Return / Enter: Enter sends, Shift+Enter inserts newline.
        if event.keyCode == 36 || event.keyCode == 76 {
            if event.modifierFlags.contains(.shift) {
                super.keyDown(with: event)
                return
            }
            onSubmit?()
            return
        }
        super.keyDown(with: event)
    }

    override func keyUp(with event: NSEvent) {
        if event.keyCode == 49 && spaceIsDown {
            spaceIsDown = false
            holdTimer?.invalidate()
            holdTimer = nil
            if voiceHolding {
                voiceHolding = false
                onVoiceEnd?()
            } else {
                insertText(" ", replacementRange: selectedRange())
            }
            return
        }
        super.keyUp(with: event)
    }

    override func resignFirstResponder() -> Bool {
        if spaceIsDown {
            spaceIsDown = false
            holdTimer?.invalidate()
            holdTimer = nil
            if voiceHolding {
                voiceHolding = false
                onVoiceEnd?()
            }
        }
        return super.resignFirstResponder()
    }
}