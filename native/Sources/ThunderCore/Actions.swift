import Foundation
import AppKit
import ApplicationServices
import CoreGraphics
import QuartzCore

public enum MouseButton: String, Equatable, Sendable {
    case left
    case right
    case middle

    var cgButton: CGMouseButton {
        switch self {
        case .left: return .left
        case .right: return .right
        case .middle: return .center
        }
    }

    var downType: CGEventType {
        switch self {
        case .left: return .leftMouseDown
        case .right: return .rightMouseDown
        case .middle: return .otherMouseDown
        }
    }

    var upType: CGEventType {
        switch self {
        case .left: return .leftMouseUp
        case .right: return .rightMouseUp
        case .middle: return .otherMouseUp
        }
    }

    var dragType: CGEventType {
        switch self {
        case .left: return .leftMouseDragged
        case .right: return .rightMouseDragged
        case .middle: return .otherMouseDragged
        }
    }
}

public enum Action: Equatable, Sendable {
    case move(x: Double, y: Double)
    case movePath(points: [CGPoint], durationMs: Int)
    case click(x: Double, y: Double, button: MouseButton, clicks: Int)
    case drag(fromX: Double, fromY: Double, toX: Double, toY: Double, durationMs: Int, button: MouseButton)
    case type(text: String)
    case key(keycode: Int, modifiers: [String])
    case hotkey(keycode: Int, modifiers: [String])
    case scroll(dx: Double, dy: Double, x: Double?, y: Double?)
    case openApp(bundleID: String)
    case axPress(elementID: String)
    case axSetValue(elementID: String, text: String)
    case wait(ms: Int)

    public var name: String {
        switch self {
        case .move: return "move"
        case .movePath: return "move_path"
        case .click(_, _, let button, let clicks):
            if button == .right { return "right_click" }
            if button == .middle { return "middle_click" }
            return clicks >= 2 ? "double_click" : "click"
        case .drag: return "drag"
        case .type: return "type"
        case .key: return "key"
        case .hotkey: return "hotkey"
        case .scroll: return "scroll"
        case .openApp: return "open_app"
        case .axPress: return "ax_press"
        case .axSetValue: return "ax_set_value"
        case .wait: return "wait"
        }
    }
}

public enum ActionParseError: Error, LocalizedError, Equatable, Sendable {
    case notAnObject
    case missingField(String)
    case invalidValue(String)
    case unsupportedAction(String)

    public var errorDescription: String? {
        switch self {
        case .notAnObject:
            return "Action must be a JSON object"
        case .missingField(let field):
            return "Missing required field '\(field)'"
        case .invalidValue(let message):
            return "Invalid action value: \(message)"
        case .unsupportedAction(let type):
            return "Unsupported action type '\(type)'"
        }
    }
}

public extension Action {
    static func parse(_ value: JSONValue) throws -> Action {
        guard case .object(let object) = value else {
            throw ActionParseError.notAnObject
        }
        guard let type = object["type"]?.stringValue?.lowercased() else {
            throw ActionParseError.missingField("type")
        }

        func string(_ key: String) throws -> String {
            guard let raw = object[key]?.stringValue else {
                throw ActionParseError.missingField(key)
            }
            return raw
        }

        func double(_ key: String) throws -> Double {
            guard let raw = object[key]?.doubleValue else {
                throw ActionParseError.missingField(key)
            }
            return raw
        }

        func optionalDouble(_ keys: [String]) -> Double? {
            for key in keys {
                if let value = object[key]?.doubleValue {
                    return value
                }
            }
            return nil
        }

        func modifiers() -> [String] {
            if let array = object["modifiers"]?.arrayValue {
                return array.compactMap { $0.stringValue }
            }
            if let string = object["modifiers"]?.stringValue {
                return string.split(whereSeparator: { $0 == "," || $0 == "+" || $0 == " " })
                    .map { String($0) }
            }
            return []
        }

        func mouseButton() -> MouseButton {
            guard let raw = object["button"]?.stringValue?.lowercased() else { return .left }
            return MouseButton(rawValue: raw) ?? .left
        }

        switch type {
        case "move":
            return .move(x: try double("x"), y: try double("y"))

        case "move_path":
            guard let raw = object["points"]?.arrayValue, !raw.isEmpty else {
                throw ActionParseError.missingField("points")
            }
            var pts: [CGPoint] = []
            for item in raw {
                if let x = item["x"]?.doubleValue, let y = item["y"]?.doubleValue {
                    pts.append(CGPoint(x: x, y: y))
                } else if let pair = item.arrayValue, pair.count >= 2,
                          let x = pair[0].doubleValue, let y = pair[1].doubleValue {
                    pts.append(CGPoint(x: x, y: y))
                }
            }
            guard !pts.isEmpty else { throw ActionParseError.invalidValue("empty points") }
            let duration = object["duration_ms"]?.intValue ?? 300
            return .movePath(points: pts, durationMs: max(0, min(duration, 5000)))

        case "click":
            let x = try double("x")
            let y = try double("y")
            let clicks = object["clicks"]?.intValue ?? 1
            return .click(x: x, y: y, button: mouseButton(), clicks: max(1, clicks))

        case "double_click", "doubleclick":
            return .click(x: try double("x"), y: try double("y"), button: .left, clicks: 2)

        case "right_click", "rightclick":
            return .click(x: try double("x"), y: try double("y"), button: .right, clicks: 1)

        case "drag":
            let fromX: Double
            let fromY: Double
            let toX: Double
            let toY: Double
            if let start = object["start"]?.objectValue, let end = object["end"]?.objectValue {
                guard let sx = start["x"]?.doubleValue, let sy = start["y"]?.doubleValue,
                      let ex = end["x"]?.doubleValue, let ey = end["y"]?.doubleValue else {
                    throw ActionParseError.missingField("start/end x,y")
                }
                fromX = sx; fromY = sy; toX = ex; toY = ey
            } else if let fx = optionalDouble(["from_x", "x"]),
                      let fy = optionalDouble(["from_y", "y"]),
                      let tx = optionalDouble(["to_x", "toX"]),
                      let ty = optionalDouble(["to_y", "toY"]) {
                fromX = fx; fromY = fy; toX = tx; toY = ty
            } else {
                throw ActionParseError.missingField("from_x/from_y/to_x/to_y")
            }
            let duration = object["duration_ms"]?.intValue ?? 300
            return .drag(
                fromX: fromX, fromY: fromY, toX: toX, toY: toY,
                durationMs: max(0, min(duration, 30_000)),
                button: mouseButton()
            )

        case "type", "type_text":
            return .type(text: try string("text"))

        case "key":
            let keycode: Int
            if let raw = object["keycode"]?.intValue {
                keycode = raw
            } else if let keyName = object["key"]?.stringValue, let mapped = KeyMap.keycode(for: keyName) {
                keycode = mapped
            } else {
                throw ActionParseError.missingField("keycode")
            }
            return .key(keycode: keycode, modifiers: modifiers())

        case "hotkey":
            if let accelerator = object["accelerator"]?.stringValue ?? object["keys"]?.stringValue {
                guard let parsed = KeyMap.parseAccelerator(accelerator) else {
                    throw ActionParseError.invalidValue("Unrecognized accelerator '\(accelerator)'")
                }
                let names = parseModifierNames(accelerator)
                return .hotkey(keycode: parsed.keycode, modifiers: names)
            }
            let keycode: Int
            if let raw = object["keycode"]?.intValue {
                keycode = raw
            } else if let keyName = object["key"]?.stringValue, let mapped = KeyMap.keycode(for: keyName) {
                keycode = mapped
            } else {
                throw ActionParseError.missingField("key")
            }
            return .hotkey(keycode: keycode, modifiers: modifiers())

        case "scroll":
            let dx = optionalDouble(["dx", "delta_x", "deltaX"]) ?? 0
            let dy = optionalDouble(["dy", "delta_y", "deltaY"]) ?? 0
            return .scroll(dx: dx, dy: dy, x: optionalDouble(["x"]), y: optionalDouble(["y"]))

        case "open_app", "openapp":
            let bundleID = object["bundle_id"]?.stringValue
                ?? object["bundleId"]?.stringValue
                ?? object["bundle"]?.stringValue
                ?? object["name"]?.stringValue
                ?? object["app"]?.stringValue
                ?? object["app_name"]?.stringValue
            guard let bundleID, !bundleID.isEmpty else {
                throw ActionParseError.missingField("bundle_id")
            }
            return .openApp(bundleID: bundleID)

        case "ax_press", "axpress":
            return .axPress(elementID: try string("element_id"))

        case "ax_set_value", "axsetvalue":
            let text = object["text"]?.stringValue ?? object["value"]?.stringValue
            guard let text else {
                throw ActionParseError.missingField("text")
            }
            return .axSetValue(elementID: try string("element_id"), text: text)

        case "wait":
            let ms = object["ms"]?.intValue ?? object["duration_ms"]?.intValue ?? 100
            return .wait(ms: max(0, min(ms, 120_000)))

        default:
            throw ActionParseError.unsupportedAction(type)
        }
    }

    private static func parseModifierNames(_ accelerator: String) -> [String] {
        let normalized = accelerator
            .replacingOccurrences(of: "⌘", with: "cmd+")
            .replacingOccurrences(of: "⌥", with: "alt+")
            .replacingOccurrences(of: "⇧", with: "shift+")
            .replacingOccurrences(of: "⌃", with: "ctrl+")
        var parts = normalized.split(separator: "+").map { String($0).trimmingCharacters(in: .whitespaces).lowercased() }
        if !parts.isEmpty { parts.removeLast() }
        return parts.filter { !$0.isEmpty }
    }
}

public enum ActionError: Error, LocalizedError, Equatable, Sendable {
    case cancelled
    case elementNotFound(String)
    case axActionFailed(String)
    case appNotFound(String)
    case timeout(String)
    case eventCreationFailed(String)
    case failed(String)

    public var errorDescription: String? {
        switch self {
        case .cancelled:
            return "Action cancelled by epoch"
        case .elementNotFound(let id):
            return "AX element '\(id)' not found in cache; take a fresh ax_snapshot first"
        case .axActionFailed(let message):
            return "AX action failed: \(message)"
        case .appNotFound(let bundleID):
            return "Application with bundle id '\(bundleID)' not found"
        case .timeout(let what):
            return "Timed out: \(what)"
        case .eventCreationFailed(let what):
            return "Failed to create CGEvent: \(what)"
        case .failed(let message):
            return message
        }
    }

    public var code: String {
        switch self {
        case .cancelled: return "cancelled"
        case .elementNotFound: return "not_found"
        case .appNotFound: return "not_found"
        case .timeout: return "timeout"
        default: return "action_failed"
        }
    }
}

public struct ActionOutcome: Codable, Equatable, Sendable {
    public var action: String
    public var method: String
    public var elapsedMs: Double
    public var detail: String?

    enum CodingKeys: String, CodingKey {
        case action
        case method
        case elapsedMs = "elapsed_ms"
        case detail
    }

    public init(action: String, method: String, elapsedMs: Double, detail: String? = nil) {
        self.action = action
        self.method = method
        self.elapsedMs = elapsedMs
        self.detail = detail
    }
}

/// Marker written into kCGEventSourceUserData so the event tap can distinguish
/// synthetic events from real user input.
public enum SyntheticEvent {
    public static let marker: Int64 = 0x5448_554E // "THUN"

    public static func stamp(_ event: CGEvent, marker: Int64 = SyntheticEvent.marker) {
        event.setIntegerValueField(.eventSourceUserData, value: marker)
    }

    public static func isSynthetic(_ event: CGEvent, marker: Int64 = SyntheticEvent.marker) -> Bool {
        event.getIntegerValueField(.eventSourceUserData) == marker
    }
}

public final class ActionExecutor: @unchecked Sendable {
    public let axCache: AXElementCache
    public let epochController: EpochController
    public let marker: Int64
    private let source: CGEventSource?

    public init(
        axCache: AXElementCache = AXElementCache(),
        epochController: EpochController = EpochController(),
        marker: Int64 = SyntheticEvent.marker
    ) {
        self.axCache = axCache
        self.epochController = epochController
        self.marker = marker
        self.source = CGEventSource(stateID: .hidSystemState)
    }

    public func execute(_ action: Action, epoch: Int? = nil) throws -> ActionOutcome {
        let activeEpoch = epoch ?? epochController.current
        try checkCancelled(activeEpoch)
        let started = Date()
        let outcome = try perform(action, epoch: activeEpoch)
        let elapsed = Date().timeIntervalSince(started) * 1000.0
        return ActionOutcome(
            action: action.name,
            method: outcome.method,
            elapsedMs: (elapsed * 1000).rounded() / 1000,
            detail: outcome.detail
        )
    }

    private func checkCancelled(_ epoch: Int) throws {
        if epochController.isCancelled(epoch) {
            throw ActionError.cancelled
        }
    }

    private struct MethodResult {
        let method: String
        let detail: String?
        init(_ method: String, detail: String? = nil) {
            self.method = method
            self.detail = detail
        }
    }

    private func perform(_ action: Action, epoch: Int) throws -> MethodResult {
        switch action {
        case .move(let x, let y):
            try checkCancelled(epoch)
            postMouse(.mouseMoved, at: CGPoint(x: x, y: y), button: .left, clicks: 0)
            return MethodResult("cgevent")

        case .movePath(let points, let durationMs):
            try checkCancelled(epoch)
            let total = max(1, durationMs)
            let steps = max(1, min(total / 16, 120))
            let start = CACurrentMediaTime()
            var last = points[points.count - 1]
            for i in 1...steps {
                try checkCancelled(epoch)
                let t = Double(i) / Double(steps)
                let eased = t * t * (3.0 - 2.0 * t)  // smoothstep
                let pos = Self.interpolatePath(points, eased)
                postMouse(.mouseMoved, at: pos, button: .left, clicks: 0)
                last = pos
                let target = start + (Double(i) / Double(steps)) * Double(total) / 1000.0
                let now = CACurrentMediaTime()
                if target > now { usleep(useconds_t((target - now) * 1_000_000)) }
            }
            postMouse(.mouseMoved, at: last, button: .left, clicks: 0)
            return MethodResult("cgevent_path")

        case .click(let x, let y, let button, let clicks):
            try checkCancelled(epoch)
            let method = try postClick(x: x, y: y, button: button, clicks: clicks, epoch: epoch)
            return MethodResult(method)

        case .drag(let fromX, let fromY, let toX, let toY, let durationMs, let button):
            try postDrag(
                from: CGPoint(x: fromX, y: fromY),
                to: CGPoint(x: toX, y: toY),
                durationMs: durationMs,
                button: button,
                epoch: epoch
            )
            return MethodResult("cgevent")

        case .type(let text):
            try checkCancelled(epoch)
            let method = try typeText(text, epoch: epoch)
            return MethodResult(method)

        case .key(let keycode, let modifiers):
            try checkCancelled(epoch)
            let flags = KeyMap.modifiers(from: modifiers)
            try postKey(keycode: CGKeyCode(keycode), flags: flags)
            return MethodResult("cgevent")

        case .hotkey(let keycode, let modifiers):
            try checkCancelled(epoch)
            let flags = KeyMap.modifiers(from: modifiers)
            try postKey(keycode: CGKeyCode(keycode), flags: flags)
            return MethodResult("cgevent")

        case .scroll(let dx, let dy, let x, let y):
            try checkCancelled(epoch)
            if let x, let y {
                // Wheel events are routed by pointer position. Move the pointer to
                // (x, y) while it is hidden, post the wheel, then put it straight
                // back so the user's mouse never appears to move.
                let point = CGPoint(x: x, y: y)
                let origin = CGEvent(source: nil)?.location
                hideSystemPointer()
                postMouse(.mouseMoved, at: point, button: .left, clicks: 0)
                usleep(8_000)
                let event = try makeScrollEvent(dx: dx, dy: dy)
                event.post(tap: .cghidEventTap)
                usleep(8_000)
                if let origin { restorePointerIfUnmoved(to: origin, expectedAt: point) }
                showSystemPointer()
            } else {
                let event = try makeScrollEvent(dx: dx, dy: dy)
                event.post(tap: .cghidEventTap)
            }
            return MethodResult("cgevent")

        case .openApp(let bundleID):
            try checkCancelled(epoch)
            try openApp(bundleID: bundleID)
            return MethodResult("workspace")

        case .axPress(let elementID):
            try checkCancelled(epoch)
            return try axPress(elementID: elementID, epoch: epoch)

        case .axSetValue(let elementID, let text):
            try checkCancelled(epoch)
            return try axSetValue(elementID: elementID, text: text, epoch: epoch)

        case .wait(let ms):
            try wait(ms: ms, epoch: epoch)
            return MethodResult("noop")
        }
    }

    // MARK: - Mouse

    private static func interpolatePath(_ points: [CGPoint], _ t: Double) -> CGPoint {
        guard points.count > 1 else { return points.first ?? .zero }
        let scaled = t * Double(points.count - 1)
        let idx = min(points.count - 2, max(0, Int(scaled)))
        let frac = CGFloat(scaled - Double(idx))
        let a = points[idx], b = points[idx + 1]
        return CGPoint(x: a.x + (b.x - a.x) * frac, y: a.y + (b.y - a.y) * frac)
    }

    private func postMouse(
        _ type: CGEventType,
        at point: CGPoint,
        button: MouseButton,
        clicks: Int64
    ) {
        guard let event = CGEvent(
            mouseEventSource: source,
            mouseType: type,
            mouseCursorPosition: point,
            mouseButton: button.cgButton
        ) else {
            return
        }
        SyntheticEvent.stamp(event, marker: marker)
        if clicks > 0 {
            event.setIntegerValueField(.mouseEventClickState, value: clicks)
        }
        event.post(tap: .cghidEventTap)
    }

    private func makeScrollEvent(dx: Double, dy: Double) throws -> CGEvent {
        guard let event = CGEvent(
            scrollWheelEvent2Source: source,
            units: .pixel,
            wheelCount: 2,
            wheel1: Int32(dy.rounded()),
            wheel2: Int32(dx.rounded()),
            wheel3: 0
        ) else {
            throw ActionError.eventCreationFailed("scroll")
        }
        SyntheticEvent.stamp(event, marker: marker)
        return event
    }

    /// Performs a click at (x, y) without relocating the user's real pointer.
    ///
    /// 1. Preferred: ask the Accessibility element under the point to press
    ///    itself — nothing moves at all.
    /// 2. Fallback (double/right click, or elements without AXPress): synthesize
    ///    the click events while the system pointer is hidden, then put the
    ///    pointer back exactly where the user had it before showing it again.
    ///    If the user moved the mouse during the click we never fight them.
    private func postClick(x: Double, y: Double, button: MouseButton, clicks: Int, epoch: Int) throws -> String {
        let point = CGPoint(x: x, y: y)

        if button == .left, clicks == 1, try axPressAtPoint(point, epoch: epoch) {
            return "axpress_at_point"
        }

        let origin = CGEvent(source: nil)?.location
        hideSystemPointer()
        defer {
            if let origin { restorePointerIfUnmoved(to: origin, expectedAt: point) }
            showSystemPointer()
        }

        var buttonIsDown = false
        defer {
            if buttonIsDown {
                postMouse(button.upType, at: point, button: button, clicks: Int64(clicks))
            }
        }
        for index in 1...max(1, clicks) {
            try checkCancelled(epoch)
            postMouse(button.downType, at: point, button: button, clicks: Int64(index))
            buttonIsDown = true
            usleep(20_000)
            postMouse(button.upType, at: point, button: button, clicks: Int64(index))
            buttonIsDown = false
            if index < clicks {
                usleep(40_000)
            }
        }
        return "cgevent"
    }

    /// Tries to press the AX element under `point` (no pointer movement).
    private func axPressAtPoint(_ point: CGPoint, epoch: Int) throws -> Bool {
        try checkCancelled(epoch)
        let systemWide = AXUIElementCreateSystemWide()
        var element: AXUIElement?
        let copyError = AXUIElementCopyElementAtPosition(systemWide, Float(point.x), Float(point.y), &element)
        guard copyError == .success, let element else { return false }
        var rawActions: CFArray?
        guard AXUIElementCopyActionNames(element, &rawActions) == .success,
              let actions = rawActions as? [String] else { return false }
        let press = kAXPressAction as String
        guard actions.contains(press) else { return false }
        return AXUIElementPerformAction(element, press as CFString) == .success
    }

    /// Restores the real pointer to `origin` only if it still sits where our
    /// synthetic event left it (otherwise the user took over and we leave it).
    /// Waits briefly for the posted event to actually land on `landmark`,
    /// because event dispatch can lag behind `post`.
    private func restorePointerIfUnmoved(to origin: CGPoint, expectedAt landmark: CGPoint) {
        var current = CGEvent(source: nil)?.location ?? .zero
        let deadline = Date().addingTimeInterval(0.1)
        while Date() < deadline,
              hypot(current.x - landmark.x, current.y - landmark.y) > 2.0,
              hypot(current.x - origin.x, current.y - origin.y) <= 0.5 {
            usleep(4_000)
            current = CGEvent(source: nil)?.location ?? .zero
        }
        guard hypot(current.x - landmark.x, current.y - landmark.y) <= 2.0 else { return }
        guard hypot(current.x - origin.x, current.y - origin.y) > 0.5 else { return }
        CGWarpMouseCursorPosition(origin)
        CGAssociateMouseAndMouseCursorPosition(1)
    }

    private func hideSystemPointer() {
        CGDisplayHideCursor(CGMainDisplayID())
    }

    private func showSystemPointer() {
        CGDisplayShowCursor(CGMainDisplayID())
    }

    /// Drags without relocating the user's real pointer: the system pointer is
    /// hidden while synthetic drag events walk the path, then warped back.
    private func postDrag(
        from: CGPoint,
        to: CGPoint,
        durationMs: Int,
        button: MouseButton,
        epoch: Int
    ) throws {
        try checkCancelled(epoch)
        let origin = CGEvent(source: nil)?.location
        hideSystemPointer()
        defer {
            if let origin { restorePointerIfUnmoved(to: origin, expectedAt: to) }
            showSystemPointer()
        }

        postMouse(button.downType, at: from, button: button, clicks: 1)
        var buttonIsDown = true
        defer {
            if buttonIsDown {
                postMouse(button.upType, at: to, button: button, clicks: 1)
            }
        }
        usleep(15_000)

        let duration = max(0.02, Double(durationMs) / 1000.0)
        let steps = max(2, min(240, Int(duration * 60.0)))
        for step in 1...steps {
            try checkCancelled(epoch)
            let t = Double(step) / Double(steps)
            let point = CGPoint(
                x: from.x + (to.x - from.x) * t,
                y: from.y + (to.y - from.y) * t
            )
            postMouse(button.dragType, at: point, button: button, clicks: 1)
            usleep(useconds_t((duration / Double(steps)) * 1_000_000.0))
        }
        postMouse(button.upType, at: to, button: button, clicks: 1)
        buttonIsDown = false
    }

    // MARK: - Keyboard

    private func postKey(keycode: CGKeyCode, flags: CGEventFlags) throws {
        guard let down = CGEvent(keyboardEventSource: source, virtualKey: keycode, keyDown: true),
              let up = CGEvent(keyboardEventSource: source, virtualKey: keycode, keyDown: false) else {
            throw ActionError.eventCreationFailed("key \(keycode)")
        }
        down.flags = flags
        up.flags = flags
        SyntheticEvent.stamp(down, marker: marker)
        SyntheticEvent.stamp(up, marker: marker)
        down.post(tap: .cghidEventTap)
        defer {
            up.post(tap: .cghidEventTap)
        }
        usleep(18_000)
    }

    private func typeText(_ text: String, epoch: Int) throws -> String {
        guard !text.isEmpty else { return "noop" }
        let utf16Count = text.utf16.count
        let hasNewline = text.contains("\n") || text.contains("\r")
        if !hasNewline && utf16Count <= 24 {
            try typeUnicode(text, epoch: epoch)
            return "cgevent_unicode"
        }
        try pasteText(text, epoch: epoch)
        return "clipboard_paste"
    }

    private func typeUnicode(_ text: String, epoch: Int) throws {
        // One Character per event: apps like Calculator only accept the first
        // character when several are packed into a single synthetic key event.
        for ch in text {
            try checkCancelled(epoch)
            let chunk = Array(String(ch).utf16)
            guard let down = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: true),
                  let up = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: false) else {
                throw ActionError.eventCreationFailed("type unicode")
            }
            chunk.withUnsafeBufferPointer { buffer in
                if let base = buffer.baseAddress {
                    down.keyboardSetUnicodeString(stringLength: chunk.count, unicodeString: base)
                    up.keyboardSetUnicodeString(stringLength: chunk.count, unicodeString: base)
                }
            }
            SyntheticEvent.stamp(down, marker: marker)
            SyntheticEvent.stamp(up, marker: marker)
            down.post(tap: .cghidEventTap)
            up.post(tap: .cghidEventTap)
            usleep(10_000)
        }
    }

    private func pasteText(_ text: String, epoch: Int) throws {
        try checkCancelled(epoch)
        let pasteboard = NSPasteboard.general
        let previous = pasteboard.string(forType: .string)
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
        usleep(30_000)
        try postKey(keycode: CGKeyCode(9), flags: .maskCommand) // Cmd+V
        usleep(180_000)
        if let previous {
            pasteboard.clearContents()
            pasteboard.setString(previous, forType: .string)
        }
    }

    // MARK: - App launch

    private func resolveAppURL(for query: String) -> URL? {
        if let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: query) { return url }
        if let path = NSWorkspace.shared.fullPath(forApplication: query) { return URL(fileURLWithPath: path) }

        // Common localized names -> bundle ids.
        let aliases: [String: String] = [
            "计算器": "com.apple.calculator", "文本编辑": "com.apple.TextEdit",
            "备忘录": "com.apple.Notes", "日历": "com.apple.iCal",
            "访达": "com.apple.finder", "终端": "com.apple.Terminal",
            "系统设置": "com.apple.systempreferences", "系统偏好设置": "com.apple.systempreferences",
            "邮件": "com.apple.mail", "信息": "com.apple.MobileSMS",
            "地图": "com.apple.Maps", "照片": "com.apple.Photos",
            "提醒事项": "com.apple.reminders", "音乐": "com.apple.Music",
            "预览": "com.apple.Preview", "活动监视器": "com.apple.ActivityMonitor",
            "磁盘工具": "com.apple.DiskUtility", "控制台": "com.apple.Console",
            "字体册": "com.apple.FontBook", "语音备忘录": "com.apple.VoiceMemos",
            "计算": "com.apple.calculator",
        ]
        if let id = aliases[query], let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: id) {
            return url
        }

        let dirs = [
            "/Applications", "/System/Applications", "/System/Applications/Utilities",
            "~/Applications", "/Applications/Utilities"
        ]
        let fm = FileManager.default
        var best: URL?
        for dir in dirs {
            let expanded = (dir as NSString).expandingTildeInPath
            guard let entries = try? fm.contentsOfDirectory(atPath: expanded) else { continue }
            for entry in entries where entry.hasSuffix(".app") {
                let candidate = URL(fileURLWithPath: expanded).appendingPathComponent(entry)
                let fileDisplay = String(entry.dropLast(4))
                var names: Set<String> = [fileDisplay]
                if let bundle = Bundle(path: candidate.path) {
                    if let info = bundle.infoDictionary {
                        if let name = info["CFBundleDisplayName"] as? String { names.insert(name) }
                        if let name = info["CFBundleName"] as? String { names.insert(name) }
                    }
                    if let local = bundle.localizedInfoDictionary {
                        if let name = local["CFBundleDisplayName"] as? String { names.insert(name) }
                        if let name = local["CFBundleName"] as? String { names.insert(name) }
                    }
                }
                for name in names {
                    if name.caseInsensitiveCompare(query) == .orderedSame {
                        return candidate
                    }
                    if name.localizedCaseInsensitiveContains(query), best == nil {
                        best = candidate
                    }
                }
            }
        }
        if let best { return best }

        // Spotlight fallback for anything outside the standard folders.
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/mdfind")
        process.arguments = ["kMDItemContentType == 'com.apple.application-bundle' && (kMDItemDisplayName == '*\(query)*'cd || kMDItemFSName == '*\(query)*'cd)"]
        let pipe = Pipe()
        process.standardOutput = pipe
        do {
            try process.run()
            process.waitUntilExit()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            if let text = String(data: data, encoding: .utf8) {
                for line in text.split(whereSeparator: \.isNewline) {
                    let path = String(line).trimmingCharacters(in: .whitespaces)
                    if path.hasSuffix(".app"), fm.fileExists(atPath: path) {
                        return URL(fileURLWithPath: path)
                    }
                }
            }
        } catch {
            // ignore
        }
        return nil
    }

    private func openApp(bundleID: String) throws {
        guard let url = resolveAppURL(for: bundleID) else {
            throw ActionError.appNotFound(bundleID)
        }
        let targetBundle = Bundle(url: url)?.bundleIdentifier
        if let targetBundle {
            // If the app is already running, activate it directly (opening again
            // may not bring its windows to the front).
            if let running = NSRunningApplication.runningApplications(withBundleIdentifier: targetBundle).first {
                running.activate(options: [.activateAllWindows])
                for _ in 0..<15 {
                    if NSWorkspace.shared.frontmostApplication?.bundleIdentifier == targetBundle { break }
                    usleep(100_000)
                }
                return
            }
        }
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.activates = true
        // Launching an app is asynchronous: do not block the RPC loop waiting for
        // slow apps (e.g. Electron apps) to finish starting.
        let semaphore = DispatchSemaphore(value: 0)
        var openError: Error?
        let launch = {
            NSWorkspace.shared.openApplication(at: url, configuration: configuration) { _, error in
                openError = error
                semaphore.signal()
            }
        }
        if Thread.isMainThread {
            launch()
        } else {
            DispatchQueue.main.async(execute: launch)
        }
        if semaphore.wait(timeout: .now() + 2.5) == .timedOut {
            // Still launching: wait briefly for it to come to the front, then accept.
            if let targetBundle {
                for _ in 0..<15 {
                    if NSWorkspace.shared.frontmostApplication?.bundleIdentifier == targetBundle { break }
                    usleep(100_000)
                }
            }
            return
        }
        if let openError {
            throw ActionError.failed("open_app failed: \(openError.localizedDescription)")
        }
        if let targetBundle {
            for _ in 0..<15 {
                if NSWorkspace.shared.frontmostApplication?.bundleIdentifier == targetBundle { break }
                usleep(100_000)
            }
        }
    }

    // MARK: - Accessibility

    private func axPress(elementID: String, epoch: Int) throws -> MethodResult {
        guard let element = axCache.element(for: elementID) else {
            throw ActionError.elementNotFound(elementID)
        }
        let error = AXUIElementPerformAction(element, kAXPressAction as CFString)
        if error == .success {
            return MethodResult("ax")
        }
        if let frame = AXTree.frame(of: element) {
            let center = frame.center
            try postClick(x: center.x, y: center.y, button: .left, clicks: 1, epoch: epoch)
            return MethodResult("cgevent", detail: "AXPress error \(error.rawValue); fell back to click")
        }
        throw ActionError.axActionFailed("AXPress error \(error.rawValue)")
    }

    private func axSetValue(elementID: String, text: String, epoch: Int) throws -> MethodResult {
        guard let element = axCache.element(for: elementID) else {
            throw ActionError.elementNotFound(elementID)
        }
        _ = AXUIElementSetAttributeValue(element, kAXFocusedAttribute as CFString, kCFBooleanTrue)
        let error = AXUIElementSetAttributeValue(element, kAXValueAttribute as CFString, text as CFString)
        if error == .success {
            return MethodResult("ax")
        }
        guard let frame = AXTree.frame(of: element) else {
            throw ActionError.axActionFailed("AXSetValue error \(error.rawValue)")
        }
        let center = frame.center
        try postClick(x: center.x, y: center.y, button: .left, clicks: 1, epoch: epoch)
        usleep(40_000)
        try postKey(keycode: CGKeyCode(0), flags: .maskCommand) // Cmd+A
        usleep(30_000)
        _ = try typeText(text, epoch: epoch)
        return MethodResult("cgevent", detail: "AXSetValue error \(error.rawValue); fell back to click+type")
    }

    // MARK: - Wait

    private func wait(ms: Int, epoch: Int) throws {
        let deadline = Date().addingTimeInterval(Double(ms) / 1000.0)
        while Date() < deadline {
            try checkCancelled(epoch)
            let remaining = deadline.timeIntervalSinceNow
            if remaining <= 0 { break }
            usleep(useconds_t(min(remaining, 0.02) * 1_000_000.0))
        }
        try checkCancelled(epoch)
    }
}
