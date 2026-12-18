import Foundation
import Carbon.HIToolbox
import CoreGraphics
import QuartzCore

public struct HotkeyInfo: Codable, Equatable, Sendable {
    public var id: String
    public var accelerator: String
    public var builtin: Bool

    public init(id: String, accelerator: String, builtin: Bool) {
        self.id = id
        self.accelerator = accelerator
        self.builtin = builtin
    }
}

public enum HotkeyError: Error, LocalizedError, Equatable, Sendable {
    case invalidAccelerator(String)
    case registrationFailed(OSStatus)
    case notFound(String)
    case alreadyExists(String)

    public var errorDescription: String? {
        switch self {
        case .invalidAccelerator(let value):
            return "Invalid accelerator '\(value)'"
        case .registrationFailed(let status):
            return "RegisterEventHotKey failed with status \(status)"
        case .notFound(let id):
            return "Hotkey '\(id)' is not registered"
        case .alreadyExists(let id):
            return "Hotkey '\(id)' is already registered"
        }
    }
}

/// Registers global hotkeys via Carbon and listens for real user input via CGEventTap.
/// All methods that touch Carbon/runloop state should be called on the main thread.
public final class HotkeyManager: @unchecked Sendable {
    public static let pauseAccelerator = "alt+cmd+period"
    public static let hardStopAccelerator = "alt+cmd+shift+esc"

    public var onEvent: ((String, JSONValue?) -> Void)?

    private struct Registration {
        let ref: EventHotKeyRef
        let id: String
        let accelerator: String
        let builtin: Bool
    }

    private var handlerRef: EventHandlerRef?
    private var registrations: [UInt32: Registration] = [:]
    private var nextCarbonID: UInt32 = 100
    private var tap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var lastEscTime: Double = 0
    private var lastTakeoverEmit: Double = 0
    private var started = false
    public private(set) var eventTapActive = false

    public init() {}

    deinit {
        stop()
    }

    public func start() {
        guard !started else { return }
        started = true
        installCarbonHandler()
        _ = try? register(id: "pause", accelerator: Self.pauseAccelerator, builtin: true)
        _ = try? register(id: "hard_stop", accelerator: Self.hardStopAccelerator, builtin: true)
        installEventTap()
    }

    public func stop() {
        for (_, registration) in registrations {
            UnregisterEventHotKey(registration.ref)
        }
        registrations.removeAll()
        if let handlerRef {
            RemoveEventHandler(handlerRef)
            self.handlerRef = nil
        }
        if let tap {
            CGEvent.tapEnable(tap: tap, enable: false)
            self.tap = nil
        }
        if let runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), runLoopSource, .commonModes)
            self.runLoopSource = nil
        }
        eventTapActive = false
        started = false
    }

    // MARK: - Carbon hotkeys

    private func installCarbonHandler() {
        guard handlerRef == nil else { return }
        var spec = EventTypeSpec(
            eventClass: OSType(kEventClassKeyboard),
            eventKind: UInt32(kEventHotKeyPressed)
        )
        let callback: EventHandlerUPP = { _, event, userData -> OSStatus in
            guard let event, let userData else { return OSStatus(eventNotHandledErr) }
            var hotKeyID = EventHotKeyID()
            let status = GetEventParameter(
                event,
                EventParamName(kEventParamDirectObject),
                EventParamType(typeEventHotKeyID),
                nil,
                MemoryLayout<EventHotKeyID>.size,
                nil,
                &hotKeyID
            )
            guard status == noErr else { return status }
            let manager = Unmanaged<HotkeyManager>.fromOpaque(userData).takeUnretainedValue()
            manager.handleCarbonHotkey(carbonID: hotKeyID.id)
            return noErr
        }
        InstallEventHandler(
            GetApplicationEventTarget(),
            callback,
            1,
            &spec,
            Unmanaged.passUnretained(self).toOpaque(),
            &handlerRef
        )
    }

    private func handleCarbonHotkey(carbonID: UInt32) {
        guard let registration = registrations[carbonID] else { return }
        let data = JSONValue.object([
            "id": .string(registration.id),
            "accelerator": .string(registration.accelerator),
            "builtin": .bool(registration.builtin)
        ])
        onEvent?("hotkey", data)
    }

    @discardableResult
    public func register(id: String, accelerator: String, builtin: Bool = false) throws -> HotkeyInfo {
        if registrations.values.contains(where: { $0.id == id }) {
            throw HotkeyError.alreadyExists(id)
        }
        guard let parsed = KeyMap.parseAccelerator(accelerator) else {
            throw HotkeyError.invalidAccelerator(accelerator)
        }
        let carbonID = nextCarbonID
        nextCarbonID += 1
        var ref: EventHotKeyRef?
        let hotKeyID = EventHotKeyID(signature: OSType(0x5448554E), id: carbonID) // "THUN"
        let status = RegisterEventHotKey(
            UInt32(parsed.keycode),
            parsed.carbonModifiers,
            hotKeyID,
            GetApplicationEventTarget(),
            0,
            &ref
        )
        guard status == noErr, let ref else {
            throw HotkeyError.registrationFailed(status)
        }
        registrations[carbonID] = Registration(
            ref: ref,
            id: id,
            accelerator: accelerator,
            builtin: builtin
        )
        return HotkeyInfo(id: id, accelerator: accelerator, builtin: builtin)
    }

    public func unregister(id: String) throws {
        guard let entry = registrations.first(where: { $0.value.id == id }) else {
            throw HotkeyError.notFound(id)
        }
        UnregisterEventHotKey(entry.value.ref)
        registrations.removeValue(forKey: entry.key)
    }

    public func list() -> [HotkeyInfo] {
        registrations.values
            .map { HotkeyInfo(id: $0.id, accelerator: $0.accelerator, builtin: $0.builtin) }
            .sorted { $0.id < $1.id }
    }

    // MARK: - Event tap

    public func installEventTap() {
        if tap != nil { return }
        let eventTypes: [CGEventType] = [
            .keyDown,
            .mouseMoved,
            .leftMouseDown,
            .rightMouseDown,
            .otherMouseDown,
            .leftMouseDragged,
            .rightMouseDragged,
            .otherMouseDragged,
            .scrollWheel
        ]
        var mask: CGEventMask = 0
        for type in eventTypes {
            mask |= CGEventMask(1) << CGEventMask(type.rawValue)
        }

        let callback: CGEventTapCallBack = { _, type, event, refcon in
            guard let refcon else {
                return Unmanaged.passUnretained(event)
            }
            let manager = Unmanaged<HotkeyManager>.fromOpaque(refcon).takeUnretainedValue()
            if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                manager.reenableTap()
                return Unmanaged.passUnretained(event)
            }
            manager.handleTapEvent(type: type, event: event)
            return Unmanaged.passUnretained(event)
        }

        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: mask,
            callback: callback,
            userInfo: Unmanaged.passUnretained(self).toOpaque()
        ) else {
            eventTapActive = false
            return
        }
        self.tap = tap
        if let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0) {
            runLoopSource = source
            CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        }
        CGEvent.tapEnable(tap: tap, enable: true)
        eventTapActive = true
    }

    public func reinstallEventTap() {
        if tap != nil {
            CGEvent.tapEnable(tap: tap!, enable: false)
            if let runLoopSource {
                CFRunLoopRemoveSource(CFRunLoopGetMain(), runLoopSource, .commonModes)
            }
            self.tap = nil
            self.runLoopSource = nil
        }
        eventTapActive = false
        installEventTap()
    }

    private func reenableTap() {
        if let tap {
            CGEvent.tapEnable(tap: tap, enable: true)
        }
    }

    private func handleTapEvent(type: CGEventType, event: CGEvent) {
        // Ignore events synthesized by our own ActionExecutor.
        if SyntheticEvent.isSynthetic(event, marker: SyntheticEvent.marker) {
            return
        }

        switch type {
        case .keyDown:
            let keycode = event.getIntegerValueField(.keyboardEventKeycode)
            if keycode == 53 { // Escape
                let now = CACurrentMediaTime()
                if now - lastEscTime <= 0.45 {
                    lastEscTime = 0
                    let location = event.location
                    emitUserTakeover(source: "esc_double", location: location)
                } else {
                    lastEscTime = now
                }
            }
        case .mouseMoved, .leftMouseDragged, .rightMouseDragged, .otherMouseDragged,
             .leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel:
            let now = CACurrentMediaTime()
            if now - lastTakeoverEmit >= 0.5 {
                lastTakeoverEmit = now
                emitUserTakeover(source: "mouse", location: event.location)
            }
        default:
            break
        }
    }

    private func emitUserTakeover(source: String, location: CGPoint) {
        let data = JSONValue.object([
            "source": .string(source),
            "x": .number(Double(location.x)),
            "y": .number(Double(location.y))
        ])
        onEvent?("user_takeover", data)
    }
}
