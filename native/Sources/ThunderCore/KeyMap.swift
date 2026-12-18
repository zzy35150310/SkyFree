import Foundation
import CoreGraphics

public struct Accelerator: Equatable, Sendable {
    public let key: String
    public let keycode: Int
    public let modifiers: CGEventFlags
    public let carbonModifiers: UInt32

    public init(key: String, keycode: Int, modifiers: CGEventFlags, carbonModifiers: UInt32) {
        self.key = key
        self.keycode = keycode
        self.modifiers = modifiers
        self.carbonModifiers = carbonModifiers
    }
}

public enum KeyMap {
    public static let keycodes: [String: Int] = [
        "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7,
        "c": 8, "v": 9, "b": 11, "q": 12, "w": 13, "e": 14, "r": 15,
        "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22,
        "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29,
        "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "return": 36,
        "enter": 36, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42,
        ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "period": 47, "tab": 48,
        "space": 49, "`": 50, "delete": 51, "backspace": 51, "escape": 53,
        "esc": 53, "forwarddelete": 117, "home": 115, "end": 119,
        "pageup": 116, "pagedown": 121, "left": 123, "right": 124,
        "down": 125, "up": 126, "f1": 122, "f2": 120, "f3": 99, "f4": 118,
        "f5": 96, "f6": 97, "f7": 98, "f8": 100, "f9": 101, "f10": 109,
        "f11": 103, "f12": 111
    ]

    public static func keycode(for name: String) -> Int? {
        let normalized = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return keycodes[normalized]
    }

    public static func keyName(for keycode: Int) -> String {
        if let match = keycodes.first(where: { $0.value == keycode }) {
            return match.key
        }
        return "keycode_\(keycode)"
    }

    /// Returns (CGEventFlags, Carbon modifier mask) for modifier names.
    public static func parseModifiers(_ names: [String]) -> (CGEventFlags, UInt32) {
        var flags: CGEventFlags = []
        var carbon: UInt32 = 0
        for raw in names {
            let name = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            switch name {
            case "cmd", "command", "meta", "super":
                flags.insert(.maskCommand)
                carbon |= 0x0100 // cmdKey
            case "shift":
                flags.insert(.maskShift)
                carbon |= 0x0200 // shiftKey
            case "alt", "option", "opt":
                flags.insert(.maskAlternate)
                carbon |= 0x0800 // optionKey
            case "ctrl", "control":
                flags.insert(.maskControl)
                carbon |= 0x1000 // controlKey
            case "fn":
                flags.insert(.maskSecondaryFn)
            case "capslock", "caps":
                flags.insert(.maskAlphaShift)
            default:
                break
            }
        }
        return (flags, carbon)
    }

    public static func modifiers(from names: [String]) -> CGEventFlags {
        parseModifiers(names).0
    }

    private static func normalizeAccelerator(_ input: String) -> String {
        var text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        let replacements: [(String, String)] = [
            ("⌘", "cmd+"), ("⌥", "alt+"), ("⇧", "shift+"), ("⌃", "ctrl+"),
            ("⎋", "esc+"), ("↩", "return+"), ("⇥", "tab+"), ("␣", "space+")
        ]
        for (symbol, name) in replacements {
            text = text.replacingOccurrences(of: symbol, with: name)
        }
        // Remove duplicated or dangling separators like "alt+cmd++".
        while text.contains("++") {
            text = text.replacingOccurrences(of: "++", with: "+")
        }
        while text.hasSuffix("+") {
            text.removeLast()
        }
        return text
    }

    /// Parses strings such as "alt+cmd+period", "cmd+shift+a", "⌥⌘.".
    public static func parseAccelerator(_ input: String) -> Accelerator? {
        let normalized = normalizeAccelerator(input)
        guard !normalized.isEmpty else { return nil }
        let parts = normalized.split(separator: "+").map { String($0).trimmingCharacters(in: .whitespaces) }
        guard let last = parts.last, !last.isEmpty else { return nil }
        let modifierNames = Array(parts.dropLast())
        guard let keycode = keycode(for: last) else { return nil }
        let (flags, carbon) = parseModifiers(modifierNames)
        return Accelerator(key: last.lowercased(), keycode: keycode, modifiers: flags, carbonModifiers: carbon)
    }
}
