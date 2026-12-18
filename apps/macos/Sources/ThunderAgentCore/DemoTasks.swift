import Foundation

/// Built-in action sequences sent through `exec` to the daemon.
public enum DemoTasks {
    public static let demoSummary = "打开计算器并计算 12 * 34"

    /// Opens Calculator, clears it, types the expression and presses `=`.
    public static func calculatorActions(expression: String, appName: String = "com.apple.calculator") -> [JSONValue] {
        [
            .object(["type": .string("open_app"), "bundle_id": .string(appName)]),
            .object(["type": .string("wait"), "ms": .number(1200)]),
            .object(["type": .string("key"), "key": .string("escape")]),
            .object(["type": .string("wait"), "ms": .number(150)]),
            .object(["type": .string("type"), "text": .string(expression)]),
            .object(["type": .string("wait"), "ms": .number(150)]),
            .object(["type": .string("key"), "key": .string("=")]),
            .object(["type": .string("wait"), "ms": .number(250)])
        ]
    }

    public static let demoActions: [JSONValue] = calculatorActions(expression: "12*34")
    public static let scriptActions: [JSONValue] = calculatorActions(expression: "56*78")
    public static let scriptSummary = "脚本任务：打开计算器并计算 56 * 78"

    public static func describe(_ action: JSONValue) -> String {
        guard case .object(let object) = action else { return "unknown" }
        let type = object["type"]?.stringValue ?? "unknown"
        switch type {
        case "open_app":
            return "open_app \(object["bundle_id"]?.stringValue ?? "")"
        case "wait":
            return "wait \(object["ms"]?.intValue ?? 0)ms"
        case "type":
            return "type \"\(object["text"]?.stringValue ?? "")\""
        case "key":
            if let key = object["key"]?.stringValue { return "key \(key)" }
            return "keycode \(object["keycode"]?.intValue ?? 0)"
        default:
            return type
        }
    }
}
