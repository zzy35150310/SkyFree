import Foundation

public enum JSONValue: Equatable, Sendable {
    case null
    case bool(Bool)
    case number(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    public init?(any: Any) {
        switch any {
        case is NSNull:
            self = .null
        case let value as Bool:
            self = .bool(value)
        case let value as NSNumber:
            self = .number(value.doubleValue)
        case let value as String:
            self = .string(value)
        case let value as [Any]:
            let converted = value.compactMap { JSONValue(any: $0) }
            self = .array(converted)
        case let value as [String: Any]:
            var object: [String: JSONValue] = [:]
            for (key, raw) in value {
                if let parsed = JSONValue(any: raw) {
                    object[key] = parsed
                }
            }
            self = .object(object)
        default:
            return nil
        }
    }

    public var anyValue: Any {
        switch self {
        case .null: return NSNull()
        case .bool(let value): return value
        case .number(let value):
            if value.rounded() == value, abs(value) < Double(Int.max) {
                return Int(value)
            }
            return value
        case .string(let value): return value
        case .array(let values): return values.map { $0.anyValue }
        case .object(let object): return object.mapValues { $0.anyValue }
        }
    }

    public var stringValue: String? {
        if case .string(let value) = self { return value }
        return nil
    }

    public var intValue: Int? {
        switch self {
        case .number(let value): return Int(value)
        case .string(let value): return Int(value)
        default: return nil
        }
    }

    public var doubleValue: Double? {
        switch self {
        case .number(let value): return value
        case .string(let value): return Double(value)
        default: return nil
        }
    }

    public var boolValue: Bool? {
        if case .bool(let value) = self { return value }
        return nil
    }

    public var arrayValue: [JSONValue]? {
        if case .array(let value) = self { return value }
        return nil
    }

    public var objectValue: [String: JSONValue]? {
        if case .object(let value) = self { return value }
        return nil
    }

    public subscript(key: String) -> JSONValue? {
        objectValue?[key]
    }

    public static func parse(jsonLine: String) -> JSONValue? {
        guard let data = jsonLine.data(using: .utf8),
              let any = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) else {
            return nil
        }
        return JSONValue(any: any)
    }
}

public struct RPCError: Equatable, Sendable {
    public let code: String
    public let message: String

    public init(code: String, message: String) {
        self.code = code
        self.message = message
    }
}

public struct RPCRequest: Equatable, Sendable {
    public let id: String?
    public let type: String
    public let params: JSONValue?

    public init(id: String? = nil, type: String, params: JSONValue? = nil) {
        self.id = id
        self.type = type
        self.params = params
    }

    /// Encodes a single JSONL line (without trailing newline) using sorted keys.
    public func encodedLine() -> String {
        var object: [String: Any] = ["type": type]
        if let id { object["id"] = id }
        if let params { object["params"] = params.anyValue }
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]),
              let line = String(data: data, encoding: .utf8) else {
            return "{\"type\":\"\(type)\"}"
        }
        return line
    }

    public static func ping(id: String? = nil) -> RPCRequest {
        RPCRequest(id: id, type: "ping")
    }

    public static func permissions(request: Bool = false, id: String? = nil) -> RPCRequest {
        RPCRequest(id: id, type: "permissions", params: .object(["request": .bool(request)]))
    }

    public static func exec(action: JSONValue, epoch: Int? = nil, id: String? = nil) -> RPCRequest {
        var params: [String: JSONValue] = ["action": action]
        if let epoch { params["epoch"] = .number(Double(epoch)) }
        return RPCRequest(id: id, type: "exec", params: .object(params))
    }

    public static func cancel(epoch: Int? = nil, id: String? = nil) -> RPCRequest {
        var params: [String: JSONValue] = [:]
        if let epoch { params["epoch"] = .number(Double(epoch)) }
        return RPCRequest(id: id, type: "cancel", params: .object(params))
    }

    public static func hotkey(op: String, id hotkeyID: String? = nil, accelerator: String? = nil, id: String? = nil) -> RPCRequest {
        var params: [String: JSONValue] = ["op": .string(op)]
        if let hotkeyID { params["id"] = .string(hotkeyID) }
        if let accelerator { params["accelerator"] = .string(accelerator) }
        return RPCRequest(id: id, type: "hotkey", params: .object(params))
    }

    public static func streamStart(fps: Double = 5, format: String = "jpeg", id: String? = nil) -> RPCRequest {
        RPCRequest(id: id, type: "stream_start", params: .object([
            "fps": .number(fps),
            "format": .string(format)
        ]))
    }

    public static func streamStop(streamID: String? = nil, id: String? = nil) -> RPCRequest {
        var params: [String: JSONValue] = [:]
        if let streamID { params["stream_id"] = .string(streamID) }
        return RPCRequest(id: id, type: "stream_stop", params: .object(params))
    }
}

public struct RPCResponse: Equatable, Sendable {
    public let id: String?
    public let ok: Bool
    public let result: JSONValue?
    public let error: RPCError?

    public init(id: String?, ok: Bool, result: JSONValue?, error: RPCError?) {
        self.id = id
        self.ok = ok
        self.result = result
        self.error = error
    }
}

public struct DaemonEvent: Equatable, Sendable {
    public let event: String
    public let data: JSONValue?
    public let ts: Double

    public init(event: String, data: JSONValue? = nil, ts: Double = 0) {
        self.event = event
        self.data = data
        self.ts = ts
    }
}

public enum IncomingMessage: Equatable, Sendable {
    case response(RPCResponse)
    case event(DaemonEvent)
}

public enum ProtocolCodec {
    public static func encodeRequest(_ request: RPCRequest) -> String {
        request.encodedLine()
    }

    public static func parseLine(_ line: String) -> IncomingMessage? {
        guard let value = JSONValue.parse(jsonLine: line),
              case .object(let object) = value else {
            return nil
        }
        if object["type"]?.stringValue == "event", let event = object["event"]?.stringValue {
            return .event(DaemonEvent(
                event: event,
                data: object["data"],
                ts: object["ts"]?.doubleValue ?? 0
            ))
        }
        guard let ok = object["ok"]?.boolValue else { return nil }
        let id: String?
        switch object["id"] {
        case .string(let value)?: id = value
        case .number(let value)?: id = String(Int(value))
        default: id = nil
        }
        var error: RPCError?
        if case .object(let errorObject)? = object["error"] {
            error = RPCError(
                code: errorObject["code"]?.stringValue ?? "unknown",
                message: errorObject["message"]?.stringValue ?? "unknown error"
            )
        }
        return .response(RPCResponse(id: id, ok: ok, result: object["result"], error: error))
    }

    public static func parsePermissions(result: JSONValue?) -> PermissionSnapshot? {
        PermissionSnapshot.parse(result)
    }
}

public enum DaemonBinaryLocator {
    public static let executableName = "thunder-agentd"

    /// Resolves the daemon binary in this order:
    /// 1. `THUNDER_AGENTD_BIN` environment variable
    /// 2. `<repo>/native/.build/debug/thunder-agentd`
    /// 3. `<repo>/native/.build/release/thunder-agentd`
    /// 4. `/usr/local/bin/thunder-agentd`
    public static func resolve(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        currentDirectory: URL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath),
        executableURL: URL? = Bundle.main.executableURL,
        isExecutable: (URL) -> Bool = { FileManager.default.isExecutableFile(atPath: $0.path) }
    ) -> URL? {
        var candidates: [URL] = []

        if let override = environment["THUNDER_AGENTD_BIN"], !override.isEmpty {
            candidates.append(URL(fileURLWithPath: (override as NSString).expandingTildeInPath))
        }

        if let resourceURL = Bundle.main.resourceURL {
            candidates.append(resourceURL.appendingPathComponent(executableName))
        }
        if let executableURL {
            let contents = executableURL.deletingLastPathComponent().deletingLastPathComponent()
            candidates.append(contents.appendingPathComponent("Resources/\(executableName)"))
        }

        var roots: [URL] = [currentDirectory]
        if let executableURL {
            roots.append(executableURL.deletingLastPathComponent())
        }
        for root in roots {
            var cursor = root.standardizedFileURL
            for _ in 0..<8 {
                candidates.append(cursor.appendingPathComponent("native/.build/debug/\(executableName)"))
                candidates.append(cursor.appendingPathComponent("native/.build/release/\(executableName)"))
                let parent = cursor.deletingLastPathComponent()
                if parent.path == cursor.path { break }
                cursor = parent
            }
        }

        candidates.append(URL(fileURLWithPath: "/usr/local/bin/\(executableName)"))

        var seen = Set<String>()
        for candidate in candidates where seen.insert(candidate.path).inserted {
            if isExecutable(candidate) { return candidate }
        }
        return nil
    }
}
