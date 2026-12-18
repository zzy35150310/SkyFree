import Foundation

public let thunderDaemonVersion = "0.1.0"

public struct Request: Codable, Equatable, Sendable {
    public var id: JSONValue?
    public var type: String
    public var params: JSONValue?

    public init(id: JSONValue? = nil, type: String, params: JSONValue? = nil) {
        self.id = id
        self.type = type
        self.params = params
    }

    public var idString: String? {
        switch id {
        case .string(let value):
            return value
        case .number(let value):
            return String(Int64(value))
        default:
            return nil
        }
    }
}

public struct RPCError: Codable, Equatable, Sendable {
    public var code: String
    public var message: String
    public var details: JSONValue?

    public init(code: String, message: String, details: JSONValue? = nil) {
        self.code = code
        self.message = message
        self.details = details
    }
}

public struct Response: Codable, Equatable, Sendable {
    public var id: JSONValue?
    public var ok: Bool
    public var result: JSONValue?
    public var error: RPCError?

    public init(id: JSONValue? = nil, ok: Bool, result: JSONValue? = nil, error: RPCError? = nil) {
        self.id = id
        self.ok = ok
        self.result = result
        self.error = error
    }
}

public struct EventMessage: Codable, Equatable, Sendable {
    public var type: String
    public var event: String
    public var data: JSONValue?
    public var ts: Double

    public init(event: String, data: JSONValue? = nil, ts: Double = Date().timeIntervalSince1970) {
        self.type = "event"
        self.event = event
        self.data = data
        self.ts = ts
    }
}

public struct ProtocolError: Error, LocalizedError, Equatable, Sendable {
    public let code: String
    public let message: String

    public init(code: String, message: String) {
        self.code = code
        self.message = message
    }

    public var errorDescription: String? { message }
}

public enum ProtocolCodec {
    public static func decodeRequest(_ data: Data) throws -> Request {
        let request: Request
        do {
            request = try JSONDecoder().decode(Request.self, from: data)
        } catch {
            throw ProtocolError(code: "invalid_json", message: "Failed to decode request: \(error.localizedDescription)")
        }
        let type = request.type.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !type.isEmpty else {
            throw ProtocolError(code: "invalid_request", message: "Request 'type' must not be empty")
        }
        return request
    }

    public static func decodeRequest(line: String) throws -> Request {
        guard let data = line.data(using: .utf8) else {
            throw ProtocolError(code: "invalid_json", message: "Line is not valid UTF-8")
        }
        return try decodeRequest(data)
    }

    public static func encode<T: Encodable>(_ value: T) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        let data = try encoder.encode(value)
        return String(decoding: data, as: UTF8.self)
    }

    public static func encodeResponse(_ response: Response) throws -> String {
        try encode(response)
    }

    public static func encodeEvent(_ event: EventMessage) throws -> String {
        try encode(event)
    }

    public static func okResponse(id: JSONValue?, result: JSONValue? = nil) -> Response {
        Response(id: id, ok: true, result: result, error: nil)
    }

    public static func errorResponse(
        id: JSONValue?,
        code: String,
        message: String,
        details: JSONValue? = nil
    ) -> Response {
        Response(id: id, ok: false, result: nil, error: RPCError(code: code, message: message, details: details))
    }
}

/// Tracks cancellation epochs for executing actions.
/// `exec` requests carry an epoch; `cancel` advances the threshold so that
/// any in-flight or future action with `epoch < current` is aborted.
public final class EpochController: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Int

    public init(initial: Int = 0) {
        self.value = initial
    }

    public var current: Int {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    /// Cancel actions with epoch <= `epoch`, or bump the epoch by one when nil.
    @discardableResult
    public func cancel(epoch: Int? = nil) -> Int {
        lock.lock()
        defer { lock.unlock() }
        if let epoch {
            value = max(value, epoch + 1)
        } else {
            value += 1
        }
        return value
    }

    public func isCancelled(_ epoch: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return epoch < value
    }
}
