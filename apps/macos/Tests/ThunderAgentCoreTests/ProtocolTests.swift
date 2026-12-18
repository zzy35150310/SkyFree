import XCTest
@testable import ThunderAgentCore

final class ProtocolTests: XCTestCase {
    func testPingRequestEncodesJSONLine() throws {
        let line = ProtocolCodec.encodeRequest(.ping(id: "req-1"))
        XCTAssertFalse(line.contains("\n"))
        let value = try XCTUnwrap(JSONValue.parse(jsonLine: line))
        XCTAssertEqual(value["id"]?.stringValue, "req-1")
        XCTAssertEqual(value["type"]?.stringValue, "ping")
    }

    func testExecRequestEncodesActionAndEpoch() throws {
        let action: JSONValue = .object([
            "type": .string("type"),
            "text": .string("12*34")
        ])
        let line = ProtocolCodec.encodeRequest(.exec(action: action, epoch: 3, id: "req-2"))
        let value = try XCTUnwrap(JSONValue.parse(jsonLine: line))
        XCTAssertEqual(value["id"]?.stringValue, "req-2")
        XCTAssertEqual(value["type"]?.stringValue, "exec")
        XCTAssertEqual(value["params"]?["epoch"]?.intValue, 3)
        XCTAssertEqual(value["params"]?["action"]?["type"]?.stringValue, "type")
        XCTAssertEqual(value["params"]?["action"]?["text"]?.stringValue, "12*34")
    }

    func testPermissionsRequestEncoding() throws {
        let line = ProtocolCodec.encodeRequest(.permissions(request: true, id: "p1"))
        let value = try XCTUnwrap(JSONValue.parse(jsonLine: line))
        XCTAssertEqual(value["type"]?.stringValue, "permissions")
        XCTAssertEqual(value["params"]?["request"]?.boolValue, true)
    }

    func testHotkeyAndStreamRequestsEncode() throws {
        let hotkey = ProtocolCodec.encodeRequest(.hotkey(op: "register", id: "pause", accelerator: "alt+cmd+period", id: "h1"))
        let hotkeyValue = try XCTUnwrap(JSONValue.parse(jsonLine: hotkey))
        XCTAssertEqual(hotkeyValue["type"]?.stringValue, "hotkey")
        XCTAssertEqual(hotkeyValue["params"]?["op"]?.stringValue, "register")
        XCTAssertEqual(hotkeyValue["params"]?["accelerator"]?.stringValue, "alt+cmd+period")

        let stream = ProtocolCodec.encodeRequest(.streamStart(fps: 5, format: "jpeg", id: "s1"))
        let streamValue = try XCTUnwrap(JSONValue.parse(jsonLine: stream))
        XCTAssertEqual(streamValue["type"]?.stringValue, "stream_start")
        XCTAssertEqual(streamValue["params"]?["fps"]?.doubleValue, 5)
    }

    func testResponseParsingOk() throws {
        let line = #"{"id":"req-1","ok":true,"result":{"pong":true,"version":"0.1.0","pid":42}}"#
        let message = try XCTUnwrap(ProtocolCodec.parseLine(line))
        guard case .response(let response) = message else {
            return XCTFail("expected response")
        }
        XCTAssertEqual(response.id, "req-1")
        XCTAssertTrue(response.ok)
        XCTAssertEqual(response.result?["pong"]?.boolValue, true)
        XCTAssertEqual(response.result?["version"]?.stringValue, "0.1.0")
        XCTAssertNil(response.error)
    }

    func testResponseParsingError() throws {
        let line = #"{"id":"req-9","ok":false,"error":{"code":"invalid_request","message":"Missing field 'type'"}}"#
        let message = try XCTUnwrap(ProtocolCodec.parseLine(line))
        guard case .response(let response) = message else {
            return XCTFail("expected response")
        }
        XCTAssertFalse(response.ok)
        XCTAssertEqual(response.error?.code, "invalid_request")
        XCTAssertEqual(response.error?.message, "Missing field 'type'")
    }

    func testEventParsing() throws {
        let line = #"{"type":"event","event":"permission_changed","data":{"permissions":{"accessibility":"granted"}},"ts":123.5}"#
        let message = try XCTUnwrap(ProtocolCodec.parseLine(line))
        guard case .event(let event) = message else {
            return XCTFail("expected event")
        }
        XCTAssertEqual(event.event, "permission_changed")
        XCTAssertEqual(event.ts, 123.5)
        XCTAssertEqual(event.data?["permissions"]?["accessibility"]?.stringValue, "granted")
    }

    func testInvalidLinesReturnNil() {
        XCTAssertNil(ProtocolCodec.parseLine("not json"))
        XCTAssertNil(ProtocolCodec.parseLine(#"{"hello":"world"}"#))
    }

    func testPermissionSnapshotParsing() throws {
        let result: JSONValue = .object([
            "accessibility": .string("granted"),
            "screen_recording": .string("denied"),
            "microphone": .string("not_determined"),
            "input_monitoring": .string("restricted"),
            "post_events": .string("granted")
        ])
        let snapshot = try XCTUnwrap(ProtocolCodec.parsePermissions(result: result))
        XCTAssertEqual(snapshot.accessibility, .granted)
        XCTAssertEqual(snapshot.screenRecording, .denied)
        XCTAssertEqual(snapshot.microphone, .notDetermined)
        XCTAssertEqual(snapshot.inputMonitoring, .restricted)
        XCTAssertEqual(snapshot.postEvents, .granted)
        XCTAssertEqual(snapshot[.accessibility], .granted)
        XCTAssertEqual(snapshot[.screenRecording], .denied)
        XCTAssertEqual(snapshot[.microphone], .notDetermined)
    }

    func testPermissionSnapshotParsingMissingFields() throws {
        let snapshot = try XCTUnwrap(ProtocolCodec.parsePermissions(result: .object(["accessibility": .string("granted")])))
        XCTAssertEqual(snapshot.accessibility, .granted)
        XCTAssertEqual(snapshot.screenRecording, .unknown)
        XCTAssertEqual(snapshot.microphone, .unknown)
        XCTAssertNil(ProtocolCodec.parsePermissions(result: .string("nope")))
        XCTAssertNil(ProtocolCodec.parsePermissions(result: nil))
    }

    func testDaemonBinaryLocatorOrder() {
        let envPath = URL(fileURLWithPath: "/custom/bin/thunder-agentd")
        let repo = URL(fileURLWithPath: "/repo")
        let debug = URL(fileURLWithPath: "/repo/native/.build/debug/thunder-agentd")
        let release = URL(fileURLWithPath: "/repo/native/.build/release/thunder-agentd")
        let local = URL(fileURLWithPath: "/usr/local/bin/thunder-agentd")

        let resolvedEnv = DaemonBinaryLocator.resolve(
            environment: ["THUNDER_AGENTD_BIN": envPath.path],
            currentDirectory: repo,
            executableURL: nil,
            isExecutable: { _ in true }
        )
        XCTAssertEqual(resolvedEnv, envPath)

        let resolvedDebug = DaemonBinaryLocator.resolve(
            environment: [:],
            currentDirectory: repo,
            executableURL: nil,
            isExecutable: { $0 == debug || $0 == release || $0 == local }
        )
        XCTAssertEqual(resolvedDebug, debug)

        let resolvedRelease = DaemonBinaryLocator.resolve(
            environment: [:],
            currentDirectory: repo,
            executableURL: nil,
            isExecutable: { $0 == release || $0 == local }
        )
        XCTAssertEqual(resolvedRelease, release)

        let resolvedLocal = DaemonBinaryLocator.resolve(
            environment: [:],
            currentDirectory: repo,
            executableURL: nil,
            isExecutable: { $0 == local }
        )
        XCTAssertEqual(resolvedLocal, local)

        let resolvedNone = DaemonBinaryLocator.resolve(
            environment: [:],
            currentDirectory: repo,
            executableURL: nil,
            isExecutable: { _ in false }
        )
        XCTAssertNil(resolvedNone)
    }
}
