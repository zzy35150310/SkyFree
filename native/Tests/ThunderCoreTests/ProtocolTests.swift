import XCTest
@testable import ThunderCore

final class ProtocolTests: XCTestCase {
    func testDecodePingRequest() throws {
        let request = try ProtocolCodec.decodeRequest(line: #"{"id":"req-1","type":"ping"}"#)
        XCTAssertEqual(request.id, .string("req-1"))
        XCTAssertEqual(request.idString, "req-1")
        XCTAssertEqual(request.type, "ping")
        XCTAssertNil(request.params)
    }

    func testDecodeRequestWithNumericIdAndParams() throws {
        let line = #"{"id":42,"type":"capture","params":{"display":1,"format":"png"}}"#
        let request = try ProtocolCodec.decodeRequest(line: line)
        XCTAssertEqual(request.idString, "42")
        XCTAssertEqual(request.type, "capture")
        XCTAssertEqual(request.params?["display"]?.intValue, 1)
        XCTAssertEqual(request.params?["format"]?.stringValue, "png")
    }

    func testDecodeRequestRejectsInvalidJSON() {
        XCTAssertThrowsError(try ProtocolCodec.decodeRequest(line: "{not json")) { error in
            let protocolError = error as? ProtocolError
            XCTAssertEqual(protocolError?.code, "invalid_json")
        }
    }

    func testDecodeRequestRejectsEmptyType() {
        XCTAssertThrowsError(try ProtocolCodec.decodeRequest(line: #"{"id":"1","type":"  "}"#)) { error in
            let protocolError = error as? ProtocolError
            XCTAssertEqual(protocolError?.code, "invalid_request")
        }
    }

    func testEncodeOkResponseRoundTrip() throws {
        let response = ProtocolCodec.okResponse(
            id: .string("abc"),
            result: .object(["pong": .bool(true)])
        )
        let line = try ProtocolCodec.encodeResponse(response)
        XCTAssertFalse(line.contains("\n"))
        let decoded = try JSONDecoder().decode(Response.self, from: Data(line.utf8))
        XCTAssertEqual(decoded.id, .string("abc"))
        XCTAssertTrue(decoded.ok)
        XCTAssertEqual(decoded.result?["pong"], .bool(true))
        XCTAssertNil(decoded.error)
    }

    func testEncodeErrorResponse() throws {
        let response = ProtocolCodec.errorResponse(
            id: .number(7),
            code: "permission_denied",
            message: "Accessibility permission is not granted",
            details: .object(["permission": .string("accessibility")])
        )
        let line = try ProtocolCodec.encodeResponse(response)
        let decoded = try JSONDecoder().decode(Response.self, from: Data(line.utf8))
        XCTAssertEqual(decoded.id, .number(7))
        XCTAssertFalse(decoded.ok)
        XCTAssertEqual(decoded.error?.code, "permission_denied")
        XCTAssertEqual(decoded.error?.details?["permission"]?.stringValue, "accessibility")
    }

    func testEncodeEvent() throws {
        let event = EventMessage(
            event: "user_takeover",
            data: .object(["source": .string("esc_double")]),
            ts: 123.5
        )
        let line = try ProtocolCodec.encodeEvent(event)
        let decoded = try JSONDecoder().decode(EventMessage.self, from: Data(line.utf8))
        XCTAssertEqual(decoded.type, "event")
        XCTAssertEqual(decoded.event, "user_takeover")
        XCTAssertEqual(decoded.data?["source"]?.stringValue, "esc_double")
        XCTAssertEqual(decoded.ts, 123.5)
    }

    func testEncodeDoesNotEscapeSlashes() throws {
        let response = ProtocolCodec.okResponse(
            id: .string("p"),
            result: .object(["path": .string("/Users/demo/shot.png")])
        )
        let line = try ProtocolCodec.encodeResponse(response)
        XCTAssertTrue(line.contains("/Users/demo/shot.png"))
    }

    func testJSONValueDistinguishesBoolAndNumber() throws {
        let value = try JSONDecoder().decode(JSONValue.self, from: Data(#"{"flag":true,"count":3,"ratio":1.5}"#.utf8))
        XCTAssertEqual(value["flag"], .bool(true))
        XCTAssertEqual(value["count"], .number(3))
        XCTAssertEqual(value["ratio"], .number(1.5))
        XCTAssertEqual(value["count"]?.intValue, 3)
    }

    func testPermissionSnapshotEncodesSnakeCase() throws {
        let snapshot = PermissionSnapshot(
            accessibility: .granted,
            screenRecording: .denied,
            microphone: .notDetermined,
            inputMonitoring: .denied,
            postEvents: .granted
        )
        let data = try JSONEncoder().encode(snapshot)
        let json = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        XCTAssertEqual(json?["accessibility"] as? String, "granted")
        XCTAssertEqual(json?["screen_recording"] as? String, "denied")
        XCTAssertEqual(json?["microphone"] as? String, "not_determined")
        XCTAssertEqual(json?["input_monitoring"] as? String, "denied")
        XCTAssertEqual(json?["post_events"] as? String, "granted")
    }

    func testEpochControllerCancellation() {
        let controller = EpochController()
        XCTAssertFalse(controller.isCancelled(0))
        XCTAssertEqual(controller.cancel(epoch: 2), 3)
        XCTAssertTrue(controller.isCancelled(2))
        XCTAssertTrue(controller.isCancelled(0))
        XCTAssertFalse(controller.isCancelled(3))
        XCTAssertEqual(controller.cancel(), 4)
        XCTAssertTrue(controller.isCancelled(3))
        XCTAssertFalse(controller.isCancelled(4))
    }
}
