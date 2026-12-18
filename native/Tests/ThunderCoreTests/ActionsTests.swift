import XCTest
@testable import ThunderCore

final class ActionsTests: XCTestCase {
    private func parse(_ json: String) throws -> Action {
        let value = try JSONDecoder().decode(JSONValue.self, from: Data(json.utf8))
        return try Action.parse(value)
    }

    func testParseClickVariants() throws {
        XCTAssertEqual(
            try parse(#"{"type":"click","x":10,"y":20}"#),
            .click(x: 10, y: 20, button: .left, clicks: 1)
        )
        XCTAssertEqual(
            try parse(#"{"type":"double_click","x":10.5,"y":20.5}"#),
            .click(x: 10.5, y: 20.5, button: .left, clicks: 2)
        )
        XCTAssertEqual(
            try parse(#"{"type":"right_click","x":1,"y":2}"#),
            .click(x: 1, y: 2, button: .right, clicks: 1)
        )
        XCTAssertEqual(
            try parse(#"{"type":"click","x":1,"y":2,"button":"middle"}"#),
            .click(x: 1, y: 2, button: .middle, clicks: 1)
        )
    }

    func testParseDragBothForms() throws {
        let expected = Action.drag(
            fromX: 1, fromY: 2, toX: 3, toY: 4, durationMs: 300, button: .left
        )
        XCTAssertEqual(
            try parse(#"{"type":"drag","from_x":1,"from_y":2,"to_x":3,"to_y":4}"#),
            expected
        )
        XCTAssertEqual(
            try parse(#"{"type":"drag","start":{"x":1,"y":2},"end":{"x":3,"y":4}}"#),
            expected
        )
        XCTAssertEqual(
            try parse(#"{"type":"drag","x":1,"y":2,"to_x":3,"to_y":4,"duration_ms":500}"#),
            .drag(fromX: 1, fromY: 2, toX: 3, toY: 4, durationMs: 500, button: .left)
        )
    }

    func testParseTypeAndWait() throws {
        XCTAssertEqual(try parse(#"{"type":"type","text":"你好 world"}"#), .type(text: "你好 world"))
        XCTAssertEqual(try parse(#"{"type":"wait","ms":250}"#), .wait(ms: 250))
        XCTAssertEqual(try parse(#"{"type":"wait"}"#), .wait(ms: 100))
    }

    func testParseKeyAndHotkey() throws {
        XCTAssertEqual(
            try parse(#"{"type":"key","keycode":36,"modifiers":["cmd","shift"]}"#),
            .key(keycode: 36, modifiers: ["cmd", "shift"])
        )
        XCTAssertEqual(
            try parse(#"{"type":"key","key":"escape"}"#),
            .key(keycode: 53, modifiers: [])
        )
        XCTAssertEqual(
            try parse(#"{"type":"hotkey","accelerator":"cmd+shift+a"}"#),
            .hotkey(keycode: 0, modifiers: ["cmd", "shift"])
        )
        XCTAssertEqual(
            try parse(#"{"type":"hotkey","key":"space","modifiers":["alt"]}"#),
            .hotkey(keycode: 49, modifiers: ["alt"])
        )
    }

    func testParseScrollOpenAppAndAX() throws {
        XCTAssertEqual(
            try parse(#"{"type":"scroll","dx":10,"dy":-40}"#),
            .scroll(dx: 10, dy: -40, x: nil, y: nil)
        )
        XCTAssertEqual(
            try parse(#"{"type":"scroll","dx":0,"dy":120,"x":5,"y":6}"#),
            .scroll(dx: 0, dy: 120, x: 5, y: 6)
        )
        XCTAssertEqual(
            try parse(#"{"type":"open_app","bundle_id":"com.apple.Safari"}"#),
            .openApp(bundleID: "com.apple.Safari")
        )
        XCTAssertEqual(
            try parse(#"{"type":"ax_press","element_id":"e12"}"#),
            .axPress(elementID: "e12")
        )
        XCTAssertEqual(
            try parse(#"{"type":"ax_set_value","element_id":"e3","text":"hello"}"#),
            .axSetValue(elementID: "e3", text: "hello")
        )
    }

    func testParseErrors() {
        XCTAssertThrowsError(try parse(#"{"type":"click","x":1}"#)) { error in
            XCTAssertEqual(error as? ActionParseError, .missingField("y"))
        }
        XCTAssertThrowsError(try parse(#"{"type":"unknown_action"}"#)) { error in
            XCTAssertEqual(error as? ActionParseError, .unsupportedAction("unknown_action"))
        }
        XCTAssertThrowsError(try parse(#"[]"#)) { error in
            XCTAssertEqual(error as? ActionParseError, .notAnObject)
        }
        XCTAssertThrowsError(try parse(#"{"type":"open_app"}"#)) { error in
            XCTAssertEqual(error as? ActionParseError, .missingField("bundle_id"))
        }
        XCTAssertThrowsError(try parse(#"{"type":"hotkey","accelerator":"cmd+notakey"}"#)) { error in
            guard case .invalidValue = error as? ActionParseError else {
                return XCTFail("expected invalidValue, got \(error)")
            }
        }
    }

    func testActionNames() {
        XCTAssertEqual(Action.click(x: 0, y: 0, button: .left, clicks: 1).name, "click")
        XCTAssertEqual(Action.click(x: 0, y: 0, button: .left, clicks: 2).name, "double_click")
        XCTAssertEqual(Action.click(x: 0, y: 0, button: .right, clicks: 1).name, "right_click")
        XCTAssertEqual(Action.wait(ms: 1).name, "wait")
    }

    func testKeyMapAcceleratorParsing() {
        let parsed = KeyMap.parseAccelerator("alt+cmd+period")
        XCTAssertEqual(parsed?.keycode, 47)
        XCTAssertEqual(parsed?.key, "period")
        XCTAssertEqual(parsed?.modifiers.contains(.maskAlternate), true)
        XCTAssertEqual(parsed?.modifiers.contains(.maskCommand), true)
        XCTAssertEqual(parsed?.carbonModifiers, 0x0800 | 0x0100)

        let symbol = KeyMap.parseAccelerator("⌥⌘.")
        XCTAssertEqual(symbol?.keycode, 47)
        XCTAssertEqual(symbol?.modifiers.contains(.maskAlternate), true)
        XCTAssertEqual(symbol?.modifiers.contains(.maskCommand), true)

        let hardStop = KeyMap.parseAccelerator("alt+cmd+shift+esc")
        XCTAssertEqual(hardStop?.keycode, 53)
        XCTAssertEqual(hardStop?.carbonModifiers, 0x0800 | 0x0100 | 0x0200)

        XCTAssertNil(KeyMap.parseAccelerator("cmd+doesnotexist"))
        XCTAssertNil(KeyMap.parseAccelerator(""))
    }

    func testModifierFlags() {
        let flags = KeyMap.modifiers(from: ["cmd", "shift", "alt", "ctrl"])
        XCTAssertTrue(flags.contains(.maskCommand))
        XCTAssertTrue(flags.contains(.maskShift))
        XCTAssertTrue(flags.contains(.maskAlternate))
        XCTAssertTrue(flags.contains(.maskControl))
        XCTAssertEqual(KeyMap.modifiers(from: ["nope"]), [])
    }

    func testExecutorHonorsEpochCancellation() {
        let controller = EpochController()
        let executor = ActionExecutor(epochController: controller)
        controller.cancel(epoch: 0)
        XCTAssertThrowsError(try executor.execute(.wait(ms: 10), epoch: 0)) { error in
            XCTAssertEqual(error as? ActionError, .cancelled)
            XCTAssertEqual((error as? ActionError)?.code, "cancelled")
        }
    }

    func testExecutorWaitNoopDoesNotRequirePermissions() throws {
        let controller = EpochController()
        let executor = ActionExecutor(epochController: controller)
        let outcome = try executor.execute(.wait(ms: 0), epoch: 5)
        XCTAssertEqual(outcome.action, "wait")
        XCTAssertEqual(outcome.method, "noop")
        XCTAssertGreaterThanOrEqual(outcome.elapsedMs, 0)
    }

    func testExecutorMissingAXElementFailsGracefully() {
        let executor = ActionExecutor(epochController: EpochController())
        XCTAssertThrowsError(try executor.execute(.axPress(elementID: "e999"))) { error in
            XCTAssertEqual(error as? ActionError, .elementNotFound("e999"))
            XCTAssertEqual((error as? ActionError)?.code, "not_found")
        }
    }

    func testSyntheticMarkerConstant() {
        XCTAssertEqual(SyntheticEvent.marker, 0x5448_554E)
    }
}
