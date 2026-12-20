import XCTest
@testable import ThunderCore

final class OverlayTests: XCTestCase {
    func testParseBoxWithAliases() throws {
        let value: JSONValue = .object([
            "kind": .string("box"),
            "x": .number(10),
            "y": .number(20),
            "w": .number(120),
            "h": .number(80),
            "label": .string("Click here")
        ])
        let annotation = try OverlayAnnotation.parse(value)
        XCTAssertEqual(annotation.kind, .box)
        XCTAssertEqual(annotation.x, 10)
        XCTAssertEqual(annotation.y, 20)
        XCTAssertEqual(annotation.width, 120)
        XCTAssertEqual(annotation.height, 80)
        XCTAssertEqual(annotation.label, "Click here")
    }

    func testParseArrowLabelDot() throws {
        let arrow = try OverlayAnnotation.parse(.object([
            "kind": .string("arrow"),
            "from_x": .number(1),
            "from_y": .number(2),
            "to_x": .number(3),
            "to_y": .number(4)
        ]))
        XCTAssertEqual(arrow.kind, .arrow)
        XCTAssertEqual(arrow.fromX, 1)
        XCTAssertEqual(arrow.toY, 4)

        let label = try OverlayAnnotation.parse(.object([
            "kind": .string("label"),
            "x": .number(5),
            "y": .number(6),
            "text": .string("Hello")
        ]))
        XCTAssertEqual(label.kind, .label)
        XCTAssertEqual(label.text, "Hello")

        let dot = try OverlayAnnotation.parse(.object([
            "kind": .string("dot"),
            "x": .number(7),
            "y": .number(8),
            "radius": .number(12)
        ]))
        XCTAssertEqual(dot.kind, .dot)
        XCTAssertEqual(dot.radius, 12)
    }

    func testParseRejectsInvalidAnnotations() {
        XCTAssertThrowsError(try OverlayAnnotation.parse(.object(["kind": .string("circle")]))) { error in
            XCTAssertEqual((error as? OverlayError), .invalidAnnotation("annotation 'kind' must be one of box, arrow, label, dot, cursor"))
        }
        XCTAssertThrowsError(try OverlayAnnotation.parse(.object([
            "kind": .string("box"), "x": .number(0), "y": .number(0), "width": .number(0), "height": .number(10)
        ])))
        XCTAssertThrowsError(try OverlayAnnotation.parse(.object([
            "kind": .string("label"), "x": .number(0), "y": .number(0)
        ])))
        XCTAssertThrowsError(try OverlayAnnotation.parse(.object([
            "kind": .string("arrow"), "from_x": .number(0), "from_y": .number(0), "to_x": .number(1)
        ])))
        XCTAssertThrowsError(try OverlayAnnotation.parse(.object([
            "kind": .string("dot"), "x": .number(0), "y": .number(0), "radius": .number(-1)
        ])))
    }

    func testParseListRequiresArray() {
        XCTAssertThrowsError(try OverlayAnnotation.parseList(.object([:])))
        let list = try? OverlayAnnotation.parseList(.array([
            .object(["kind": .string("dot"), "x": .number(1), "y": .number(2)])
        ]))
        XCTAssertEqual(list?.count, 1)
    }

    func testAnnotationCodableRoundTrip() throws {
        let annotations: [OverlayAnnotation] = [
            OverlayAnnotation(kind: .box, x: 10, y: 20, width: 100, height: 50, label: "box", color: "#00FF00", screen: 1),
            OverlayAnnotation(kind: .arrow, fromX: 0, fromY: 0, toX: 50, toY: 60, lineWidth: 3),
            OverlayAnnotation(kind: .label, x: 5, y: 6, text: "hi", fontSize: 18),
            OverlayAnnotation(kind: .dot, x: 7, y: 8, radius: 4, label: "dot")
        ]
        let data = try JSONEncoder().encode(annotations)
        let decoded = try JSONDecoder().decode([OverlayAnnotation].self, from: data)
        XCTAssertEqual(decoded, annotations)

        let json = try JSONSerialization.jsonObject(with: data) as? [[String: Any]]
        XCTAssertEqual(json?[0]["from_x"] == nil, true)
        XCTAssertEqual(json?[1]["from_x"] as? Double, 0)
        XCTAssertEqual(json?[0]["screen"] as? Int, 1)
    }

    func testDecodeFromProtocolJSON() throws {
        let line = #"{"id":"o1","type":"overlay_show","params":{"annotations":[{"kind":"box","x":1,"y":2,"width":3,"height":4},{"kind":"arrow","fromX":0,"fromY":0,"toX":5,"toY":5}],"duration_ms":3000}}"#
        let request = try ProtocolCodec.decodeRequest(line: line)
        let annotations = try OverlayAnnotation.parseList(request.params?["annotations"] ?? .null)
        XCTAssertEqual(annotations.count, 2)
        XCTAssertEqual(annotations[1].toX, 5)
        XCTAssertEqual(request.params?["duration_ms"]?.intValue, 3000)
    }

    func testGeometryFlipsTopLeftToAppKit() {
        let primaryHeight: CGFloat = 1000
        let screenFrame = CGRect(x: 0, y: 0, width: 1440, height: 1000)
        let point = OverlayGeometry.appKitPoint(
            globalX: 100, globalY: 200,
            primaryHeight: primaryHeight, screenFrame: screenFrame
        )
        XCTAssertEqual(point.x, 100)
        XCTAssertEqual(point.y, 800)

        let secondary = CGRect(x: -1280, y: 0, width: 1280, height: 1000)
        let secondaryPoint = OverlayGeometry.appKitPoint(
            globalX: -1200, globalY: 100,
            primaryHeight: primaryHeight, screenFrame: secondary
        )
        XCTAssertEqual(secondaryPoint.x, 80)
        XCTAssertEqual(secondaryPoint.y, 900)
    }

    func testColorParsing() {
        let hex = OverlayColor.parse("#ff0000")
        XCTAssertEqual(hex.redComponent, 1.0, accuracy: 0.01)
        XCTAssertEqual(hex.greenComponent, 0.0, accuracy: 0.01)
        let named = OverlayColor.parse("cyan")
        XCTAssertGreaterThan(named.blueComponent, 0.8)
        let fallback = OverlayColor.parse("not-a-color")
        XCTAssertEqual(fallback.redComponent, 1.0, accuracy: 0.01)
    }

    func testCursorAnnotationParse() throws {
        let value = JSONValue.object([
            "kind": .string("cursor"),
            "x": .number(100),
            "y": .number(200),
            "label": .string("SkyFree"),
            "color": .string("cyan")
        ])
        let annotation = try OverlayAnnotation.parse(value)
        XCTAssertEqual(annotation.kind, .cursor)
        XCTAssertEqual(annotation.x, 100)
        XCTAssertEqual(annotation.y, 200)
        XCTAssertEqual(annotation.label, "SkyFree")
        XCTAssertEqual(annotation.color, "cyan")
    }

    func testDoubaoCursorAnchorsAtTip() {
        let tip = CGPoint(x: 100, y: 100)
        let path = DoubaoCursorShape.path(tip: tip)
        let box = path.boundingBoxOfPath
        // 36pt tall pointer, hotspot at the rounded top-left tip:
        // extends ~1pt left/up of the tip and ~35pt right/down.
        XCTAssertEqual(box.minX, tip.x - 1.2, accuracy: 1.0)
        XCTAssertEqual(box.maxX, tip.x + 34.7, accuracy: 1.2)
        XCTAssertEqual(box.minY, tip.y - 34.9, accuracy: 1.2)
        XCTAssertEqual(box.maxY, tip.y + 1.2, accuracy: 1.0)
        XCTAssertGreaterThan(box.height, 34.0)
    }

    func testDoubaoCursorTopLeftShapeAndHitTest() {
        let tip = CGPoint(x: 100, y: 100)
        let box = DoubaoCursorShape.pathTopLeft(tip: tip).boundingBoxOfPath
        // Top-left (y down) space: pointer extends right and DOWN from the tip.
        XCTAssertEqual(box.minX, tip.x - 1.2, accuracy: 1.0)
        XCTAssertEqual(box.maxX, tip.x + 34.7, accuracy: 1.2)
        XCTAssertEqual(box.minY, tip.y - 1.2, accuracy: 1.0)
        XCTAssertEqual(box.maxY, tip.y + 34.9, accuracy: 1.2)

        // Body and the 12pt grab margin around the tip are grabbable.
        XCTAssertTrue(DoubaoCursorShape.hitTest(tip: tip, point: CGPoint(x: 117, y: 118)))
        XCTAssertTrue(DoubaoCursorShape.hitTest(tip: tip, point: CGPoint(x: 95, y: 97)))
        // Far-away desktop points are not.
        XCTAssertFalse(DoubaoCursorShape.hitTest(tip: tip, point: CGPoint(x: 220, y: 220)))
        XCTAssertFalse(DoubaoCursorShape.hitTest(tip: tip, point: CGPoint(x: 100, y: 60)))
    }

    func testRebasedArcSpansFromDisplayedPositionToTarget() {
        let start = CGPoint(x: 40, y: 80)
        let target = CGPoint(x: 340, y: 180)
        let arc = OverlayManager.rebasedArc(from: start, to: target, sampleCount: 20)
        XCTAssertEqual(arc.count, 21)
        XCTAssertEqual(arc.first!.x, start.x, accuracy: 1e-6)
        XCTAssertEqual(arc.first!.y, start.y, accuracy: 1e-6)
        XCTAssertEqual(arc.last!.x, target.x, accuracy: 1e-3)
        XCTAssertEqual(arc.last!.y, target.y, accuracy: 1e-3)
    }

    @MainActor
    func testCursorRenderPreview() throws {
        let frame = CGRect(x: 0, y: 0, width: 360, height: 150)
        let view = OverlayView(frame: frame)
        view.primaryHeight = frame.height
        view.screenFrame = frame
        view.annotations = [
            OverlayAnnotation(kind: .cursor, x: 48, y: 96, label: "SkyFree", color: "cyan")
        ]
        guard let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else {
            XCTFail("no bitmap rep")
            return
        }
        view.cacheDisplay(in: view.bounds, to: rep)
        let data = try XCTUnwrap(rep.representation(using: .png, properties: [:]))
        let url = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("skyfree-cursor-preview.png")
        try data.write(to: url)
        XCTAssertGreaterThan(data.count, 1000)
    }
}
