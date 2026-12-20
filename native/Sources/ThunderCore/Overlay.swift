import AppKit
import Foundation
import QuartzCore

public enum OverlayKind: String, Codable, Sendable {
    case box
    case arrow
    case label
    case dot
    case cursor
}

public enum OverlayError: Error, LocalizedError, Equatable, Sendable {
    case invalidAnnotation(String)

    public var errorDescription: String? {
        switch self {
        case .invalidAnnotation(let message):
            return message
        }
    }
}

/// A single screen annotation. Coordinates use the global top-left origin
/// (same convention as CGEvent), across all displays.
public struct OverlayAnnotation: Codable, Equatable, Sendable {
    public var kind: OverlayKind
    public var x: Double?
    public var y: Double?
    public var width: Double?
    public var height: Double?
    public var fromX: Double?
    public var fromY: Double?
    public var toX: Double?
    public var toY: Double?
    public var radius: Double?
    public var text: String?
    public var label: String?
    public var color: String?
    public var fontSize: Double?
    public var lineWidth: Double?
    public var screen: Int?

    public init(
        kind: OverlayKind,
        x: Double? = nil,
        y: Double? = nil,
        width: Double? = nil,
        height: Double? = nil,
        fromX: Double? = nil,
        fromY: Double? = nil,
        toX: Double? = nil,
        toY: Double? = nil,
        radius: Double? = nil,
        text: String? = nil,
        label: String? = nil,
        color: String? = nil,
        fontSize: Double? = nil,
        lineWidth: Double? = nil,
        screen: Int? = nil
    ) {
        self.kind = kind
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.fromX = fromX
        self.fromY = fromY
        self.toX = toX
        self.toY = toY
        self.radius = radius
        self.text = text
        self.label = label
        self.color = color
        self.fontSize = fontSize
        self.lineWidth = lineWidth
        self.screen = screen
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let value = try container.decode(JSONValue.self)
        self = try OverlayAnnotation.parse(value)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(toJSON())
    }

    public func toJSON() -> JSONValue {
        var object: [String: JSONValue] = ["kind": .string(kind.rawValue)]
        if let x { object["x"] = .number(x) }
        if let y { object["y"] = .number(y) }
        if let width { object["width"] = .number(width) }
        if let height { object["height"] = .number(height) }
        if let fromX { object["from_x"] = .number(fromX) }
        if let fromY { object["from_y"] = .number(fromY) }
        if let toX { object["to_x"] = .number(toX) }
        if let toY { object["to_y"] = .number(toY) }
        if let radius { object["radius"] = .number(radius) }
        if let text { object["text"] = .string(text) }
        if let label { object["label"] = .string(label) }
        if let color { object["color"] = .string(color) }
        if let fontSize { object["font_size"] = .number(fontSize) }
        if let lineWidth { object["line_width"] = .number(lineWidth) }
        if let screen { object["screen"] = .number(Double(screen)) }
        return .object(object)
    }

    public static func parse(_ value: JSONValue) throws -> OverlayAnnotation {
        guard let object = value.objectValue else {
            throw OverlayError.invalidAnnotation("annotation must be an object")
        }
        guard let rawKind = object["kind"]?.stringValue?.lowercased(),
              let kind = OverlayKind(rawValue: rawKind) else {
            throw OverlayError.invalidAnnotation("annotation 'kind' must be one of box, arrow, label, dot, cursor")
        }

        func number(_ keys: String...) throws -> Double? {
            for key in keys {
                guard let candidate = object[key], !candidate.isNull else { continue }
                guard let value = candidate.doubleValue, value.isFinite else {
                    throw OverlayError.invalidAnnotation("annotation '\(key)' must be a finite number")
                }
                return value
            }
            return nil
        }
        func requiredNumber(_ keys: String...) throws -> Double {
            for key in keys {
                guard let candidate = object[key], !candidate.isNull else { continue }
                guard let value = candidate.doubleValue, value.isFinite else {
                    throw OverlayError.invalidAnnotation("annotation '\(key)' must be a finite number")
                }
                return value
            }
            throw OverlayError.invalidAnnotation("\(kind.rawValue) annotation requires '\(keys[0])'")
        }
        func positiveOptional(_ value: Double?, _ name: String) throws -> Double? {
            guard let value else { return nil }
            guard value > 0 else {
                throw OverlayError.invalidAnnotation("annotation '\(name)' must be > 0")
            }
            return value
        }

        let color = object["color"]?.stringValue
        let fontSize = try positiveOptional(try number("font_size", "fontSize"), "font_size")
        let lineWidth = try positiveOptional(try number("line_width", "lineWidth"), "line_width")
        var screen: Int?
        if let rawScreen = object["screen"], !rawScreen.isNull {
            guard let intValue = rawScreen.intValue, intValue >= 0 else {
                throw OverlayError.invalidAnnotation("annotation 'screen' must be a non-negative integer")
            }
            screen = intValue
        }

        switch kind {
        case .box:
            let x = try requiredNumber("x")
            let y = try requiredNumber("y")
            let width = try requiredNumber("width", "w")
            let height = try requiredNumber("height", "h")
            guard width > 0, height > 0 else {
                throw OverlayError.invalidAnnotation("box annotation requires width > 0 and height > 0")
            }
            return OverlayAnnotation(
                kind: .box, x: x, y: y, width: width, height: height,
                label: object["label"]?.stringValue,
                color: color, fontSize: fontSize, lineWidth: lineWidth, screen: screen
            )

        case .arrow:
            let fromX = try requiredNumber("from_x", "fromX")
            let fromY = try requiredNumber("from_y", "fromY")
            let toX = try requiredNumber("to_x", "toX")
            let toY = try requiredNumber("to_y", "toY")
            return OverlayAnnotation(
                kind: .arrow, fromX: fromX, fromY: fromY, toX: toX, toY: toY,
                color: color, lineWidth: lineWidth, screen: screen
            )

        case .label:
            let x = try requiredNumber("x")
            let y = try requiredNumber("y")
            let text = object["text"]?.stringValue ?? object["label"]?.stringValue ?? ""
            guard !text.isEmpty else {
                throw OverlayError.invalidAnnotation("label annotation requires non-empty 'text'")
            }
            return OverlayAnnotation(
                kind: .label, x: x, y: y, text: text,
                color: color, fontSize: fontSize, screen: screen
            )

        case .dot:
            let x = try requiredNumber("x")
            let y = try requiredNumber("y")
            let radius = try positiveOptional(try number("radius"), "radius")
            return OverlayAnnotation(
                kind: .dot, x: x, y: y, radius: radius,
                label: object["label"]?.stringValue ?? object["text"]?.stringValue,
                color: color, lineWidth: lineWidth, screen: screen
            )

        case .cursor:
            let x = try requiredNumber("x")
            let y = try requiredNumber("y")
            return OverlayAnnotation(
                kind: .cursor, x: x, y: y,
                label: object["label"]?.stringValue ?? object["text"]?.stringValue,
                color: color, fontSize: fontSize, lineWidth: lineWidth, screen: screen
            )
        }
    }

    public static func parseList(_ value: JSONValue) throws -> [OverlayAnnotation] {
        guard let array = value.arrayValue else {
            throw OverlayError.invalidAnnotation("'annotations' must be an array")
        }
        return try array.map { try parse($0) }
    }
}

public enum OverlayGeometry {
    /// Converts a global top-left point (CGEvent convention) to an AppKit
    /// point in the given screen's frame.
    public static func appKitPoint(
        globalX: Double,
        globalY: Double,
        primaryHeight: CGFloat,
        screenFrame: CGRect
    ) -> CGPoint {
        CGPoint(
            x: CGFloat(globalX) - screenFrame.minX,
            y: (primaryHeight - CGFloat(globalY)) - screenFrame.minY
        )
    }
}

public enum OverlayColor {
    public static func parse(_ raw: String?, default fallback: NSColor = NSColor(srgbRed: 1.0, green: 0.27, blue: 0.23, alpha: 1.0)) -> NSColor {
        guard let raw else { return fallback }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch trimmed {
        case "red": return NSColor(srgbRed: 1.0, green: 0.27, blue: 0.23, alpha: 1.0)
        case "orange": return NSColor(srgbRed: 1.0, green: 0.58, blue: 0.0, alpha: 1.0)
        case "yellow": return NSColor(srgbRed: 1.0, green: 0.84, blue: 0.0, alpha: 1.0)
        case "green": return NSColor(srgbRed: 0.2, green: 0.78, blue: 0.35, alpha: 1.0)
        case "blue": return NSColor(srgbRed: 0.0, green: 0.48, blue: 1.0, alpha: 1.0)
        case "cyan": return NSColor(srgbRed: 0.0, green: 0.8, blue: 0.9, alpha: 1.0)
        case "magenta": return NSColor(srgbRed: 1.0, green: 0.18, blue: 0.33, alpha: 1.0)
        case "white": return .white
        case "black": return .black
        default:
            break
        }
        let hex = trimmed.hasPrefix("#") ? String(trimmed.dropFirst()) : trimmed
        guard let rgba = parseHex(hex) else { return fallback }
        return rgba
    }

    private static func parseHex(_ hex: String) -> NSColor? {
        var digits = hex
        if digits.count == 3 {
            digits = digits.map { "\($0)\($0)" }.joined()
        }
        if digits.count == 6 { digits += "ff" }
        guard digits.count == 8, let value = UInt64(digits, radix: 16) else { return nil }
        let r = CGFloat((value >> 24) & 0xFF) / 255.0
        let g = CGFloat((value >> 16) & 0xFF) / 255.0
        let b = CGFloat((value >> 8) & 0xFF) / 255.0
        let a = CGFloat(value & 0xFF) / 255.0
        return NSColor(srgbRed: r, green: g, blue: b, alpha: a)
    }
}

/// Geometry of the Doubao-style simulated pointer: a paper-plane arrow whose
/// three corners (tip, right wing, bottom tail) are rounded and whose body
/// fades from vivid blue at the tip to white at the tail.
/// Outline points are traced in a 256×256 design grid (origin top-left, y down).
public enum DoubaoCursorShape {
    public static let designHotspot = CGPoint(x: 68.0, y: 65.0)
    public static let designHeight: CGFloat = 136.3
    public static let defaultHeight: CGFloat = 36.0

    public static let outline: [CGPoint] = [
        CGPoint(x: 75.17, y: 61.00), CGPoint(x: 79.00, y: 60.79), CGPoint(x: 83.00, y: 61.74),
        CGPoint(x: 191.00, y: 111.71), CGPoint(x: 195.48, y: 115.00), CGPoint(x: 198.26, y: 119.00),
        CGPoint(x: 199.42, y: 123.00), CGPoint(x: 199.30, y: 128.00), CGPoint(x: 197.12, y: 133.00),
        CGPoint(x: 193.00, y: 137.14), CGPoint(x: 188.00, y: 139.31), CGPoint(x: 155.00, y: 147.69),
        CGPoint(x: 151.00, y: 149.66), CGPoint(x: 147.00, y: 153.04), CGPoint(x: 143.62, y: 158.00),
        CGPoint(x: 131.25, y: 190.00), CGPoint(x: 127.74, y: 194.00), CGPoint(x: 124.00, y: 196.28),
        CGPoint(x: 119.00, y: 197.08), CGPoint(x: 114.00, y: 196.08), CGPoint(x: 109.45, y: 193.00),
        CGPoint(x: 106.55, y: 189.00), CGPoint(x: 64.72, y: 81.00), CGPoint(x: 63.56, y: 74.00),
        CGPoint(x: 64.79, y: 69.00), CGPoint(x: 69.00, y: 63.66)
    ]

    /// Closed pointer outline anchored at `tip` (AppKit coordinates, y up).
    public static func path(tip: CGPoint, height: CGFloat = defaultHeight) -> CGPath {
        let scale = height / designHeight
        let points = outline.map { point in
            CGPoint(
                x: tip.x + (point.x - designHotspot.x) * scale,
                y: tip.y - (point.y - designHotspot.y) * scale
            )
        }
        return smoothClosedPath(points)
    }

    /// Same pointer outline in top-left (CGEvent-style, y down) coordinates —
    /// used for hit-testing the virtual cursor against the real mouse.
    public static func pathTopLeft(tip: CGPoint, height: CGFloat = defaultHeight) -> CGPath {
        let scale = height / designHeight
        let points = outline.map { point in
            CGPoint(
                x: tip.x + (point.x - designHotspot.x) * scale,
                y: tip.y + (point.y - designHotspot.y) * scale
            )
        }
        return smoothClosedPath(points)
    }

    /// True when `point` (top-left coordinates) lands on the pointer shape or
    /// within `margin` points of it — used to grab the cursor with the real mouse.
    public static func hitTest(
        tip: CGPoint,
        point: CGPoint,
        margin: CGFloat = 12.0,
        height: CGFloat = defaultHeight
    ) -> Bool {
        let shape = pathTopLeft(tip: tip, height: height)
        if shape.contains(point) { return true }
        let grab = shape.copy(strokingWithWidth: margin, lineCap: .round, lineJoin: .round, miterLimit: 10)
        return grab.contains(point)
    }

    /// Smooth closed curve through all points: centripetal Catmull-Rom
    /// (alpha = 0.5, Barry-Goldman form) emitted as cubic Béziers. Centripetal
    /// knot spacing keeps the three tight rounded corners free of overshoot.
    public static func smoothClosedPath(_ points: [CGPoint]) -> CGPath {
        let path = CGMutablePath()
        let count = points.count
        guard count >= 3 else { return path }
        let alpha: CGFloat = 0.5

        func knot(_ a: CGPoint, _ b: CGPoint, _ t: CGFloat) -> CGFloat {
            t + pow(max(hypot(b.x - a.x, b.y - a.y), 1e-6), alpha)
        }
        func mix(_ a: CGPoint, _ b: CGPoint, _ ta: CGFloat, _ tb: CGFloat, _ t: CGFloat) -> CGPoint {
            let w = (t - ta) / (tb - ta)
            return CGPoint(x: a.x + (b.x - a.x) * w, y: a.y + (b.y - a.y) * w)
        }
        func evaluate(_ p0: CGPoint, _ p1: CGPoint, _ p2: CGPoint, _ p3: CGPoint,
                      _ t0: CGFloat, _ t1: CGFloat, _ t2: CGFloat, _ t3: CGFloat,
                      _ t: CGFloat) -> CGPoint {
            let a1 = mix(p0, p1, t0, t1, t)
            let a2 = mix(p1, p2, t1, t2, t)
            let a3 = mix(p2, p3, t2, t3, t)
            let b1 = mix(a1, a2, t0, t2, t)
            let b2 = mix(a2, a3, t1, t3, t)
            return mix(b1, b2, t1, t2, t)
        }

        path.move(to: points[0])
        for i in 0..<count {
            let p0 = points[(i - 1 + count) % count]
            let p1 = points[i]
            let p2 = points[(i + 1) % count]
            let p3 = points[(i + 2) % count]
            let t0: CGFloat = 0
            let t1 = knot(p0, p1, t0)
            let t2 = knot(p1, p2, t1)
            let t3 = knot(p2, p3, t2)
            let qA = evaluate(p0, p1, p2, p3, t0, t1, t2, t3, t1 + (t2 - t1) / 3.0)
            let qB = evaluate(p0, p1, p2, p3, t0, t1, t2, t3, t1 + (t2 - t1) * 2.0 / 3.0)
            // Recover cubic Bézier controls from the 1/3 and 2/3 samples.
            let u = CGPoint(x: qA.x - (8.0 / 27.0) * p1.x - (1.0 / 27.0) * p2.x,
                            y: qA.y - (8.0 / 27.0) * p1.y - (1.0 / 27.0) * p2.y)
            let v = CGPoint(x: qB.x - (1.0 / 27.0) * p1.x - (8.0 / 27.0) * p2.x,
                            y: qB.y - (1.0 / 27.0) * p1.y - (8.0 / 27.0) * p2.y)
            let c1 = CGPoint(x: 3.0 * u.x - 1.5 * v.x, y: 3.0 * u.y - 1.5 * v.y)
            let c2 = CGPoint(x: 3.0 * v.x - 1.5 * u.x, y: 3.0 * v.y - 1.5 * u.y)
            path.addCurve(to: p2, control1: c1, control2: c2)
        }
        path.closeSubpath()
        return path
    }
}

private final class OverlayPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

final class OverlayView: NSView {
    var annotations: [OverlayAnnotation] = []
    var primaryHeight: CGFloat = 0
    var screenFrame: CGRect = .zero

    override var isOpaque: Bool { false }

    override func draw(_ dirtyRect: NSRect) {
        guard let context = NSGraphicsContext.current?.cgContext else { return }
        context.clear(bounds)
        for annotation in annotations {
            draw(annotation, in: context)
        }
    }

    private func point(_ x: Double, _ y: Double) -> CGPoint {
        OverlayGeometry.appKitPoint(
            globalX: x, globalY: y,
            primaryHeight: primaryHeight, screenFrame: screenFrame
        )
    }

    private func draw(_ annotation: OverlayAnnotation, in context: CGContext) {
        let color = OverlayColor.parse(annotation.color)
        let lineWidth = CGFloat(annotation.lineWidth ?? 4.0)

        switch annotation.kind {
        case .box:
            guard let x = annotation.x, let y = annotation.y,
                  let w = annotation.width, let h = annotation.height else { return }
            let p1 = point(x, y)
            let p2 = point(x + w, y + h)
            let rect = CGRect(x: min(p1.x, p2.x), y: min(p1.y, p2.y), width: abs(p1.x - p2.x), height: abs(p1.y - p2.y))
            let path = CGPath(roundedRect: rect, cornerWidth: 8, cornerHeight: 8, transform: nil)
            context.saveGState()
            context.setShadow(offset: .zero, blur: 8, color: NSColor.black.withAlphaComponent(0.35).cgColor)
            context.setFillColor(color.withAlphaComponent(0.14).cgColor)
            context.addPath(path)
            context.fillPath()
            context.restoreGState()
            context.setStrokeColor(color.withAlphaComponent(0.95).cgColor)
            context.setLineWidth(lineWidth)
            context.addPath(path)
            context.strokePath()
            if let label = annotation.label, !label.isEmpty {
                let origin = CGPoint(x: rect.minX + 8, y: rect.maxY + 8)
                drawText(label, at: origin, color: color, fontSize: annotation.fontSize ?? 15, topAnchored: false)
            }

        case .arrow:
            guard let fx = annotation.fromX, let fy = annotation.fromY,
                  let tx = annotation.toX, let ty = annotation.toY else { return }
            let start = point(fx, fy)
            let end = point(tx, ty)
            let dx = end.x - start.x
            let dy = end.y - start.y
            let length = max(hypot(dx, dy), 0.001)
            let angle = atan2(dy, dx)
            let headLength = max(lineWidth * 4.5, 14)
            let headAngle = CGFloat.pi / 7

            let shaftEnd = CGPoint(
                x: end.x - cos(angle) * headLength * 0.85,
                y: end.y - sin(angle) * headLength * 0.85
            )
            context.saveGState()
            context.setShadow(offset: .zero, blur: 6, color: NSColor.black.withAlphaComponent(0.4).cgColor)
            context.setStrokeColor(color.cgColor)
            context.setLineWidth(lineWidth)
            context.setLineCap(.round)
            context.move(to: start)
            context.addLine(to: shaftEnd)
            context.strokePath()
            context.restoreGState()

            let headPath = CGMutablePath()
            headPath.move(to: end)
            headPath.addLine(to: CGPoint(
                x: end.x - cos(angle - headAngle) * headLength,
                y: end.y - sin(angle - headAngle) * headLength
            ))
            headPath.addLine(to: CGPoint(
                x: end.x - cos(angle + headAngle) * headLength,
                y: end.y - sin(angle + headAngle) * headLength
            ))
            headPath.closeSubpath()
            context.setFillColor(color.cgColor)
            context.addPath(headPath)
            context.fillPath()
            _ = length

        case .label:
            guard let x = annotation.x, let y = annotation.y, let text = annotation.text else { return }
            let origin = point(x, y)
            drawLabel(text, topLeft: origin, color: color, fontSize: annotation.fontSize ?? 16)

        case .dot:
            guard let x = annotation.x, let y = annotation.y else { return }
            let center = point(x, y)
            let radius = CGFloat(annotation.radius ?? 8)
            context.setFillColor(color.withAlphaComponent(0.25).cgColor)
            context.fillEllipse(in: CGRect(x: center.x - radius * 2, y: center.y - radius * 2, width: radius * 4, height: radius * 4))
            context.setFillColor(color.cgColor)
            context.fillEllipse(in: CGRect(x: center.x - radius, y: center.y - radius, width: radius * 2, height: radius * 2))
            context.setStrokeColor(NSColor.white.withAlphaComponent(0.9).cgColor)
            context.setLineWidth(max(lineWidth * 0.5, 1.5))
            context.strokeEllipse(in: CGRect(x: center.x - radius, y: center.y - radius, width: radius * 2, height: radius * 2))
            if let label = annotation.label, !label.isEmpty {
                drawText(label, at: CGPoint(x: center.x + radius + 8, y: center.y + 8), color: color, fontSize: annotation.fontSize ?? 14, topAnchored: true)
            }

        case .cursor:
            guard let x = annotation.x, let y = annotation.y else { return }
            drawCursor(at: point(x, y), color: color, label: annotation.label, fontSize: annotation.fontSize ?? 14)
        }
    }

    private func drawCursor(at tip: CGPoint, color: NSColor, label: String?, fontSize: Double) {
        guard let context = NSGraphicsContext.current?.cgContext else { return }
        let height = DoubaoCursorShape.defaultHeight
        let scale = height / DoubaoCursorShape.designHeight
        let path = DoubaoCursorShape.path(tip: tip, height: height)

        // Design-grid point (256×256, y down) -> AppKit point anchored at tip.
        func p(_ dx: CGFloat, _ dy: CGFloat) -> CGPoint {
            CGPoint(
                x: tip.x + (dx - DoubaoCursorShape.designHotspot.x) * scale,
                y: tip.y - (dy - DoubaoCursorShape.designHotspot.y) * scale
            )
        }

        // 1. Soft blue halo keeps the pointer readable on dark wallpapers.
        let haloCenter = p(120, 130)
        let haloRadius = 118 * scale
        let glowColors = [
            NSColor(srgbRed: 0.16, green: 0.52, blue: 1.0, alpha: 0.32).cgColor,
            NSColor(srgbRed: 0.16, green: 0.52, blue: 1.0, alpha: 0.11).cgColor,
            NSColor(srgbRed: 0.16, green: 0.52, blue: 1.0, alpha: 0.0).cgColor
        ] as CFArray
        if let glowSpace = CGColorSpace(name: CGColorSpace.sRGB),
           let glow = CGGradient(colorsSpace: glowSpace, colors: glowColors, locations: [0.0, 0.55, 1.0]) {
            context.saveGState()
            context.drawRadialGradient(
                glow,
                startCenter: haloCenter, startRadius: 0,
                endCenter: haloCenter, endRadius: haloRadius,
                options: []
            )
            context.restoreGState()
        }

        // 2. Drop shadow under the pointer.
        context.saveGState()
        context.setShadow(offset: CGSize(width: 0, height: -2.4), blur: 7.0,
                          color: NSColor.black.withAlphaComponent(0.38).cgColor)
        context.setFillColor(NSColor(srgbRed: 0.14, green: 0.50, blue: 0.99, alpha: 1.0).cgColor)
        context.addPath(path)
        context.fillPath()
        context.restoreGState()

        // 3. Doubao-style blue-to-white gradient fill, clipped to the pointer.
        context.saveGState()
        context.addPath(path)
        context.clip()
        let topBlue = NSColor(srgbRed: 36.0 / 255.0, green: 128.0 / 255.0, blue: 252.0 / 255.0, alpha: 1.0)
        let snowWhite = NSColor(srgbRed: 245.0 / 255.0, green: 248.0 / 255.0, blue: 253.0 / 255.0, alpha: 1.0)
        if let fillSpace = CGColorSpace(name: CGColorSpace.sRGB),
           let fill = CGGradient(
               colorsSpace: fillSpace,
               colors: [topBlue.cgColor, snowWhite.cgColor] as CFArray,
               locations: [0.0, 1.0]
           ) {
            context.drawLinearGradient(
                fill,
                start: p(78, 82),
                end: p(122, 190),
                options: [.drawsBeforeStartLocation, .drawsAfterEndLocation]
            )
        } else {
            context.setFillColor(snowWhite.cgColor)
            context.fill(bounds)
        }
        // Glassy inner rim highlight along the silhouette.
        context.setStrokeColor(NSColor.white.withAlphaComponent(0.55).cgColor)
        context.setLineWidth(max(1.1, 1.4 * scale))
        context.setLineJoin(.round)
        context.addPath(path)
        context.strokePath()
        context.restoreGState()

        if let label, !label.isEmpty {
            drawCursorLabel(label, tip: tip, color: color, fontSize: fontSize)
        }
    }

    private static func blend(_ color: NSColor, with other: NSColor, amount: CGFloat) -> NSColor {
        let c = color.usingColorSpace(.sRGB) ?? color
        let o = other.usingColorSpace(.sRGB) ?? other
        let t = max(0, min(1, amount))
        return NSColor(
            srgbRed: c.redComponent * (1 - t) + o.redComponent * t,
            green: c.greenComponent * (1 - t) + o.greenComponent * t,
            blue: c.blueComponent * (1 - t) + o.blueComponent * t,
            alpha: c.alphaComponent
        )
    }

    private func drawCursorLabel(_ text: String, tip: CGPoint, color: NSColor, fontSize: Double) {
        guard let context = NSGraphicsContext.current?.cgContext else { return }
        let base = color.usingColorSpace(.sRGB) ?? color
        let bright = Self.blend(base, with: .white, amount: 0.22)
        let deep = Self.blend(base, with: .black, amount: 0.18)
        let font = NSFont.systemFont(ofSize: CGFloat(max(fontSize, 13)), weight: .semibold)
        let attributes: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: NSColor.white
        ]
        let attributed = NSAttributedString(string: text, attributes: attributes)
        let textSize = attributed.size()
        let dotSize: CGFloat = 7
        let dotGap: CGFloat = 6
        let padding = CGSize(width: 11, height: 6)
        let size = CGSize(
            width: textSize.width + padding.width * 2 + dotSize + dotGap,
            height: max(textSize.height, 16) + padding.height * 2
        )
        // Place the pill below-right of the pointer tip (screen space), convert to AppKit.
        let rect = CGRect(
            x: tip.x + 18,
            y: tip.y - 28 - size.height,
            width: size.width,
            height: size.height
        )
        let pill = CGPath(roundedRect: rect, cornerWidth: size.height / 2, cornerHeight: size.height / 2, transform: nil)

        // Glow + drop shadow behind the pill.
        context.saveGState()
        context.setShadow(offset: CGSize(width: 0, height: -2.0), blur: 8, color: base.withAlphaComponent(0.45).cgColor)
        context.setFillColor(deep.cgColor)
        context.addPath(pill)
        context.fillPath()
        context.restoreGState()
        context.saveGState()
        context.setShadow(offset: CGSize(width: 0, height: -1.5), blur: 4, color: NSColor.black.withAlphaComponent(0.35).cgColor)
        context.addPath(pill)
        context.clip()
        if let space = CGColorSpace(name: CGColorSpace.sRGB),
           let fill = CGGradient(
               colorsSpace: space,
               colors: [bright.withAlphaComponent(0.98).cgColor, base.withAlphaComponent(0.98).cgColor, deep.withAlphaComponent(0.98).cgColor] as CFArray,
               locations: [0.0, 0.5, 1.0]
           ) {
            context.drawLinearGradient(fill, start: CGPoint(x: rect.minX, y: rect.maxY), end: CGPoint(x: rect.maxX, y: rect.minY), options: [])
        } else {
            context.setFillColor(base.withAlphaComponent(0.96).cgColor)
            context.fill(rect)
        }
        context.restoreGState()

        context.setStrokeColor(NSColor.white.withAlphaComponent(0.9).cgColor)
        context.setLineWidth(1.3)
        context.addPath(pill)
        context.strokePath()

        // Status dot.
        let dotRect = CGRect(
            x: rect.minX + padding.width,
            y: rect.midY - dotSize / 2,
            width: dotSize,
            height: dotSize
        )
        context.setFillColor(NSColor.white.withAlphaComponent(0.96).cgColor)
        context.fillEllipse(in: dotRect)

        attributed.draw(at: CGPoint(
            x: dotRect.maxX + dotGap,
            y: rect.midY - textSize.height / 2
        ))
    }

    private func drawLabel(_ text: String, topLeft: CGPoint, color: NSColor, fontSize: Double) {
        let font = NSFont.systemFont(ofSize: CGFloat(fontSize), weight: .semibold)
        let attributes: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: NSColor.white
        ]
        let attributed = NSAttributedString(string: text, attributes: attributes)
        let textSize = attributed.size()
        let padding = CGSize(width: 10, height: 7)
        let rect = CGRect(
            x: topLeft.x,
            y: topLeft.y - textSize.height - padding.height * 2,
            width: textSize.width + padding.width * 2,
            height: textSize.height + padding.height * 2
        )
        let path = CGPath(roundedRect: rect, cornerWidth: 6, cornerHeight: 6, transform: nil)
        guard let context = NSGraphicsContext.current?.cgContext else { return }
        context.setFillColor(NSColor.black.withAlphaComponent(0.78).cgColor)
        context.addPath(path)
        context.fillPath()
        context.setStrokeColor(color.withAlphaComponent(0.95).cgColor)
        context.setLineWidth(1.5)
        context.addPath(path)
        context.strokePath()
        attributed.draw(at: CGPoint(x: rect.minX + padding.width, y: rect.minY + padding.height))
    }

    private func drawText(_ text: String, at origin: CGPoint, color: NSColor, fontSize: Double, topAnchored: Bool) {
        let font = NSFont.systemFont(ofSize: CGFloat(fontSize), weight: .semibold)
        let shadow = NSShadow()
        shadow.shadowColor = NSColor.black.withAlphaComponent(0.7)
        shadow.shadowBlurRadius = 4
        let attributes: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: color,
            .shadow: shadow
        ]
        let attributed = NSAttributedString(string: text, attributes: attributes)
        let size = attributed.size()
        let drawOrigin = topAnchored ? origin : CGPoint(x: origin.x, y: origin.y - size.height)
        attributed.draw(at: drawOrigin)
    }
}

/// Transparent, click-through annotation overlay. All methods must be called
/// on the main thread.
public final class OverlayManager: @unchecked Sendable {
    private var panels: [NSPanel] = []
    private var dismissWorkItem: DispatchWorkItem?
    private var configured = false

    // Persistent virtual cursor layer (animated, updated in place).
    private var cursorPanels: [NSPanel] = []
    private var cursorViews: [OverlayView] = []
    private var cursorStates: [String: OverlayAnnotation] = [:]
    private var cursorTimer: Timer?
    private var cursorAnimations: [String: (points: [CGPoint], start: CFTimeInterval, duration: CFTimeInterval)] = [:]
    // Drag-with-real-mouse: a listen-only tap lets the user grab the pointer.
    private var cursorDragTap: CFMachPort?
    private var cursorDragRunLoopSource: CFRunLoopSource?
    private var cursorDragTapUnavailable = false
    private var draggingCursorID: String?
    private var cursorDragOffset: CGPoint = .zero

    public init() {}

    public func show(annotations: [OverlayAnnotation], durationMs: Int? = nil) {
        assert(Thread.isMainThread, "OverlayManager.show must be called on the main thread")
        clear()
        guard !annotations.isEmpty else { return }

        configureAppIfNeeded()
        let screens = NSScreen.screens
        guard !screens.isEmpty else { return }
        let primary = screens.first(where: { $0.frame.origin == .zero }) ?? screens[0]
        let primaryHeight = primary.frame.height

        for (index, screen) in screens.enumerated() {
            let screenAnnotations = annotations.filter { annotation in
                guard let target = annotation.screen else { return true }
                return target == index
            }
            guard !screenAnnotations.isEmpty else { continue }

            let frame = screen.frame
            let panel = OverlayPanel(
                contentRect: frame,
                styleMask: [.borderless, .nonactivatingPanel],
                backing: .buffered,
                defer: false
            )
            panel.isOpaque = false
            panel.backgroundColor = .clear
            panel.hasShadow = false
            panel.ignoresMouseEvents = true
            panel.hidesOnDeactivate = false
            panel.isMovable = false
            panel.isReleasedWhenClosed = false
            panel.animationBehavior = .none
            panel.level = .screenSaver
            panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]

            let view = OverlayView(frame: CGRect(origin: .zero, size: frame.size))
            view.annotations = screenAnnotations
            view.primaryHeight = primaryHeight
            view.screenFrame = frame
            panel.contentView = view
            panel.setFrame(frame, display: true)
            panel.orderFrontRegardless()

            panels.append(panel)
        }

        if let durationMs {
            let workItem = DispatchWorkItem { [weak self] in
                self?.clear()
            }
            dismissWorkItem = workItem
            let delay = DispatchTime.now() + .milliseconds(max(0, durationMs))
            DispatchQueue.main.asyncAfter(deadline: delay, execute: workItem)
        }
    }

    public func clear() {
        assert(Thread.isMainThread, "OverlayManager.clear must be called on the main thread")
        dismissWorkItem?.cancel()
        dismissWorkItem = nil
        for panel in panels {
            panel.orderOut(nil)
            panel.close()
        }
        panels.removeAll()
        clearCursors()
    }

    // MARK: - Virtual cursors

    public func showCursor(id: String = "agent", x: Double, y: Double, label: String? = nil, color: String? = nil, fontSize: Double? = nil) {
        assert(Thread.isMainThread, "OverlayManager.showCursor must be called on the main thread")
        let annotation = OverlayAnnotation(kind: .cursor, x: x, y: y, label: label, color: color, fontSize: fontSize)
        cursorStates[id] = annotation
        renderCursors()
    }

    public func animateCursor(id: String = "agent", points: [CGPoint], durationMs: Int, label: String? = nil, color: String? = nil) {
        assert(Thread.isMainThread, "OverlayManager.animateCursor must be called on the main thread")
        guard let first = points.first, let target = points.last else { return }
        // While the user is holding this pointer with the real mouse, the user wins.
        if draggingCursorID == id { return }

        var path = points
        if let state = cursorStates[id], let sx = state.x, let sy = state.y {
            let displayed = CGPoint(x: sx, y: sy)
            // The pointer may have been dragged elsewhere (or still be travelling):
            // glide from where it actually is instead of teleporting back to the
            // automation's assumed start point.
            if hypot(displayed.x - first.x, displayed.y - first.y) > 0.75 {
                path = Self.rebasedArc(from: displayed, to: target, sampleCount: max(2, points.count - 1))
            }
        }
        let start = path[0]
        let startAnnotation = OverlayAnnotation(kind: .cursor, x: Double(start.x), y: Double(start.y), label: label, color: color)
        cursorStates[id] = startAnnotation
        renderCursors()
        guard path.count > 1, durationMs > 0 else { return }
        let duration = Double(durationMs) / 1000.0
        cursorAnimations[id] = (points: path, start: CACurrentMediaTime(), duration: duration)
        startCursorTimerIfNeeded()
    }

    /// Smooth eased arc from `start` to `target` (same shape as the Python
    /// planner uses), returned as evenly sampled points starting at `start`.
    static func rebasedArc(from start: CGPoint, to target: CGPoint, sampleCount: Int) -> [CGPoint] {
        let dx = target.x - start.x
        let dy = target.y - start.y
        let dist = hypot(dx, dy)
        var out = [start]
        guard dist > 0.5 else { return out }
        let nx = -dy / dist
        let ny = dx / dist
        let arc = min(60.0, dist * 0.12)
        for i in 1...max(1, sampleCount) {
            let t = Double(i) / Double(max(1, sampleCount))
            let ease = t * t * (3.0 - 2.0 * t)
            let bulge = sin(Double.pi * ease) * arc
            out.append(CGPoint(x: start.x + dx * ease + nx * bulge, y: start.y + dy * ease + ny * bulge))
        }
        return out
    }

    public func clearCursors() {
        assert(Thread.isMainThread, "OverlayManager.clearCursors must be called on the main thread")
        cursorTimer?.invalidate()
        cursorTimer = nil
        cursorAnimations.removeAll()
        cursorStates.removeAll()
        removeCursorDragTap()
        for panel in cursorPanels {
            panel.orderOut(nil)
            panel.close()
        }
        cursorPanels.removeAll()
        cursorViews.removeAll()
    }

    private func startCursorTimerIfNeeded() {
        guard cursorTimer == nil else { return }
        let timer = Timer(timeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in
            self?.tickCursorAnimation()
        }
        RunLoop.main.add(timer, forMode: .common)
        cursorTimer = timer
    }

    private func tickCursorAnimation() {
        let now = CACurrentMediaTime()
        var finished: [String] = []
        for (id, anim) in cursorAnimations {
            // A pointer held by the user's real mouse is not driven by automation.
            if id == draggingCursorID { continue }
            let progress = min(1.0, max(0.0, (now - anim.start) / anim.duration))
            let pos = Self.interpolate(points: anim.points, t: progress)
            if var state = cursorStates[id] {
                state.x = Double(pos.x)
                state.y = Double(pos.y)
                cursorStates[id] = state
            }
            if progress >= 1.0 { finished.append(id) }
        }
        for id in finished { cursorAnimations.removeValue(forKey: id) }
        renderCursors()
        if cursorAnimations.isEmpty {
            cursorTimer?.invalidate()
            cursorTimer = nil
        }
    }

    private static func interpolate(points: [CGPoint], t: Double) -> CGPoint {
        guard points.count > 1 else { return points.first ?? .zero }
        let eased = t * t * (3.0 - 2.0 * t)
        let scaled = eased * Double(points.count - 1)
        let index = min(points.count - 2, Int(scaled))
        let frac = CGFloat(scaled - Double(index))
        let a = points[index]
        let b = points[index + 1]
        return CGPoint(x: a.x + (b.x - a.x) * frac, y: a.y + (b.y - a.y) * frac)
    }

    private func renderCursors() {
        guard !cursorStates.isEmpty else { return }
        configureAppIfNeeded()
        if cursorPanels.isEmpty {
            let screens = NSScreen.screens
            guard !screens.isEmpty else { return }
            let primary = screens.first(where: { $0.frame.origin == .zero }) ?? screens[0]
            let primaryHeight = primary.frame.height
            for screen in screens {
                let frame = screen.frame
                let panel = OverlayPanel(
                    contentRect: frame,
                    styleMask: [.borderless, .nonactivatingPanel],
                    backing: .buffered,
                    defer: false
                )
                panel.isOpaque = false
                panel.backgroundColor = .clear
                panel.hasShadow = false
                panel.ignoresMouseEvents = true
                panel.hidesOnDeactivate = false
                panel.isMovable = false
                panel.isReleasedWhenClosed = false
                panel.animationBehavior = .none
                panel.level = .screenSaver
                panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
                let view = OverlayView(frame: CGRect(origin: .zero, size: frame.size))
                view.primaryHeight = primaryHeight
                view.screenFrame = frame
                panel.contentView = view
                panel.setFrame(frame, display: true)
                panel.orderFrontRegardless()
                cursorPanels.append(panel)
                cursorViews.append(view)
            }
        }
        let annotations = Array(cursorStates.values)
        for view in cursorViews {
            view.annotations = annotations
            view.needsDisplay = true
        }
        installCursorDragTapIfNeeded()
    }

    // MARK: - Dragging the virtual pointer with the real mouse

    /// Listen-only tap on left mouse down/drag/up across the session. Lets the
    /// user grab the virtual pointer with their real mouse and move it anywhere.
    private func installCursorDragTapIfNeeded() {
        guard cursorDragTap == nil, !cursorDragTapUnavailable else { return }
        let types: [CGEventType] = [.leftMouseDown, .leftMouseDragged, .leftMouseUp]
        var mask: CGEventMask = 0
        for type in types {
            mask |= CGEventMask(1) << CGEventMask(type.rawValue)
        }
        let callback: CGEventTapCallBack = { _, type, event, refcon in
            guard let refcon else { return Unmanaged.passUnretained(event) }
            let manager = Unmanaged<OverlayManager>.fromOpaque(refcon).takeUnretainedValue()
            if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                if let tap = manager.cursorDragTap {
                    CGEvent.tapEnable(tap: tap, enable: true)
                }
                return Unmanaged.passUnretained(event)
            }
            manager.handleCursorDragEvent(type: type, event: event)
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
            cursorDragTapUnavailable = true
            return
        }
        cursorDragTap = tap
        if let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0) {
            cursorDragRunLoopSource = source
            CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        }
        CGEvent.tapEnable(tap: tap, enable: true)
    }

    private func removeCursorDragTap() {
        draggingCursorID = nil
        if let tap = cursorDragTap {
            CGEvent.tapEnable(tap: tap, enable: false)
            cursorDragTap = nil
        }
        if let source = cursorDragRunLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes)
            cursorDragRunLoopSource = nil
        }
    }

    /// All coordinates here are global top-left (CGEvent convention) — the same
    /// space cursor states use, so no screen-frame flipping is needed.
    private func handleCursorDragEvent(type: CGEventType, event: CGEvent) {
        // Never react to SkyFree's own synthetic clicks/drags.
        if SyntheticEvent.isSynthetic(event, marker: SyntheticEvent.marker) { return }
        let mouse = event.location
        switch type {
        case .leftMouseDown:
            guard draggingCursorID == nil, let hit = cursorHitTest(at: mouse) else { return }
            let tip = CGPoint(
                x: cursorStates[hit]?.x ?? Double(mouse.x),
                y: cursorStates[hit]?.y ?? Double(mouse.y)
            )
            draggingCursorID = hit
            cursorDragOffset = CGPoint(x: tip.x - mouse.x, y: tip.y - mouse.y)
            cursorAnimations.removeValue(forKey: hit)
            if cursorAnimations.isEmpty {
                cursorTimer?.invalidate()
                cursorTimer = nil
            }
        case .leftMouseDragged:
            guard let id = draggingCursorID, var state = cursorStates[id] else { return }
            state.x = Double(mouse.x + cursorDragOffset.x)
            state.y = Double(mouse.y + cursorDragOffset.y)
            cursorStates[id] = state
            renderCursors()
        case .leftMouseUp:
            draggingCursorID = nil
        default:
            break
        }
    }

    /// Returns the id of the cursor under `point` (shape + 12pt grab margin).
    private func cursorHitTest(at point: CGPoint) -> String? {
        var best: (id: String, distance: CGFloat)?
        for (id, state) in cursorStates {
            guard let x = state.x, let y = state.y else { continue }
            let tip = CGPoint(x: x, y: y)
            guard DoubaoCursorShape.hitTest(tip: tip, point: point) else { continue }
            let distance = hypot(point.x - tip.x, point.y - tip.y)
            if best == nil || distance < best!.distance {
                best = (id, distance)
            }
        }
        return best?.id
    }

    private func configureAppIfNeeded() {
        guard !configured else { return }
        configured = true
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
    }
}
