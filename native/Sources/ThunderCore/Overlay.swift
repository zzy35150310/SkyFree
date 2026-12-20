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

private final class OverlayPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

private final class OverlayView: NSView {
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
        let base = color.usingColorSpace(.sRGB) ?? color
        let bright = Self.blend(base, with: .white, amount: 0.38)

        // Android / ChromeOS-style mouse pointer: chubby arrow with every corner
        // rounded, white glassy fill and a dark charcoal outline, plus the cyan
        // glow halo so it stays clearly "lit" on any background.
        let scale: CGFloat = 1.85
        func p(_ dx: CGFloat, _ dy: CGFloat) -> CGPoint {
            // Screen-style offsets (positive dy = downward) -> AppKit (positive y = upward).
            CGPoint(x: tip.x + dx * scale, y: tip.y - dy * scale)
        }
        let haloCenter = CGPoint(x: tip.x + 6.0 * scale, y: tip.y - 8.5 * scale)
        let haloRadius: CGFloat = 30 * scale * 0.62
        let glowColors = [
            base.withAlphaComponent(0.58).cgColor,
            bright.withAlphaComponent(0.28).cgColor,
            base.withAlphaComponent(0.0).cgColor
        ] as CFArray
        if let glowSpace = CGColorSpace(name: CGColorSpace.sRGB),
           let glow = CGGradient(colorsSpace: glowSpace, colors: glowColors, locations: [0.0, 0.45, 1.0]) {
            context.saveGState()
            context.drawRadialGradient(
                glow,
                startCenter: haloCenter, startRadius: 0,
                endCenter: haloCenter, endRadius: haloRadius,
                options: [.drawsAfterEndLocation]
            )
            context.restoreGState()
        }

        // Chubby Android-like silhouette (screen offsets, clockwise).
        let outline: [CGPoint] = [
            p(0.0, 0.0),    // tip
            p(0.0, 17.6),   // left bottom
            p(4.6, 13.6),   // notch left
            p(7.4, 20.2),   // tail bottom-left
            p(10.4, 19.0),  // tail bottom-right
            p(7.5, 12.3),   // notch right
            p(13.2, 12.3)   // right wing
        ]
        let path = Self.roundedPolygon(points: outline, radius: 2.3 * scale)

        // Drop shadow under the pointer.
        context.saveGState()
        context.setShadow(offset: CGSize(width: 0, height: -3.0), blur: 9, color: NSColor.black.withAlphaComponent(0.42).cgColor)
        context.setFillColor(NSColor(srgbRed: 0.10, green: 0.11, blue: 0.14, alpha: 1.0).cgColor)
        context.addPath(path)
        context.fillPath()
        context.restoreGState()

        // Glassy white-to-light-blue fill.
        context.saveGState()
        context.addPath(path)
        context.clip()
        let white = NSColor(srgbRed: 1.0, green: 1.0, blue: 1.0, alpha: 1.0)
        let pale = NSColor(srgbRed: 0.86, green: 0.93, blue: 0.99, alpha: 1.0)
        if let space = CGColorSpace(name: CGColorSpace.sRGB),
           let fill = CGGradient(
               colorsSpace: space,
               colors: [white.cgColor, white.cgColor, pale.cgColor] as CFArray,
               locations: [0.0, 0.45, 1.0]
           ) {
            context.drawLinearGradient(
                fill,
                start: p(1.0, 2.0),
                end: p(12.0, 19.0),
                options: []
            )
        } else {
            context.setFillColor(white.cgColor)
            context.fill(CGRect(x: tip.x - 4, y: tip.y - 48, width: 40, height: 48))
        }
        context.restoreGState()

        // Dark charcoal outline like the Android system pointer.
        context.setStrokeColor(NSColor(srgbRed: 0.11, green: 0.12, blue: 0.16, alpha: 1.0).cgColor)
        context.setLineWidth(2.1)
        context.setLineJoin(.round)
        context.setLineCap(.round)
        context.addPath(path)
        context.strokePath()

        // Thin cyan inner rim for the "agent cursor" glow identity.
        context.saveGState()
        context.addPath(path)
        context.clip()
        context.setStrokeColor(base.withAlphaComponent(0.55).cgColor)
        context.setLineWidth(3.4)
        context.addPath(path)
        context.strokePath()
        context.restoreGState()

        if let label, !label.isEmpty {
            drawCursorLabel(label, tip: tip, color: color, fontSize: fontSize)
        }
    }

    /// Builds a closed path whose corners are rounded with quadratic curves.
    private static func roundedPolygon(points: [CGPoint], radius: CGFloat) -> CGPath {
        guard points.count >= 3 else { return CGMutablePath() }
        let path = CGMutablePath()
        let count = points.count
        for i in 0..<count {
            let current = points[i]
            let prev = points[(i - 1 + count) % count]
            let next = points[(i + 1) % count]
            let v1 = CGPoint(x: prev.x - current.x, y: prev.y - current.y)
            let v2 = CGPoint(x: next.x - current.x, y: next.y - current.y)
            let len1 = max(hypot(v1.x, v1.y), 0.001)
            let len2 = max(hypot(v2.x, v2.y), 0.001)
            let r = min(radius, len1 / 2, len2 / 2)
            let startPoint = CGPoint(x: current.x + v1.x / len1 * r, y: current.y + v1.y / len1 * r)
            let endPoint = CGPoint(x: current.x + v2.x / len2 * r, y: current.y + v2.y / len2 * r)
            if i == 0 {
                path.move(to: startPoint)
            } else {
                path.addLine(to: startPoint)
            }
            path.addQuadCurve(to: endPoint, control: current)
        }
        path.closeSubpath()
        return path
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
        guard let first = points.first else { return }
        let startAnnotation = OverlayAnnotation(kind: .cursor, x: Double(first.x), y: Double(first.y), label: label, color: color)
        cursorStates[id] = startAnnotation
        renderCursors()
        guard points.count > 1, durationMs > 0 else { return }
        let duration = Double(durationMs) / 1000.0
        cursorAnimations[id] = (points: points, start: CACurrentMediaTime(), duration: duration)
        startCursorTimerIfNeeded()
    }

    public func clearCursors() {
        assert(Thread.isMainThread, "OverlayManager.clearCursors must be called on the main thread")
        cursorTimer?.invalidate()
        cursorTimer = nil
        cursorAnimations.removeAll()
        cursorStates.removeAll()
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
    }

    private func configureAppIfNeeded() {
        guard !configured else { return }
        configured = true
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
    }
}
