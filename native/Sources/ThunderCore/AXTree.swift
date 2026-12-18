import Foundation
import ApplicationServices
import AppKit

public struct AXFrame: Codable, Equatable, Sendable {
    public var x: Double
    public var y: Double
    public var width: Double
    public var height: Double

    public init(x: Double, y: Double, width: Double, height: Double) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }

    public var center: (x: Double, y: Double) {
        (x + width / 2.0, y + height / 2.0)
    }
}

public struct AXElementInfo: Codable, Equatable, Sendable {
    public var id: String
    public var role: String?
    public var subrole: String?
    public var title: String?
    public var value: String?
    public var description: String?
    public var frame: AXFrame?
    public var enabled: Bool?
    public var focused: Bool?
    public var actions: [String]?
    public var depth: Int
    public var childCount: Int
}

public struct AXSnapshotResult: Codable, Equatable, Sendable {
    public var pid: Int32
    public var appName: String?
    public var bundleID: String?
    public var elements: [AXElementInfo]
    public var truncated: Bool
    public var visited: Int
    public var maxNodes: Int
    public var maxDepth: Int

    enum CodingKeys: String, CodingKey {
        case pid
        case appName = "app_name"
        case bundleID = "bundle_id"
        case elements
        case truncated
        case visited
        case maxNodes = "max_nodes"
        case maxDepth = "max_depth"
    }
}

public enum AXTreeError: Error, LocalizedError, Equatable, Sendable {
    case notTrusted
    case noFrontmostApplication
    case appNotRunning(Int32)

    public var errorDescription: String? {
        switch self {
        case .notTrusted:
            return "Accessibility permission is not granted"
        case .noFrontmostApplication:
            return "No frontmost application is available"
        case .appNotRunning(let pid):
            return "No running application with pid \(pid)"
        }
    }
}

/// Thread-safe element_id -> AXUIElement cache used by ax_press / ax_set_value.
public final class AXElementCache: @unchecked Sendable {
    private let lock = NSLock()
    private var elements: [String: AXUIElement] = [:]
    private var nextID = 1

    public init() {}

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        elements.removeAll()
        nextID = 1
    }

    public func store(_ element: AXUIElement) -> String {
        lock.lock()
        defer { lock.unlock() }
        let id = "e\(nextID)"
        nextID += 1
        elements[id] = element
        return id
    }

    public func element(for id: String) -> AXUIElement? {
        lock.lock()
        defer { lock.unlock() }
        return elements[id]
    }

    public var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return elements.count
    }
}

public enum AXTree {
    public static func snapshot(
        pid: pid_t?,
        maxNodes: Int = 300,
        maxDepth: Int = 8,
        cache: AXElementCache? = nil
    ) throws -> AXSnapshotResult {
        guard AXIsProcessTrusted() else {
            throw AXTreeError.notTrusted
        }

        let targetPID: pid_t
        if let pid {
            targetPID = pid
        } else if let front = NSWorkspace.shared.frontmostApplication {
            targetPID = front.processIdentifier
        } else {
            throw AXTreeError.noFrontmostApplication
        }

        let app = NSRunningApplication(processIdentifier: targetPID)
        if pid != nil, app == nil {
            throw AXTreeError.appNotRunning(targetPID)
        }

        cache?.reset()

        let limit = max(1, min(maxNodes, 5000))
        let depthLimit = max(0, min(maxDepth, 32))
        let root = AXUIElementCreateApplication(targetPID)

        var infos: [AXElementInfo] = []
        var truncated = false
        var visited = 0
        var stack: [(AXUIElement, Int)] = [(root, 0)]

        while let (element, depth) = stack.popLast() {
            if visited >= limit {
                truncated = true
                break
            }
            visited += 1

            let children = children(of: element)
            let info = describe(
                element: element,
                depth: depth,
                childCount: children.count,
                cache: cache
            )
            infos.append(info)

            if depth < depthLimit {
                for child in children.reversed() {
                    stack.append((child, depth + 1))
                }
            } else if !children.isEmpty {
                truncated = true
            }
        }

        return AXSnapshotResult(
            pid: targetPID,
            appName: app?.localizedName,
            bundleID: app?.bundleIdentifier,
            elements: infos,
            truncated: truncated,
            visited: visited,
            maxNodes: limit,
            maxDepth: depthLimit
        )
    }

    static func copyAttribute(_ element: AXUIElement, _ attribute: String) -> CFTypeRef? {
        var value: CFTypeRef?
        let error = AXUIElementCopyAttributeValue(element, attribute as CFString, &value)
        guard error == .success else { return nil }
        return value
    }

    static func children(of element: AXUIElement) -> [AXUIElement] {
        guard let raw = copyAttribute(element, kAXChildrenAttribute) else { return [] }
        if let array = raw as? [AXUIElement] {
            return array
        }
        if let array = raw as? NSArray {
            var result: [AXUIElement] = []
            for item in array {
                let cf = item as CFTypeRef
                if CFGetTypeID(cf) == AXUIElementGetTypeID() {
                    result.append(cf as! AXUIElement)
                }
            }
            return result
        }
        return []
    }

    static func stringAttribute(_ element: AXUIElement, _ attribute: String) -> String? {
        guard let raw = copyAttribute(element, attribute) else { return nil }
        if let string = raw as? String {
            return string
        }
        if let number = raw as? NSNumber {
            return number.stringValue
        }
        return nil
    }

    static func valueString(_ element: AXUIElement) -> String? {
        guard let raw = copyAttribute(element, kAXValueAttribute) else { return nil }
        if let string = raw as? String {
            return string
        }
        if let number = raw as? NSNumber {
            return number.stringValue
        }
        return nil
    }

    public static func frame(of element: AXUIElement) -> AXFrame? {
        guard let posRaw = copyAttribute(element, kAXPositionAttribute),
              let sizeRaw = copyAttribute(element, kAXSizeAttribute) else {
            return nil
        }
        guard CFGetTypeID(posRaw) == AXValueGetTypeID(),
              CFGetTypeID(sizeRaw) == AXValueGetTypeID() else {
            return nil
        }
        var point = CGPoint.zero
        var size = CGSize.zero
        let posValue = unsafeBitCast(posRaw, to: AXValue.self)
        let sizeValue = unsafeBitCast(sizeRaw, to: AXValue.self)
        guard AXValueGetValue(posValue, .cgPoint, &point),
              AXValueGetValue(sizeValue, .cgSize, &size) else {
            return nil
        }
        return AXFrame(
            x: Double(point.x),
            y: Double(point.y),
            width: Double(size.width),
            height: Double(size.height)
        )
    }

    static func actions(of element: AXUIElement) -> [String]? {
        var names: CFArray?
        let error = AXUIElementCopyActionNames(element, &names)
        guard error == .success, let names else { return nil }
        if let array = names as? [String] {
            return array
        }
        return nil
    }

    private static func describe(
        element: AXUIElement,
        depth: Int,
        childCount: Int,
        cache: AXElementCache?
    ) -> AXElementInfo {
        let id = cache?.store(element) ?? ""
        let role = stringAttribute(element, kAXRoleAttribute)
        let subrole = stringAttribute(element, kAXSubroleAttribute)
        let title = stringAttribute(element, kAXTitleAttribute)
        let value = valueString(element)
        let description = stringAttribute(element, kAXDescriptionAttribute)
        let frame = frame(of: element)
        let enabled = (copyAttribute(element, kAXEnabledAttribute) as? Bool)
        let focused = (copyAttribute(element, kAXFocusedAttribute) as? Bool)
        let actions = actions(of: element)

        return AXElementInfo(
            id: id,
            role: role,
            subrole: subrole,
            title: title,
            value: value,
            description: description,
            frame: frame,
            enabled: enabled,
            focused: focused,
            actions: actions,
            depth: depth,
            childCount: childCount
        )
    }
}
