import Foundation
import AppKit
import CoreGraphics
import CoreImage
import CoreMedia
import CoreVideo
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

public enum ImageFormat: String, Equatable, Sendable {
    case png
    case jpeg

    public var mime: String {
        switch self {
        case .png: return "image/png"
        case .jpeg: return "image/jpeg"
        }
    }
}

public struct CaptureOptions: Equatable, Sendable {
    public var displayIndex: Int?
    public var windowID: UInt32?
    public var includeCursor: Bool
    public var path: String?
    public var format: ImageFormat
    public var jpegQuality: Double

    public init(
        displayIndex: Int? = nil,
        windowID: UInt32? = nil,
        includeCursor: Bool = false,
        path: String? = nil,
        format: ImageFormat = .png,
        jpegQuality: Double = 0.8
    ) {
        self.displayIndex = displayIndex
        self.windowID = windowID
        self.includeCursor = includeCursor
        self.path = path
        self.format = format
        self.jpegQuality = jpegQuality
    }
}

public struct CaptureResult: Codable, Equatable, Sendable {
    public var path: String?
    public var base64: String?
    public var mime: String
    public var width: Int
    public var height: Int
    public var display: Int?
    public var windowID: UInt32?

    enum CodingKeys: String, CodingKey {
        case path
        case base64
        case mime
        case width
        case height
        case display
        case windowID = "window_id"
    }
}

public struct StreamOptions: Equatable, Sendable {
    public var displayIndex: Int?
    public var windowID: UInt32?
    public var fps: Double
    public var includeCursor: Bool
    public var format: ImageFormat
    public var jpegQuality: Double

    public init(
        displayIndex: Int? = nil,
        windowID: UInt32? = nil,
        fps: Double = 10,
        includeCursor: Bool = false,
        format: ImageFormat = .jpeg,
        jpegQuality: Double = 0.6
    ) {
        self.displayIndex = displayIndex
        self.windowID = windowID
        self.fps = fps
        self.includeCursor = includeCursor
        self.format = format
        self.jpegQuality = jpegQuality
    }
}

public struct StreamStartResult: Codable, Equatable, Sendable {
    public var streamID: String
    public var fps: Double
    public var width: Int
    public var height: Int
    public var format: String
    public var display: Int?
    public var windowID: UInt32?

    enum CodingKeys: String, CodingKey {
        case streamID = "stream_id"
        case fps
        case width
        case height
        case format
        case display
        case windowID = "window_id"
    }
}

public struct StreamFrame: Codable, Equatable, Sendable {
    public var streamID: String
    public var seq: Int
    public var timestamp: Double
    public var width: Int
    public var height: Int
    public var mime: String
    public var base64: String

    enum CodingKeys: String, CodingKey {
        case streamID = "stream_id"
        case seq
        case timestamp
        case width
        case height
        case mime
        case base64
    }
}

public enum CaptureError: Error, LocalizedError, Equatable, Sendable {
    case permissionDenied
    case noDisplay
    case displayIndexOutOfRange(Int)
    case windowNotFound(UInt32)
    case captureFailed(String)
    case encodingFailed
    case streamFailed(String)
    case streamNotFound(String)
    case noStreams

    public var errorDescription: String? {
        switch self {
        case .permissionDenied:
            return "Screen Recording permission is not granted"
        case .noDisplay:
            return "No shareable display is available"
        case .displayIndexOutOfRange(let index):
            return "Display index \(index) is out of range"
        case .windowNotFound(let id):
            return "Window \(id) not found"
        case .captureFailed(let message):
            return "Capture failed: \(message)"
        case .encodingFailed:
            return "Image encoding failed"
        case .streamFailed(let message):
            return "Stream failed: \(message)"
        case .streamNotFound(let id):
            return "Stream '\(id)' not found"
        case .noStreams:
            return "No active streams"
        }
    }

    public var code: String {
        switch self {
        case .permissionDenied: return "permission_denied"
        case .windowNotFound, .streamNotFound, .noStreams: return "not_found"
        case .displayIndexOutOfRange: return "invalid_request"
        default: return "capture_failed"
        }
    }
}

public enum CaptureCodec {
    public static func encodePNG(_ image: CGImage) -> Data? {
        encode(image, type: UTType.png.identifier as CFString, properties: nil)
    }

    public static func encodeJPEG(_ image: CGImage, quality: Double = 0.8) -> Data? {
        let clamped = max(0.05, min(quality, 1.0))
        let properties: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: clamped
        ]
        return encode(image, type: UTType.jpeg.identifier as CFString, properties: properties as CFDictionary)
    }

    private static func encode(_ image: CGImage, type: CFString, properties: CFDictionary?) -> Data? {
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
            data as CFMutableData,
            type,
            1,
            nil
        ) else {
            return nil
        }
        CGImageDestinationAddImage(destination, image, properties)
        guard CGImageDestinationFinalize(destination) else { return nil }
        return data as Data
    }
}

private enum AsyncBridge {
    static func run<T>(timeout: TimeInterval = 20, _ operation: @escaping () async throws -> T) throws -> T {
        let semaphore = DispatchSemaphore(value: 0)
        var result: Result<T, Error>?
        let lock = NSLock()
        Task.detached(priority: .userInitiated) {
            let outcome: Result<T, Error>
            do {
                outcome = .success(try await operation())
            } catch {
                outcome = .failure(error)
            }
            lock.lock()
            result = outcome
            lock.unlock()
            semaphore.signal()
        }
        if semaphore.wait(timeout: .now() + timeout) == .timedOut {
            throw CaptureError.captureFailed("timed out after \(Int(timeout))s")
        }
        lock.lock()
        let outcome = result
        lock.unlock()
        switch outcome {
        case .success(let value):
            return value
        case .failure(let error):
            throw error
        case .none:
            throw CaptureError.captureFailed("no result")
        }
    }
}

private struct ResolvedSource {
    let filter: SCContentFilter
    let baseWidth: Int
    let baseHeight: Int
    let displayIndex: Int?
    let windowID: UInt32?
}

private enum SourceResolver {
    static func resolve(displayIndex: Int?, windowID: UInt32?) async throws -> ResolvedSource {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)

        if let windowID {
            guard let window = content.windows.first(where: { $0.windowID == windowID }) else {
                throw CaptureError.windowNotFound(windowID)
            }
            let scale = NSScreen.main?.backingScaleFactor ?? 2.0
            let width = max(1, Int((window.frame.width * scale).rounded()))
            let height = max(1, Int((window.frame.height * scale).rounded()))
            let filter = SCContentFilter(desktopIndependentWindow: window)
            return ResolvedSource(
                filter: filter,
                baseWidth: width,
                baseHeight: height,
                displayIndex: nil,
                windowID: windowID
            )
        }

        guard !content.displays.isEmpty else {
            throw CaptureError.noDisplay
        }
        let index = displayIndex ?? 0
        guard index >= 0, index < content.displays.count else {
            throw CaptureError.displayIndexOutOfRange(index)
        }
        let display = content.displays[index]
        let filter = SCContentFilter(display: display, excludingWindows: [])
        return ResolvedSource(
            filter: filter,
            baseWidth: max(1, display.width),
            baseHeight: max(1, display.height),
            displayIndex: index,
            windowID: nil
        )
    }
}

private final class FrameStreamer: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    let id: String
    let fps: Double
    let format: ImageFormat
    let jpegQuality: Double
    let onFrame: (StreamFrame) -> Void
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let stateLock = NSLock()
    private var seq = 0
    private var lastEmit: Double = 0
    private var stopped = false
    var stream: SCStream?

    init(
        id: String,
        fps: Double,
        format: ImageFormat,
        jpegQuality: Double,
        onFrame: @escaping (StreamFrame) -> Void
    ) {
        self.id = id
        self.fps = fps
        self.format = format
        self.jpegQuality = jpegQuality
        self.onFrame = onFrame
    }

    func markStopped() {
        stateLock.lock()
        stopped = true
        stateLock.unlock()
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, sampleBuffer.isValid else { return }

        stateLock.lock()
        let isStopped = stopped
        let now = CACurrentMediaTime()
        let interval = 1.0 / max(fps, 1.0)
        if isStopped || now - lastEmit < interval {
            stateLock.unlock()
            return
        }
        lastEmit = now
        stateLock.unlock()

        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        guard let cgImage = ciContext.createCGImage(ciImage, from: ciImage.extent) else { return }

        let encoded: Data?
        switch format {
        case .png:
            encoded = CaptureCodec.encodePNG(cgImage)
        case .jpeg:
            encoded = CaptureCodec.encodeJPEG(cgImage, quality: jpegQuality)
        }
        guard let encoded else { return }

        stateLock.lock()
        seq += 1
        let currentSeq = seq
        stateLock.unlock()

        let frame = StreamFrame(
            streamID: id,
            seq: currentSeq,
            timestamp: Date().timeIntervalSince1970,
            width: cgImage.width,
            height: cgImage.height,
            mime: format.mime,
            base64: encoded.base64EncodedString()
        )
        onFrame(frame)
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        markStopped()
    }
}

public final class CaptureManager: @unchecked Sendable {
    private let lock = NSLock()
    private var streams: [String: FrameStreamer] = [:]
    private var nextStreamNumber = 1

    public init() {}

    public func capture(_ options: CaptureOptions) throws -> CaptureResult {
        guard CGPreflightScreenCaptureAccess() else {
            throw CaptureError.permissionDenied
        }

        let resolved: ResolvedSource
        let image: CGImage
        do {
            resolved = try AsyncBridge.run {
                try await SourceResolver.resolve(
                    displayIndex: options.displayIndex,
                    windowID: options.windowID
                )
            }
            let configuration = SCStreamConfiguration()
            configuration.width = resolved.baseWidth
            configuration.height = resolved.baseHeight
            configuration.showsCursor = options.includeCursor
            configuration.capturesAudio = false
            configuration.scalesToFit = false
            image = try AsyncBridge.run {
                try await SCScreenshotManager.captureImage(
                    contentFilter: resolved.filter,
                    configuration: configuration
                )
            }
        } catch let error as CaptureError {
            throw error
        } catch {
            throw CaptureError.captureFailed(error.localizedDescription)
        }

        let data: Data?
        switch options.format {
        case .png:
            data = CaptureCodec.encodePNG(image)
        case .jpeg:
            data = CaptureCodec.encodeJPEG(image, quality: options.jpegQuality)
        }
        guard let data else {
            throw CaptureError.encodingFailed
        }

        var savedPath: String?
        if let path = options.path, !path.isEmpty {
            let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
            do {
                try FileManager.default.createDirectory(
                    at: url.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try data.write(to: url, options: .atomic)
            } catch {
                throw CaptureError.captureFailed("failed to write \(url.path): \(error.localizedDescription)")
            }
            savedPath = url.path
        }

        return CaptureResult(
            path: savedPath,
            base64: savedPath == nil ? data.base64EncodedString() : nil,
            mime: options.format.mime,
            width: image.width,
            height: image.height,
            display: resolved.displayIndex,
            windowID: resolved.windowID
        )
    }

    public func startStream(options: StreamOptions, onFrame: @escaping (StreamFrame) -> Void) throws -> StreamStartResult {
        guard CGPreflightScreenCaptureAccess() else {
            throw CaptureError.permissionDenied
        }

        let resolved: ResolvedSource
        do {
            resolved = try AsyncBridge.run {
                try await SourceResolver.resolve(
                    displayIndex: options.displayIndex,
                    windowID: options.windowID
                )
            }
        } catch let error as CaptureError {
            throw error
        } catch {
            throw CaptureError.streamFailed(error.localizedDescription)
        }

        let fps = max(1.0, min(options.fps, 30.0))
        let streamID = "s\(nextStreamNumber)"
        nextStreamNumber += 1

        let streamer = FrameStreamer(
            id: streamID,
            fps: fps,
            format: options.format,
            jpegQuality: options.jpegQuality,
            onFrame: onFrame
        )

        let configuration = SCStreamConfiguration()
        configuration.width = resolved.baseWidth
        configuration.height = resolved.baseHeight
        configuration.showsCursor = options.includeCursor
        configuration.capturesAudio = false
        configuration.scalesToFit = false
        configuration.pixelFormat = kCVPixelFormatType_32BGRA
        configuration.queueDepth = 5
        configuration.minimumFrameInterval = CMTime(
            value: 1,
            timescale: CMTimeScale(Int(fps.rounded()))
        )

        let stream = SCStream(filter: resolved.filter, configuration: configuration, delegate: streamer)
        let sampleQueue = DispatchQueue(label: "thunder.capture.stream.\(streamID)", qos: .userInitiated)
        streamer.stream = stream

        do {
            try AsyncBridge.run {
                try stream.addStreamOutput(streamer, type: .screen, sampleHandlerQueue: sampleQueue)
                try await stream.startCapture()
            }
        } catch let error as CaptureError {
            throw error
        } catch {
            throw CaptureError.streamFailed(error.localizedDescription)
        }

        lock.lock()
        streams[streamID] = streamer
        lock.unlock()

        return StreamStartResult(
            streamID: streamID,
            fps: fps,
            width: resolved.baseWidth,
            height: resolved.baseHeight,
            format: options.format.rawValue,
            display: resolved.displayIndex,
            windowID: resolved.windowID
        )
    }

    @discardableResult
    public func stopStream(id: String?) throws -> Int {
        lock.lock()
        let targets: [FrameStreamer]
        if let id {
            guard let streamer = streams[id] else {
                lock.unlock()
                throw CaptureError.streamNotFound(id)
            }
            targets = [streamer]
            streams.removeValue(forKey: id)
        } else {
            if streams.isEmpty {
                lock.unlock()
                throw CaptureError.noStreams
            }
            targets = Array(streams.values)
            streams.removeAll()
        }
        lock.unlock()

        for streamer in targets {
            streamer.markStopped()
            if let stream = streamer.stream {
                do {
                    try AsyncBridge.run(timeout: 8) {
                        try await stream.stopCapture()
                    }
                } catch {
                    // Best effort: stream is already removed from the registry.
                }
            }
        }
        return targets.count
    }

    public func stopAllStreams() {
        _ = try? stopStream(id: nil)
    }

    public var activeStreamCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return streams.count
    }
}
