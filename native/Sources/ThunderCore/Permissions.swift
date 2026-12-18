import Foundation
import ApplicationServices
import AVFoundation
import CoreGraphics

public enum PermissionState: String, Codable, Equatable, Sendable {
    case granted
    case denied
    case notDetermined = "not_determined"
    case restricted
    case unknown
}

public struct PermissionSnapshot: Codable, Equatable, Sendable {
    public var accessibility: PermissionState
    public var screenRecording: PermissionState
    public var microphone: PermissionState
    public var inputMonitoring: PermissionState
    public var postEvents: PermissionState

    enum CodingKeys: String, CodingKey {
        case accessibility
        case screenRecording = "screen_recording"
        case microphone
        case inputMonitoring = "input_monitoring"
        case postEvents = "post_events"
    }

    public init(
        accessibility: PermissionState,
        screenRecording: PermissionState,
        microphone: PermissionState,
        inputMonitoring: PermissionState,
        postEvents: PermissionState
    ) {
        self.accessibility = accessibility
        self.screenRecording = screenRecording
        self.microphone = microphone
        self.inputMonitoring = inputMonitoring
        self.postEvents = postEvents
    }

    public var allGranted: Bool {
        accessibility == .granted && screenRecording == .granted && postEvents == .granted
    }
}

public enum Permissions {
    /// Checks Accessibility trust. With `prompt: true` macOS shows the TCC prompt.
    public static func accessibilityStatus(prompt: Bool = false) -> PermissionState {
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        let options = [key: prompt] as CFDictionary
        return AXIsProcessTrustedWithOptions(options) ? .granted : .denied
    }

    public static func screenRecordingStatus() -> PermissionState {
        CGPreflightScreenCaptureAccess() ? .granted : .denied
    }

    /// Requests Screen Recording permission (shows system prompt / adds to list).
    public static func requestScreenRecording() -> PermissionState {
        if CGPreflightScreenCaptureAccess() { return .granted }
        return CGRequestScreenCaptureAccess() ? .granted : .denied
    }

    public static func microphoneStatus() -> PermissionState {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            return .granted
        case .denied:
            return .denied
        case .restricted:
            return .restricted
        case .notDetermined:
            return .notDetermined
        @unknown default:
            return .unknown
        }
    }

    public static func requestMicrophone(timeout: TimeInterval = 8) -> PermissionState {
        let status = microphoneStatus()
        guard status == .notDetermined else { return status }
        let semaphore = DispatchSemaphore(value: 0)
        var granted = false
        AVCaptureDevice.requestAccess(for: .audio) { allowed in
            granted = allowed
            semaphore.signal()
        }
        if semaphore.wait(timeout: .now() + timeout) == .timedOut {
            return microphoneStatus()
        }
        return granted ? .granted : .denied
    }

    public static func inputMonitoringStatus() -> PermissionState {
        CGPreflightListenEventAccess() ? .granted : .denied
    }

    public static func postEventsStatus() -> PermissionState {
        CGPreflightPostEventAccess() ? .granted : .denied
    }

    public static func snapshot(request: Bool = false) -> PermissionSnapshot {
        let accessibility = accessibilityStatus(prompt: request)
        let screenRecording = request ? requestScreenRecording() : screenRecordingStatus()
        let microphone = request ? requestMicrophone() : microphoneStatus()
        return PermissionSnapshot(
            accessibility: accessibility,
            screenRecording: screenRecording,
            microphone: microphone,
            inputMonitoring: inputMonitoringStatus(),
            postEvents: postEventsStatus()
        )
    }
}
