import Foundation
import ThunderAgentCore

/// Headless CLI self-test: `ThunderAgentMenuBar --selftest` or `--demo`.
enum HeadlessSelfTest {
    static func runIfRequested() {
        let args = CommandLine.arguments
        let isDemo = args.contains("--demo")
        guard args.contains("--selftest") || isDemo else { return }
        exit(run(runDemo: isDemo))
    }

    static func run(runDemo: Bool) -> Int32 {
        guard let binary = DaemonBinaryLocator.resolve() else {
            print("[selftest] FAIL: 未找到 thunder-agentd")
            return 1
        }
        print("[selftest] daemon=\(binary.path)")
        let client = DaemonClient(
            configuration: DaemonClientConfiguration(
                binaryURL: binary,
                requestTimeout: 8,
                autoRestart: false
            ),
            callbackQueue: DispatchQueue(label: "com.thunderagent.selftest")
        )
        client.onLog = { print("[daemon] \($0)") }
        client.start()

        let semaphore = DispatchSemaphore(value: 0)
        var exitCode: Int32 = 0
        Task {
            defer {
                client.stop()
                semaphore.signal()
            }
            do {
                let pong = try await withRetry { try await client.ping() }
                print("[selftest] ping ok: \(pong)")
                let permissions = try await withRetry { try await client.fetchPermissions() }
                print("[selftest] permissions: accessibility=\(permissions.accessibility.rawValue) screen=\(permissions.screenRecording.rawValue) mic=\(permissions.microphone.rawValue)")
                if runDemo {
                    for action in DemoTasks.demoActions {
                        print("[selftest] exec \(DemoTasks.describe(action))")
                        let outcome = try await client.exec(action: action)
                        print("[selftest] outcome: \(outcome)")
                    }
                }
                print("[selftest] PASS")
            } catch {
                print("[selftest] FAIL: \(error.localizedDescription)")
                exitCode = 2
            }
        }
        semaphore.wait()
        return exitCode
    }

    private static func withRetry<T>(
        attempts: Int = 30,
        delayMs: UInt64 = 100,
        _ body: () async throws -> T
    ) async throws -> T {
        var lastError: Error = DaemonClientError.notRunning
        for _ in 0..<attempts {
            do {
                return try await body()
            } catch let error as DaemonClientError {
                lastError = error
                if case .notRunning = error {
                    try? await Task.sleep(nanoseconds: delayMs * 1_000_000)
                    continue
                }
                throw error
            }
        }
        throw lastError
    }
}
