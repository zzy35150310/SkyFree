import Foundation

enum SkyFreeConfig {
    static var appSupportDir: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        return base.appendingPathComponent("SkyFree", isDirectory: true)
    }

    static var configFile: URL { appSupportDir.appendingPathComponent("config.json") }

    static func deepSeekAPIKey() -> String {
        if let env = ProcessInfo.processInfo.environment["DEEPSEEK_API_KEY"], !env.isEmpty {
            return env.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard let data = try? Data(contentsOf: configFile),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return ""
        }
        if let key = obj["deepseek_api_key"] as? String, !key.isEmpty {
            return key.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return ""
    }

    @discardableResult
    static func saveDeepSeekAPIKey(_ key: String) -> Bool {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        var obj: [String: Any] = [:]
        if let data = try? Data(contentsOf: configFile),
           let existing = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            obj = existing
        }
        obj["deepseek_api_key"] = trimmed
        do {
            try FileManager.default.createDirectory(at: appSupportDir, withIntermediateDirectories: true)
            let data = try JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: configFile, options: [.atomic])
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: configFile.path)
            return true
        } catch {
            return false
        }
    }

    static func testDeepSeekKey(_ key: String) async -> (ok: Bool, message: String) {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return (false, L10n.t("请先填写 API Key", "Enter an API key first")) }
        guard let url = URL(string: "https://api.deepseek.com/v1/models") else {
            return (false, "bad url")
        }
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.timeoutInterval = 15
        request.setValue("Bearer \(trimmed)", forHTTPHeaderField: "Authorization")
        do {
            let (_, response) = try await URLSession.shared.data(for: request)
            if let http = response as? HTTPURLResponse {
                if http.statusCode == 200 {
                    return (true, L10n.t("连接成功", "Connected"))
                }
                return (false, "HTTP \(http.statusCode)")
            }
            return (false, L10n.t("未知响应", "Unknown response"))
        } catch {
            return (false, error.localizedDescription)
        }
    }
}
