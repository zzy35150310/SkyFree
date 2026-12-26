import Foundation

enum SkyFreeConfig {
    static var appSupportDir: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        return base.appendingPathComponent("SkyFree", isDirectory: true)
    }

    static var configFile: URL { appSupportDir.appendingPathComponent("config.json") }

    static var reverseProxyConfigFile: URL {
        if let env = ProcessInfo.processInfo.environment["SKYFREE_PROXY_CONFIG"], !env.isEmpty {
            return URL(fileURLWithPath: (env as NSString).expandingTildeInPath)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Desktop/一切皆可反代/config.json")
    }

    private static func loadConfigObject() -> [String: Any] {
        guard let data = try? Data(contentsOf: configFile),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return [:]
        }
        return obj
    }

    @discardableResult
    private static func saveConfigObject(_ obj: [String: Any]) -> Bool {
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

    static func deepSeekAPIKey() -> String {
        if let env = ProcessInfo.processInfo.environment["DEEPSEEK_API_KEY"], !env.isEmpty {
            return env.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if let key = loadConfigObject()["deepseek_api_key"] as? String, !key.isEmpty {
            return key.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return ""
    }

    @discardableResult
    static func saveDeepSeekAPIKey(_ key: String) -> Bool {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        var obj = loadConfigObject()
        obj["deepseek_api_key"] = trimmed
        return saveConfigObject(obj)
    }

    // MARK: - Chat provider / local reverse proxy (一切皆可反代)

    static func chatProvider() -> String {
        if let env = ProcessInfo.processInfo.environment["SKYFREE_CHAT_PROVIDER"], !env.isEmpty {
            return env.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if let value = loadConfigObject()["chat_provider"] as? String, !value.isEmpty {
            return value.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return "auto"
    }

    @discardableResult
    static func saveChatProvider(_ provider: String) -> Bool {
        var obj = loadConfigObject()
        obj["chat_provider"] = provider.trimmingCharacters(in: .whitespacesAndNewlines)
        return saveConfigObject(obj)
    }

    static func localProxySettings() -> (baseURL: String, apiKey: String, model: String) {
        let env = ProcessInfo.processInfo.environment
        var base = (env["SKYFREE_PROXY_BASE_URL"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        var key = (env["SKYFREE_PROXY_API_KEY"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        var model = (env["SKYFREE_PROXY_MODEL"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)

        let cfg = loadConfigObject()
        if base.isEmpty, let value = cfg["proxy_base_url"] as? String { base = value.trimmingCharacters(in: .whitespacesAndNewlines) }
        if key.isEmpty, let value = cfg["proxy_api_key"] as? String { key = value.trimmingCharacters(in: .whitespacesAndNewlines) }
        if model.isEmpty, let value = cfg["proxy_model"] as? String { model = value.trimmingCharacters(in: .whitespacesAndNewlines) }

        if base.isEmpty || key.isEmpty,
           let data = try? Data(contentsOf: reverseProxyConfigFile),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            var host = (obj["host"] as? String) ?? "127.0.0.1"
            if host == "0.0.0.0" || host == "::" { host = "127.0.0.1" }
            let port = (obj["port"] as? Int) ?? 9411
            if base.isEmpty { base = "http://\(host):\(port)/v1" }
            if key.isEmpty, let value = obj["api_key"] as? String {
                key = value.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }

        if base.isEmpty { base = "http://127.0.0.1:9411/v1" }
        while base.hasSuffix("/") { base.removeLast() }
        if !base.hasSuffix("/v1") { base += "/v1" }
        if model.isEmpty { model = "doubao-work" }
        return (base, key, model)
    }

    static func testLocalProxy() async -> (ok: Bool, message: String) {
        let settings = localProxySettings()
        guard let url = URL(string: settings.baseURL + "/models") else {
            return (false, "反代地址无效")
        }
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.timeoutInterval = 5
        if !settings.apiKey.isEmpty {
            request.setValue("Bearer \(settings.apiKey)", forHTTPHeaderField: "Authorization")
        }
        do {
            let (_, response) = try await URLSession.shared.data(for: request)
            if let http = response as? HTTPURLResponse {
                if http.statusCode == 200 {
                    return (true, L10n.t("反代连接成功（模型：\(settings.model)）", "Local proxy connected (model: \(settings.model))"))
                }
                if http.statusCode == 401 {
                    return (false, L10n.t("反代 Key 错误（HTTP 401）", "Proxy key rejected (HTTP 401)"))
                }
                return (false, "HTTP \(http.statusCode)")
            }
            return (false, L10n.t("未知响应", "Unknown response"))
        } catch {
            return (false, L10n.t("反代服务未启动或无法连接：\(settings.baseURL)", "Proxy service not reachable: \(settings.baseURL)"))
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