import Foundation
import SwiftUI

enum AppLanguage: String, CaseIterable, Identifiable, Sendable {
    case chinese = "zh"
    case english = "en"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .chinese: return "中文"
        case .english: return "English"
        }
    }
}

/// Lightweight localization: Chinese by default (matching the user's machine),
/// switchable to English for open-source distribution.
enum L10n {
    private static let defaultsKey = "SkyFreeLanguage"

    static var language: AppLanguage {
        if let env = ProcessInfo.processInfo.environment["SKYFREE_LANG"]?.lowercased() {
            if env.hasPrefix("en") { return .english }
            if env.hasPrefix("zh") { return .chinese }
        }
        if let saved = UserDefaults.standard.string(forKey: defaultsKey),
           let lang = AppLanguage(rawValue: saved) {
            return lang
        }
        if let preferred = UserDefaults.standard.stringArray(forKey: "AppleLanguages")?.first?.lowercased() {
            if preferred.hasPrefix("en") { return .english }
            return .chinese
        }
        return .chinese
    }

    static func setLanguage(_ language: AppLanguage) {
        UserDefaults.standard.set(language.rawValue, forKey: defaultsKey)
    }

    static func t(_ zh: String, _ en: String) -> String {
        language == .english ? en : zh
    }
}

extension String {
    /// Localized helper: `L("中文", "English")`.
    static func L(_ zh: String, _ en: String) -> String {
        L10n.t(zh, en)
    }
}
