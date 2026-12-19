import Foundation
import ThunderCore

struct StandardErrorStream: TextOutputStream {
    mutating func write(_ string: String) {
        if let data = string.data(using: .utf8) {
            FileHandle.standardError.write(data)
        }
    }
}

var standardError = StandardErrorStream()

func printJSON(_ object: [String: Any]) {
    if let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]),
       let text = String(data: data, encoding: .utf8) {
        print(text)
    }
}

func errorJSON(_ error: VoiceError) -> [String: Any] {
    var object: [String: Any] = ["ok": false, "code": error.code, "message": error.message]
    if let guidance = error.guidance { object["guidance"] = guidance }
    return object
}

func usage() -> String {
    """
    thunder-voice — 本地语音识别工具（macOS Speech framework）

    用法:
      thunder-voice status [--json]
      thunder-voice transcribe --file <音频文件> [--locale zh-CN] [--json]
      thunder-voice listen [--seconds 3] [--stop-file <路径>] [--partial-file <路径>] [--max-seconds 30] [--locale zh-CN] [--json]
          --stop-file    该文件出现时立即结束录音（长按说话：按下启动，松手创建该文件）
          --partial-file 实时把已识别的半成品文本写入该文件，供界面显示"正在听…"
    """
}

var stopRequestedFlag: Int32 = 0
signal(SIGTERM) { _ in stopRequestedFlag = 1 }
signal(SIGINT) { _ in stopRequestedFlag = 1 }

let args = Array(CommandLine.arguments.dropFirst())
guard let command = args.first, command != "--help", command != "-h" else {
    print(usage())
    exit(0)
}

func option(_ name: String) -> String? {
    guard let index = args.firstIndex(of: name), index + 1 < args.count else { return nil }
    return args[index + 1]
}

func hasFlag(_ name: String) -> Bool {
    args.contains(name)
}

let jsonMode = hasFlag("--json")
let locale = option("--locale") ?? "zh-CN"

switch command {
case "status", "permissions":
    let request = hasFlag("--request")
    let snapshot = VoiceService().permissions(request: request)
    let payload: [String: Any] = [
        "ok": true,
        "speech": snapshot.speech.rawValue,
        "microphone": snapshot.microphone.rawValue,
        "speech_settings_command": VoicePermissions.speechSettingsCommand,
        "microphone_settings_command": VoicePermissions.microphoneSettingsCommand
    ]
    if jsonMode {
        printJSON(payload)
    } else {
        print("语音识别权限: \(snapshot.speech.rawValue)")
        print("麦克风权限:   \(snapshot.microphone.rawValue)")
        if snapshot.speech != .granted {
            print("引导: \(VoicePermissions.speechGuidance)")
        }
        if snapshot.microphone != .granted {
            print("引导: \(VoicePermissions.microphoneGuidance)")
        }
    }
    exit(0)

case "transcribe":
    guard let path = option("--file") else {
        print(usage(), to: &standardError)
        exit(64)
    }
    let url = URL(fileURLWithPath: path)
    let timeout = TimeInterval(option("--timeout") ?? "30") ?? 30
    do {
        let text = try SpeechFileTranscriber.transcribe(fileURL: url, locale: locale, timeout: timeout)
        if jsonMode {
            printJSON(["ok": true, "text": text, "locale": locale, "source": "file"])
        } else {
            print(text)
        }
        exit(0)
    } catch let error as VoiceError {
        if jsonMode { printJSON(errorJSON(error)) } else {
            print("错误[\(error.code)]: \(error.message)", to: &standardError)
            if let guidance = error.guidance { print("引导: \(guidance)", to: &standardError) }
        }
        exit(error.code == "permission_denied" ? 2 : 3)
    } catch {
        let voiceError = VoiceError(code: "recognition_failed", message: error.localizedDescription)
        if jsonMode { printJSON(errorJSON(voiceError)) } else {
            print("错误: \(error.localizedDescription)", to: &standardError)
        }
        exit(3)
    }

case "listen":
    let seconds = TimeInterval(option("--seconds") ?? "3") ?? 3
    let maxSeconds = TimeInterval(option("--max-seconds") ?? "") ?? max(seconds, 30)
    let stopFile = option("--stop-file")
    let partialFile = option("--partial-file")
    func writePartial(_ text: String) {
        guard let partialFile else { return }
        try? text.write(toFile: partialFile, atomically: true, encoding: .utf8)
    }
    let live = LiveSpeechRecognizer()
    do {
        try live.start(locale: locale, onPartial: { text in
            writePartial(text)
            if !jsonMode {
                print("… \(text)", to: &standardError)
            }
        }, onFinal: { text in
            if !jsonMode {
                print("✓ \(text)", to: &standardError)
            }
        })
    } catch let error as VoiceError {
        if jsonMode { printJSON(errorJSON(error)) } else {
            print("错误[\(error.code)]: \(error.message)", to: &standardError)
            if let guidance = error.guidance { print("引导: \(guidance)", to: &standardError) }
        }
        exit(error.code == "permission_denied" ? 2 : 3)
    } catch {
        let voiceError = VoiceError(code: "no_audio", message: error.localizedDescription)
        if jsonMode { printJSON(errorJSON(voiceError)) } else {
            print("错误: \(error.localizedDescription)", to: &standardError)
        }
        exit(3)
    }
    if stopFile != nil {
        // Push-to-talk: record until the controller creates the stop file,
        // the process receives SIGTERM/SIGINT, or max-seconds elapses.
        let deadline = Date().addingTimeInterval(max(0.2, maxSeconds))
        while Date() < deadline {
            if FileManager.default.fileExists(atPath: stopFile ?? "") { break }
            if stopRequestedFlag != 0 { break }
            RunLoop.current.run(until: Date().addingTimeInterval(0.03))
        }
    } else {
        RunLoop.current.run(until: Date().addingTimeInterval(max(0.1, seconds)))
    }
    let text = live.stop(timeout: 2.0)
    if let failure = live.lastError {
        if jsonMode {
            var object = errorJSON(failure)
            object["text"] = text
            printJSON(object)
        } else {
            print("错误[\(failure.code)]: \(failure.message)", to: &standardError)
        }
        exit(failure.code == "permission_denied" ? 2 : 3)
    }
    if jsonMode {
        printJSON(["ok": true, "text": text, "locale": locale, "source": "microphone"])
    } else {
        print(text)
    }
    exit(0)

default:
    print(usage(), to: &standardError)
    exit(64)
}
