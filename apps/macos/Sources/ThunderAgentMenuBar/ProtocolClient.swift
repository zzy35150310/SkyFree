import Foundation

/// 最小本地协议客户端占位实现。
/// 后续可替换为连接 `native/` 中 `thunder-agentd` 的 Unix socket / XPC 客户端。
protocol AgentProtocolClient {
    func send(_ event: ProtocolEvent)
}

enum ProtocolEvent: Equatable {
    case stateChanged(AgentStatus)
    case confirmRequested(ConfirmRequest)
    case budgetUpdated(CostState)
    case error(String)
}

/// 本地占位客户端：解析来自侧车的 JSON 行，并回传确认结果到标准输出。
final class LocalProtocolClient: AgentProtocolClient {
    var onEvent: ((ProtocolEvent) -> Void)?

    func send(_ event: ProtocolEvent) {
        switch event {
        case .stateChanged(let status):
            emit(["type": "state_changed", "status": status.rawValue])
        case .confirmRequested(let request):
            emit([
                "type": "confirm_requested",
                "action_id": request.id.uuidString,
                "summary": request.actionSummary,
                "input": request.inputText
            ])
        case .budgetUpdated(let cost):
            emit([
                "type": "budget_updated",
                "steps": cost.steps,
                "max_steps": cost.maxSteps,
                "tokens": cost.totalTokens,
                "estimated_cost_cny": cost.estimatedCostCNY
            ])
        case .error(let message):
            emit(["type": "error", "message": message])
        }
    }

    func decode(line: String) -> ProtocolEvent? {
        guard let data = line.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = object["type"] as? String else {
            return nil
        }

        switch type {
        case "state_changed":
            guard let raw = object["status"] as? String,
                  let status = AgentStatus(rawValue: raw) else { return nil }
            return .stateChanged(status)
        case "confirm_requested":
            let summary = object["summary"] as? String ?? "未知敏感动作"
            let input = object["input"] as? String ?? ""
            return .confirmRequested(ConfirmRequest(actionSummary: summary, inputText: input))
        case "budget_updated":
            let cost = CostState(
                steps: object["steps"] as? Int ?? 0,
                maxSteps: object["max_steps"] as? Int ?? 25,
                inputTokens: object["input_tokens"] as? Int ?? 0,
                outputTokens: object["output_tokens"] as? Int ?? 0,
                estimatedCostCNY: object["estimated_cost_cny"] as? Double ?? 0
            )
            return .budgetUpdated(cost)
        case "error":
            return .error(object["message"] as? String ?? "unknown error")
        default:
            return nil
        }
    }

    private func emit(_ payload: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
              let line = String(data: data, encoding: .utf8) else { return }
        FileHandle.standardOutput.write(Data((line + "\n").utf8))
    }
}
