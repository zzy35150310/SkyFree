"""Policy engine and prompt-injection defense for Thunder Agent.

Public API for orchestrator integration::

    from services.agent.policy import (
        ActionRequest, PolicyEngine, RiskLevel, Decision,
        isolate_untrusted, detect_injection_signals, TaintTracker,
        ConfirmManager, payload_hash, AuditLogger, verify_chain,
    )

    engine = PolicyEngine()                      # loads rules.default.json
    decision = engine.evaluate(action_request)   # Decision(level, rule_id, ...)
"""
from .audit import AuditLogger, AuditVerifyResult, redact, verify_chain
from .confirm import (
    ConfirmError,
    ConfirmManager,
    ConfirmRequest,
    ConfirmState,
    TokenError,
    payload_hash,
    verify_confirm_token,
)
from .engine import (
    CODE_RULES,
    SINK_ACTIONS,
    ActionRequest,
    Decision,
    PolicyEngine,
    RiskLevel,
    RuleLoadError,
    TargetInfo,
)
from .injection import (
    DEFAULT_MAX_LEN,
    InjectionSignal,
    IsolatedContent,
    SinkVerdict,
    TaintTracker,
    detect_injection_signals,
    evaluate_untrusted_content,
    has_injection_signals,
    isolate_untrusted,
    is_sink_action,
    sanitize_text,
)

__all__ = [
    "ActionRequest",
    "AuditLogger",
    "AuditVerifyResult",
    "CODE_RULES",
    "ConfirmError",
    "ConfirmManager",
    "ConfirmRequest",
    "ConfirmState",
    "Decision",
    "DEFAULT_MAX_LEN",
    "InjectionSignal",
    "IsolatedContent",
    "PolicyEngine",
    "RiskLevel",
    "RuleLoadError",
    "SINK_ACTIONS",
    "SinkVerdict",
    "TaintTracker",
    "TargetInfo",
    "TokenError",
    "detect_injection_signals",
    "evaluate_untrusted_content",
    "has_injection_signals",
    "isolate_untrusted",
    "is_sink_action",
    "payload_hash",
    "redact",
    "sanitize_text",
    "verify_chain",
    "verify_confirm_token",
]
