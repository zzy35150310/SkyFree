from pathlib import Path

from services.agent import chat as chat_mod


def test_canned_replies():
    assert "SkyFree" in chat_mod._canned("你是谁")
    assert "不客气" in chat_mod._canned("谢谢")


def test_history_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(chat_mod, "HISTORY_DIR", tmp_path)
    chat_mod._save_history("t", [{"role": "user", "content": "hi"}])
    assert chat_mod._load_history("t") == [{"role": "user", "content": "hi"}]
    chat_mod.clear_history("t")
    assert chat_mod._load_history("t") == []


def test_chat_falls_back_to_canned_when_llm_unavailable(monkeypatch):
    import asyncio

    async def boom(self, messages, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(chat_mod.LLMClient, "complete", boom, raising=False)
    monkeypatch.setenv("SKYFREE_DISABLE_CONFIG", "1")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    result = asyncio.run(chat_mod.chat("你好", use_history=False))
    assert result["ok"] is True
    assert result["reply"]
