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


def test_chat_uses_local_proxy_when_selected(monkeypatch):
    import asyncio

    captured = {}

    async def fake_complete(self, messages, **kwargs):
        from services.agent.llm import LLMResponse

        captured["provider"] = self.config.provider
        captured["base_url"] = self.config.base_url
        captured["model"] = self.config.model
        captured["api_key"] = self.config.api_key
        return LLMResponse(content="来自反代的回答", model=self.config.model)

    monkeypatch.setattr(chat_mod.LLMClient, "complete", fake_complete, raising=False)
    monkeypatch.setenv("SKYFREE_CHAT_PROVIDER", "local_proxy")
    monkeypatch.setenv("SKYFREE_DISABLE_CONFIG", "1")
    monkeypatch.setenv("SKYFREE_PROXY_BASE_URL", "http://127.0.0.1:9411")
    monkeypatch.setenv("SKYFREE_PROXY_API_KEY", "sk-local-test")
    monkeypatch.setenv("SKYFREE_PROXY_MODEL", "doubao-work")
    result = asyncio.run(chat_mod.chat("你好", use_history=False, provider="local_proxy"))
    assert result["model"] == "local_proxy"
    assert result["reply"] == "来自反代的回答"
    assert captured == {
        "provider": "local_proxy",
        "base_url": "http://127.0.0.1:9411/v1",
        "model": "doubao-work",
        "api_key": "sk-local-test",
    }


def test_local_proxy_settings_reads_reverse_proxy_config(tmp_path, monkeypatch):
    from services.agent import credentials

    proxy_cfg = tmp_path / "config.json"
    proxy_cfg.write_text('{"host":"0.0.0.0","port":9411,"api_key":"sk-from-proxy"}', encoding="utf-8")
    monkeypatch.setenv("SKYFREE_DISABLE_CONFIG", "1")
    monkeypatch.delenv("SKYFREE_PROXY_BASE_URL", raising=False)
    monkeypatch.delenv("SKYFREE_PROXY_API_KEY", raising=False)
    monkeypatch.delenv("SKYFREE_PROXY_MODEL", raising=False)
    monkeypatch.setenv("SKYFREE_PROXY_CONFIG", str(proxy_cfg))
    settings = credentials.load_local_proxy_settings()
    assert settings == {
        "base_url": "http://127.0.0.1:9411/v1",
        "api_key": "sk-from-proxy",
        "model": "doubao-work",
    }
