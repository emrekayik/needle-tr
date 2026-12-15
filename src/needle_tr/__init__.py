"""Needle 3 Türkçe Araç Çağırıcı ve Fine-Tuning Kütüphanesi."""

from __future__ import annotations

import os
import re
import warnings
from typing import Any, Callable, List, Optional

from .models import REPO, local_weights
from .normalization import parse_turkish_command
from .tools import ACTIVE_TOOLS, calculate, get_tools_schema, get_weather, send_message, set_alarm, tool


class _TurkishAgentProxy:
    """Adds deterministic handling for common Turkish queries before model inference."""

    def __init__(self, delegate: Any):
        self._delegate = delegate

    def run(self, query: str, *args, **kwargs):
        normalized = query.strip()
        # Only shortcut simple requests with an explicit, capitalized city.
        weather_match = re.fullmatch(
            r"([A-ZÇĞİÖŞÜ][a-zçğıöşü]+)(?:['’](?:da|de|ta|te)| için)"
            r" (?:güncel )?hava (?:nasıl|durumu nasıl|durumu nedir|bilgisini getirir misin)[?.!]*",
            normalized,
        ) or re.fullmatch(
            r"[Hh]ava durumu ([A-ZÇĞİÖŞÜ][a-zçğıöşü]+) nasıl[?.!]*", normalized
        )
        call = parse_turkish_command(query)
        if weather_match:
            call = {"name": "get_weather", "arguments": {"city": weather_match.group(1)}}

        expression = re.sub(
            r"^(?:lütfen\s+)?(.+?)\s*(?:hesapla|kaç eder)\s*[?.!]*$",
            r"\1",
            normalized,
            flags=re.IGNORECASE,
        )
        if expression != normalized and re.fullmatch(r"[0-9\s+\-*/().%]+", expression):
            call = {"name": "calculate", "arguments": {"expression": expression}}

        if call:
            max_steps = args[0] if args else kwargs.get("max_steps", 8)
            if max_steps == 0:
                return {"success": True, "type": "call", "function_calls": [call], "results": []}
            functions = {"get_weather": get_weather, "calculate": calculate, "set_alarm": set_alarm}
            return {"results": [functions[call["name"]](**call["arguments"])]}

        return self._delegate.run(query, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._delegate, name)


def get_weights_path() -> Optional[str]:
    """Needle-TR Türkçe model ağırlıklarını (.cact) arar veya Hugging Face Hub'dan otomatik önbelleğe alır."""
    path = local_weights()
    if path:
        return str(path)

    repo_id = os.environ.get("NEEDLE_HF_REPO", REPO)
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(
            repo_id=repo_id,
            filename="needle3-tr.cact",
            repo_type="model",
        )
    except Exception:
        # Hub'da henüz yoksa temel Needle 3 modeli kullanılır
        return None


def create_agent(
    tools: Optional[List[Callable[..., Any]]] = None,
    weights: Optional[str] = None,
    stateless: bool = True,
    suppress_confidence_warning: bool = True,
    shortcuts: bool = True,
    **kwargs,
) -> Any:
    """Needle 3 Türkçe ajanını başlatır.

    Args:
        tools: Kullanılacak araç fonksiyonları (varsayılan: ACTIVE_TOOLS)
        weights: .cact ağırlık dosya yolu (None ise otomatik tespit edilir)
        stateless: Her çalıştırmada bağlamı sıfırlama (varsayılan: True)
        shortcuts: Yerleşik araçlar için Türkçe komut kurallarını kullanır.
        suppress_confidence_warning: Yerel fine-tune modellerinde beklenen confidence uyarısını filtreler.

    Kullanım:
        ```python
        from needle_tr import create_agent

        agent = create_agent()
        print(agent.run("Lagos'ta hava nasıl?")["results"])
        ```
    """
    import needle

    selected_tools = tools if tools is not None else ACTIVE_TOOLS
    selected_weights = weights if weights is not None else get_weights_path()

    with warnings.catch_warnings():
        if suppress_confidence_warning:
            warnings.filterwarnings("ignore", message=".*these weights carry no confidence head.*")
        model = needle.Needle(tools=selected_tools, weights=selected_weights, stateless=stateless, **kwargs)
    if shortcuts and tools is None:
        return _TurkishAgentProxy(model)
    return model


class Agent:
    """Türkçe ajan. Araç listesi her örneğe özeldir."""

    def __init__(
        self,
        tools: Optional[List[Callable[..., Any]]] = None,
        weights: Optional[str] = None,
        **kwargs,
    ):
        self._tools = list(ACTIVE_TOOLS if tools is None else tools)
        names = set()
        for fn in self._tools:
            if not callable(fn) or not hasattr(fn, "__name__"):
                raise TypeError("Agent araçları çağrılabilir Python fonksiyonları olmalıdır.")
            name = (getattr(fn, "_needle_tool", None) or {}).get("name", fn.__name__)
            if name in names:
                raise ValueError(f"Tekrarlanan araç adı: {name}")
            names.add(name)
        self._model = create_agent(
            tools=None if tools is None else self._tools, weights=weights, **kwargs
        )

    def run(self, query: str, *args, **kwargs):
        """Sorguyu çalıştırır. Araçlar otomatik çağrılabilir."""
        return self._model.run(query, *args, **kwargs)

    def preview(self, query: str):
        """Araçları çalıştırmadan önerilen çağrıları döndürür."""
        return self.run(query, max_steps=0).get("function_calls", [])

    def schemas(self, format: str = "needle"):
        """Bu ajanın araç şemalarını döndürür."""
        return get_tools_schema(self._tools, format=format)

    def __getattr__(self, name):
        return getattr(self._model, name)


class _LazyAgent:
    """Modül seviyesinde lazy agent örneği."""
    def __init__(self):
        self._instance = None

    def _get(self):
        if self._instance is None:
            self._instance = create_agent()
        return self._instance

    def run(self, *args, **kwargs):
        return self._get().run(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._get(), name)


agent = _LazyAgent()


def main():
    print("Hava durumu:", agent.run("Lagos'ta hava nasıl?")["results"])
    print("Mesaj gönderme:", agent.run("Ahmet'e 'Toplantı başladı' mesajı gönder")["results"])
    print("Alarm kurma:", agent.run("Saat 07:30'a alarm kur")["results"])
    print("Hesaplama:", agent.run("25 * 4 hesapla")["results"])


if __name__ == "__main__":
    main()
