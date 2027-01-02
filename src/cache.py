"""调用缓存：相同入参直接命中，重复实验不重复花钱。

设计要点（2026-01-02 修订，针对评审意见）：
1. 只有「影响模型输出语义」的参数进入 key 白名单；timeout / 重试 / api_key 等不进 key，
   避免「只是改了超时」就缓存未命中、白花钱。
2. model 在 cached_chat 内解析为最终值后再哈希，避免 LLM_MODEL 环境变量漂移导致错配。
3. key = sha1(namespace + 规范化请求)，namespace 作为哈希输入而非字符串拼接，消除歧义。
4. 采样类调用（temperature>0 且需要多样性，如自一致性）请传 use_cache=False，
   否则第一次采样结果会被固化，悄悄改变实验性质。
5. 写盘失败只警告、不中断实验；读取到结构异常条目按未命中处理并顺手清理。

落盘为单个 JSON 文件（原子替换写入）。上千条量级够用；
若日后需要多进程并行或上万条，再迁移到 SQLite（接口不变）。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time

try:
    from .llm import chat, LLMError
except ImportError:  # 允许 `python cache.py` 的脚本式运行
    from llm import chat, LLMError  # type: ignore

log = logging.getLogger(__name__)

# 参与缓存 key 的参数白名单：只收录会改变「模型输出」的参数。
# 刻意排除：timeout / max_retries / stream / api_key（不影响结果语义）。
KEY_PARAM_WHITELIST = frozenset(
    {"temperature", "max_tokens", "top_p", "stop", "response_format", "json_mode", "base_url"}
)

# key 结构版本：一旦规范化格式变化就 +1，防止新旧格式混用。
KEY_VERSION = 1


class JsonFileCache:
    def __init__(self, path: str = ".cache/llm_cache.json"):
        self.path = path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._data: dict[str, dict] = {}
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    self._data = loaded
                else:
                    log.warning("缓存文件结构异常，已忽略：%s", path)
            except (OSError, json.JSONDecodeError) as exc:
                # 文件损坏不致命：当作空缓存继续，绝不阻断实验
                log.warning("缓存文件读取失败，按空缓存处理：%s (%s)", path, exc)
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(messages, model: str, params: dict, namespace: str = "") -> str:
        norm = {
            "v": KEY_VERSION,
            "ns": namespace,
            "model": model,
            "messages": messages,
            "params": {k: params[k] for k in sorted(params) if k in KEY_PARAM_WHITELIST},
        }
        raw = json.dumps(norm, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict | None:
        hit = self._data.get(key)
        ok = isinstance(hit, dict) and "value" in hit
        if ok and "usage" in hit:
            u = hit.get("usage")
            if not isinstance(u, dict) or u.get("prompt_tokens") is None:
                log.warning(
                    "缓存条目 usage 结构异常（命中但记账字段可能不准）：key=%s…", key[:12]
                )
        if not ok:
            # 结构异常（手改过文件 / 旧版本残留）→ 未命中并清理
            if key in self._data:
                with self._lock:
                    self._data.pop(key, None)
                    self._save_locked()
            self.misses += 1
            return None
        self.hits += 1
        return hit

    def set(self, key: str, value: dict) -> None:
        with self._lock:
            self._data[key] = value
            self._save_locked()

    def _save_locked(self) -> None:
        """把内存字典写回磁盘。调用方需持有 self._lock；失败只警告。"""
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)  # 原子替换
        except OSError as exc:
            # 磁盘满 / 权限问题：缓存失败不应中断实验
            log.warning("缓存写入失败（实验继续）：%s", exc)

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


def cached_chat(
    cache: JsonFileCache | None,
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    namespace: str = "",
    use_cache: bool = True,
    tag: str | None = None,
    **kwargs,
) -> tuple[str, dict, bool]:
    """带缓存的调用，返回 (content, usage, from_cache)。

    - cache=None 或 use_cache=False：强制走真实调用（采样/自一致性场景用）。
    - namespace：实验分组标识（如 "debate-v2"），既隔离 key，也方便按组清理缓存。
    - tag：可选的实验标签，随条目持久化，便于回溯「这条来自哪版实验」。
    """
    resolved_model = model or os.environ.get("LLM_MODEL")
    if not resolved_model:
        raise LLMError("未指定 model，且环境变量 LLM_MODEL 为空")

    if cache is None or not use_cache:
        content, usage = chat(messages, model=resolved_model, **kwargs)
        return content, usage, False

    key = cache.key(messages, resolved_model, kwargs, namespace)
    hit = cache.get(key)
    if hit is not None:
        return hit["value"], hit.get("usage", {}), True

    content, usage = chat(messages, model=resolved_model, **kwargs)
    cache.set(
        key,
        {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": resolved_model,
            "namespace": namespace,
            "tag": tag,
            "value": content,
            "usage": usage,
        },
    )
    return content, usage, False
