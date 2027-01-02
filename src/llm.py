"""统一大模型调用封装（OpenAI Chat Completions 兼容协议）。

环境变量（均可被调用参数覆盖）：
    LLM_BASE_URL  接口地址，例如 https://api.deepseek.com/v1
    LLM_API_KEY   平台密钥（禁止写进代码、禁止提交到 git）
    LLM_MODEL     默认模型名

兼容性说明（2026-01-02 修订，针对评审意见）：
- base_url 默认拼接 /chat/completions；网关路径不同可用 endpoint 参数覆盖。
- json_mode（response_format）不被支持时，chat_json 自动降级为提示词约束重试一次。
- 429 / 408 / 425 与 5xx 会指数退避重试（上限 30s）；其余 4xx 立即失败。
- 返回会校验 choices 非空、content 非空；finish_reason=length 给出截断告警。
- usage 字段缺失/结构异常时告警；request_id 尽量随 usage 带回，便于对账。
- temperature=0 不保证所有后端逐字节复现；需要采样多样性请在缓存层用 use_cache=False。
- messages 的 content 允许 str 或多模态 list（OpenAI 格式），本模块只透传。
"""
from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_ENDPOINT = "/chat/completions"
MAX_BACKOFF_S = 30.0
# 这些 4xx 值得重试；其余 4xx（400/401/403/404/422 等）立即失败，避免浪费配额
RETRYABLE_STATUS = {408, 425, 429}


class LLMError(RuntimeError):
    """调用失败的统一异常类型。"""


def setup_logging(level: int = logging.INFO, path: str | None = None) -> None:
    """配置日志。批量实验建议 setup_logging(logging.INFO, "runs/llm.log")。"""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        handlers.append(logging.FileHandler(path, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise LLMError(
            f"未设置环境变量 {name}（可 export 设置，或写入 .env 后用 python-dotenv 加载）"
        )
    return value.strip()


def _post(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: float,
    endpoint: str,
) -> tuple[dict, dict]:
    url = base_url.rstrip("/") + endpoint
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")
        return json.loads(text), dict(resp.headers)


def _parse_response(data: Any, headers: dict) -> tuple[str, dict]:
    """把原始响应整理成 (content, usage)；数据不合法时抛 LLMError。"""
    if not isinstance(data, dict):
        raise LLMError(f"响应不是 JSON 对象：{type(data).__name__}")
    choices = data.get("choices") or []
    if not choices:
        raise LLMError(f"返回空 choices（内容可能被拦截或服务异常）：{str(data)[:300]}")
    choice = choices[0] or {}
    message = choice.get("message") or {}
    content = message.get("content")
    finish = choice.get("finish_reason")
    if content is None or (isinstance(content, str) and not content.strip()):
        raise LLMError(f"content 为空（finish_reason={finish}）")
    if finish == "length":
        log.warning("回答被 max_tokens 截断（finish_reason=length），结果可能不完整")

    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = {}
        log.warning("usage 字段缺失或非对象，token/成本统计请留意")
    else:
        missing = [k for k in ("prompt_tokens", "completion_tokens") if usage.get(k) is None]
        if missing:
            log.warning("usage 缺少字段：%s", missing)
    usage = dict(usage)
    # 附加参考信息（不计费依据，仅供排查与对账）
    usage["finish_reason"] = finish
    request_id = data.get("id") or headers.get("x-request-id")
    if request_id:
        usage["request_id"] = request_id
    return content, usage


def chat(
    messages: list[dict],
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    json_mode: bool = False,
    max_retries: int = 3,
    timeout: float = 120.0,
    base_url: str | None = None,
    api_key: str | None = None,
    endpoint: str = DEFAULT_ENDPOINT,
) -> tuple[str, dict]:
    """发起一次对话补全，返回 (content, usage)；失败抛 LLMError。

    usage 可能附带 finish_reason / request_id；prompt_tokens / completion_tokens 缺失时为 None。
    注：messages 中 content 允许 str 或多模态 list（原样透传）。
    """
    model = model or os.environ.get("LLM_MODEL")
    if not model:
        raise LLMError("未指定 model，且环境变量 LLM_MODEL 为空")
    base_url = (base_url or _require_env("LLM_BASE_URL")).strip()
    api_key = (api_key or _require_env("LLM_API_KEY")).strip()

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    attempts = max(1, max_retries)
    last_err: Exception | None = None
    t0 = time.time()
    for attempt in range(attempts):
        try:
            data, headers = _post(base_url, api_key, payload, timeout, endpoint)
            content, usage = _parse_response(data, headers)
            log.info(
                "调用成功 model=%s finish=%s tokens=%s/%s 耗时=%.0fms",
                model,
                usage.get("finish_reason"),
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                (time.time() - t0) * 1000,
            )
            return content, usage
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:2000]
            if exc.code in RETRYABLE_STATUS or 500 <= exc.code < 600:
                last_err = exc
                log.warning(
                    "第 %d/%d 次尝试失败：HTTP %d %s", attempt + 1, attempts, exc.code, detail[:200]
                )
            else:
                raise LLMError(f"HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            log.warning("第 %d/%d 次尝试网络异常：%s", attempt + 1, attempts, exc)
        except LLMError:
            raise
        except Exception as exc:  # IndexError / JSONDecodeError / UnicodeDecodeError 等统一出口
            raise LLMError(f"未预期的错误（{type(exc).__name__}）：{exc}") from exc
        if attempt < attempts - 1:
            time.sleep(min(2**attempt, MAX_BACKOFF_S))
    raise LLMError(f"调用失败（已重试 {attempts} 次）：{last_err}")


def _extract_json(text: str) -> Any:
    """稳健提取 JSON：先整体解析；否则扫描每个 '{' / '[' 起点用 raw_decode 尝试。

    相比平衡花括号计数，能正确跳过 JSON 字符串内部的括号，并支持顶层数组。
    """
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "[{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    raise LLMError("响应中未找到可解析的 JSON")


def _looks_unsupported(exc: LLMError) -> bool:
    s = str(exc).lower()
    return any(
        k in s
        for k in ("response_format", "json_object", "not supported", "unsupported", "不支持")
    )


def chat_json(messages: list[dict], *, strict: bool = True, **kwargs) -> tuple[Any, dict]:
    """要求模型输出 JSON 并解析，返回 (obj, usage)。

    strict=True 优先用 response_format；服务端不支持时自动降级为提示词约束重试一次。
    """
    try:
        content, usage = chat(messages, json_mode=strict, **kwargs)
    except LLMError as exc:
        if strict and _looks_unsupported(exc):
            log.warning("服务端疑似不支持 response_format，降级为提示词约束重试：%s", exc)
            content, usage = chat(messages, json_mode=False, **kwargs)
        else:
            raise
    return _extract_json(content), usage
