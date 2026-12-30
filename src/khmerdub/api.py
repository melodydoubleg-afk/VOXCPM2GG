"""V22004 paid-only Gemini API enforcement, 90-second timeouts, and retry/recovery."""
from __future__ import annotations

import ctypes
import email.utils
import http.client
import inspect
import json
import os
import random
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REQUEST_TIMEOUT_SECONDS = 90
VIDEO_CHUNK_DEADLINE_SECONDS = 300
VERIFY_TIMEOUT_SECONDS = 25
PAID_KEY_FILENAME = "V222Plus40.dpapi"
DEFAULT_JSON_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
]
DEFAULT_VIDEO_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
]

_KEY_LOCK = threading.Lock()
_ORIG_VIDEO_AUDITOR_SRC: Optional[str] = None


def make_usage_recorder(folder: Path):
    """Record Gemini token usage per call to folder/usage.jsonl."""
    lock = threading.Lock()
    rates = folder.parent / "rates.json"
    prices = json.loads(rates.read_text("utf-8-sig")) if rates.exists() else {}

    def record(model: str, usage: Any, stage: str) -> None:
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        u = usage if isinstance(usage, dict) else {}
        a = u.get("promptTokenCount", u.get("total_input_tokens"))
        b = u.get("totalTokenCount", u.get("total_tokens"))
        cache = u.get("cachedContentTokenCount") or u.get("total_cached_tokens") or 0
        output = b - a if isinstance(b, int) and isinstance(a, int) and b >= a else None
        usd = None
        if model in prices and output is not None:
            x, y, z = prices[model]
            usd = ((a - cache) * x + output * y + cache * z) / 1e6
        row = dict(model=model, stage=stage, input=a, output=output, cached=cache, usd=usd)
        with lock, (folder / "usage.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(row), file=f)

    return record


def redact(text: str, api_key: Optional[str]) -> str:
    """Remove any occurrence of the raw API key from logs or error strings."""
    out = str(text)
    if api_key and api_key in out:
        out = out.replace(api_key, "[redacted]")
    return out


def default_dpapi_path() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        raise RuntimeError("LOCALAPPDATA is not set; cannot locate encrypted paid Gemini key.")
    return Path(local_app_data) / PAID_KEY_FILENAME


def load_paid_api_key(dpapi_path: Optional[Path] = None) -> str:
    """Load the paid Gemini API key exclusively from Windows DPAPI storage."""
    path = Path(dpapi_path) if dpapi_path is not None else default_dpapi_path()
    if not path.exists():
        raise RuntimeError(
            f"Paid Gemini key file not found at {path}. "
            "Run PlusKey.cmd first. V22004 enforces paid-only API keys with no fallback to free keys."
        )
    raw_hex = path.read_text(encoding="ascii").strip()
    if not raw_hex:
        raise RuntimeError(f"Paid Gemini key file {path} is empty. Run PlusKey.cmd first.")

    from ctypes import wintypes as w

    class _Blob(ctypes.Structure):
        _fields_ = [("size", w.DWORD), ("ptr", ctypes.c_void_p)]

    raw_bytes = bytes.fromhex(raw_hex)
    buf = ctypes.create_string_buffer(raw_bytes)
    src = _Blob(len(raw_bytes), ctypes.addressof(buf))
    dest = _Blob()
    if not ctypes.windll.crypt32.CryptUnprotectData(
        ctypes.byref(src), None, None, None, None, 1, ctypes.byref(dest)
    ):
        raise ctypes.WinError()
    try:
        key = ctypes.string_at(dest.ptr, dest.size).decode("utf-16-le").strip()
    finally:
        ctypes.memset(dest.ptr, 0, dest.size)
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(dest.ptr))

    if len(key) < 24:
        raise RuntimeError("Decrypted paid Gemini API key is invalid (too short).")
    return key


def verify_paid_api_key(
    api_key: str,
    timeout: int = VERIFY_TIMEOUT_SECONDS,
    required_models: Tuple[str, ...] = ("gemini-3.5-flash-lite",),
) -> Dict[str, Any]:
    """Verify the paid Gemini API key without exposing raw credentials."""
    if not api_key or len(api_key.strip()) < 24:
        raise RuntimeError("Paid Gemini API key is missing or too short.")
    req = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
        headers={"x-goog-api-key": api_key},
        method="GET",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        reason_bits: List[str] = []
        try:
            body = json.loads(exc.read().decode("utf-8", errors="replace"))
            for item in (body.get("error") or {}).get("details") or []:
                reason = item.get("reason")
                if isinstance(reason, str) and reason:
                    reason_bits.append(reason)
        except Exception:
            pass
        suffix = f" ({', '.join(reason_bits)})" if reason_bits else ""
        raise RuntimeError(
            redact(f"Paid Gemini API key verification failed: HTTP {exc.code}{suffix}", api_key)
        ) from None
    except Exception as exc:
        raise RuntimeError(
            redact(f"Paid Gemini API key verification failed: {type(exc).__name__}: {exc}", api_key)
        ) from None

    models = payload.get("models") or []
    flash_models = sorted(
        m["name"].removeprefix("models/")
        for m in models
        if isinstance(m, dict)
        and "flash" in str(m.get("name", ""))
        and "generateContent" in (m.get("supportedGenerationMethods") or [])
    )
    if not flash_models:
        raise RuntimeError("Paid Gemini API key verified, but no Gemini Flash models are available.")
    missing = [m for m in required_models if m not in flash_models]
    return {
        "ok": True,
        "key_suffix": api_key[-4:],
        "flash_models": flash_models,
        "missing_preferred": missing,
    }


def enforce_paid_only_keys(api_key: str) -> None:
    """Lock the process to the single paid API key with zero fallback to free keys or env vars."""
    if not api_key or len(api_key.strip()) < 24:
        raise RuntimeError("Refusing to run V22004 without a valid paid API key.")
    for env_name in ("GEMINI_API_KEY", "GEMINI_API_KEYS", "GOOGLE_API_KEY"):
        os.environ.pop(env_name, None)

    import credentials
    import khmer_dub_pro_cli as k

    def _paid_only_loader() -> List[str]:
        return [api_key]

    credentials.load_api_keys = _paid_only_loader
    k.load_api_keys = _paid_only_loader


def _parse_retry_after(headers: Any) -> Optional[float]:
    if not headers:
        return None
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        pass
    try:
        dt = email.utils.parsedate_to_datetime(str(raw))
        return max(0.0, dt.timestamp() - time.time())
    except Exception:
        return None


def classify_api_error(exc: Exception) -> Tuple[str, Optional[float]]:
    """Classify Gemini API / network errors for retry and fail-fast recovery."""
    retry_after: Optional[float] = None
    code: Optional[int] = None

    if isinstance(exc, urllib.error.HTTPError):
        code = int(exc.code)
        retry_after = _parse_retry_after(exc.headers)
    else:
        for attr in ("code", "status_code"):
            val = getattr(exc, attr, None)
            if isinstance(val, int):
                code = val
                break

    msg = str(exc)
    upper = msg.upper()

    if code in (401, 403) or any(
        tok in upper
        for tok in ("API_KEY_INVALID", "PERMISSION_DENIED", "BILLING_DISABLED", "UNAUTHENTICATED")
    ):
        return "fatal_auth", None
    if code == 404 or "NOT_FOUND" in upper:
        return "not_found", None
    if code == 400 or "INVALID_ARGUMENT" in upper:
        return "bad_request", None
    if code == 429 or "429" in upper or "RESOURCE_EXHAUSTED" in upper:
        return "rate_limit", retry_after
    if (
        code in (408, 500, 502, 503, 504)
        or isinstance(
            exc,
            (
                TimeoutError,
                socket.timeout,
                urllib.error.URLError,
                ConnectionError,
                http.client.HTTPException,
                json.JSONDecodeError,
            ),
        )
        or any(
            tok in upper
            for tok in (
                "503",
                "502",
                "504",
                "500",
                "UNAVAILABLE",
                "INTERNAL",
                "DEADLINE_EXCEEDED",
                "TIMED OUT",
                "TIMEOUT",
                "CONNECTION RESET",
                "REMOTE DISCONNECTED",
            )
        )
    ):
        return "transient", retry_after
    return "transient", retry_after


def compute_backoff(attempt: int, retry_after: Optional[float] = None, cap: float = 20.0) -> float:
    """Exponential backoff with bounded jitter, honoring server Retry-After when present."""
    base = min(cap, 1.5 * (2 ** min(attempt, 4)))
    jitter = random.uniform(0.15, 0.75)
    wait = base + jitter
    if retry_after is not None:
        wait = max(wait, min(cap, retry_after + 0.35))
    return round(min(cap, wait), 2)


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def _build_hardened_call_gemini_json(
    k: Any,
    api_key: str,
    request_timeout: int = REQUEST_TIMEOUT_SECONDS,
    usage_hook: Any = None,
):
    if usage_hook is None:
        usage_hook = k.__dict__.get("_v22003_usage")

    def call_gemini_json_v22004(
        prompt: str,
        temperature: float = 0.15,
        max_retries: int = 8,
        key_offset: int = 0,
        timeout: int = request_timeout,
        images_b64: Optional[List[str]] = None,
        thinking_budget: int = 0,
        models_override: Optional[List[str]] = None,
    ) -> Any:
        api_keys = k.load_api_keys()
        if not api_keys:
            raise RuntimeError("V22004 paid Gemini API key not available.")
        models = list(models_override) if models_override else list(DEFAULT_JSON_MODELS)
        # Always allow at least the configured 90s request timeout (never clamp down to 10-25s).
        req_timeout = max(int(timeout or 0), int(request_timeout))
        parts_list: List[Dict[str, Any]] = [{"text": prompt}]
        if images_b64:
            for b64_img in images_b64:
                parts_list.append({"inline_data": {"mime_type": "image/jpeg", "data": b64_img}})

        last_err = ""
        attempts = max(int(max_retries), 4)
        for attempt in range(attempts):
            now = time.time()
            with k._GEMINI_KEY_LOCK:
                ready_pairs = [
                    (m, key)
                    for m in models
                    for key in api_keys
                    if k._GEMINI_KEY_COOLDOWN.get((m, key), 0.0) <= now
                ]
                soonest_wait = min(
                    (
                        k._GEMINI_KEY_COOLDOWN.get((m, key), 0.0) - now
                        for m in models
                        for key in api_keys
                    ),
                    default=0.0,
                )

            if not ready_pairs and soonest_wait > 0:
                sleep_s = min(20.0, soonest_wait + 0.35)
                print(
                    f"  [V22004 Gemini Cooldown] Sleeping {sleep_s:.1f}s before attempt {attempt + 1}/{attempts} ({last_err or 'cooldown'})...",
                    flush=True,
                )
                time.sleep(sleep_s)
                ready_pairs = [(m, key) for m in models for key in api_keys]

            pairs_to_try = ready_pairs or [(m, key) for m in models for key in api_keys]
            retry_after_hint: Optional[float] = None

            for m, active_key in pairs_to_try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
                gen_cfg: Dict[str, Any] = {
                    "responseMimeType": "application/json",
                    "temperature": temperature,
                }
                if "3.1-flash-lite" in m:
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}
                payload = json.dumps(
                    {"contents": [{"parts": parts_list}], "generationConfig": gen_cfg}
                ).encode("utf-8")
                req = urllib.request.Request(
                    url,
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": active_key,
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                        raw = resp.read().decode("utf-8")
                    data = json.loads(raw)
                    if usage_hook is not None:
                        usage_hook(m, data.get("usageMetadata"), "text/image")
                    candidates = data.get("candidates") or []
                    if not candidates:
                        raise ValueError(f"Empty Gemini candidates from {m}")
                    text = candidates[0]["content"]["parts"][0]["text"]
                    return json.loads(_strip_json_fences(text))
                except Exception as exc:
                    kind, retry_after = classify_api_error(exc)
                    last_err = redact(f"{m}: {type(exc).__name__}: {str(exc)[:180]}", active_key)
                    if kind == "fatal_auth":
                        raise RuntimeError(
                            f"V22004 paid Gemini API authentication/billing failure: {last_err}"
                        ) from None
                    if retry_after is not None:
                        retry_after_hint = max(retry_after_hint or 0.0, retry_after)
                    cd = (
                        180.0
                        if kind == "not_found"
                        else (
                            30.0
                            if kind == "bad_request"
                            else (
                                max(15.0, retry_after or 0.0)
                                if kind == "rate_limit"
                                else 12.0
                            )
                        )
                    )
                    with k._GEMINI_KEY_LOCK:
                        k._GEMINI_KEY_COOLDOWN[(m, active_key)] = time.time() + cd
                    continue

            if attempt < attempts - 1:
                wait_s = compute_backoff(attempt, retry_after=retry_after_hint, cap=20.0)
                print(
                    f"  [V22004 Gemini Retry] Attempt {attempt + 1}/{attempts} failed ({last_err}); retrying in {wait_s:.1f}s...",
                    flush=True,
                )
                time.sleep(wait_s)

        raise RuntimeError(f"V22004 Gemini API failed after {attempts} attempts: {last_err}")

    return call_gemini_json_v22004


def _patch_video_auditor(
    t: Any,
    api_key: str,
    request_timeout: int = REQUEST_TIMEOUT_SECONDS,
    chunk_deadline: int = VIDEO_CHUNK_DEADLINE_SECONDS,
    usage_hook: Any = None,
) -> None:
    global _ORIG_VIDEO_AUDITOR_SRC
    fn = t._call_gemini_video_auditor
    if _ORIG_VIDEO_AUDITOR_SRC is None:
        _ORIG_VIDEO_AUDITOR_SRC = inspect.getsource(fn)
    src = _ORIG_VIDEO_AUDITOR_SRC
    edits = [
        ("deadline=time.monotonic()+115", f"deadline=time.monotonic()+{int(chunk_deadline)}"),
        ("timeout=46_000,", f"timeout={int(request_timeout) * 1000},"),
        ("timeout=45.0,", f"timeout={float(request_timeout)},"),
        (
            '                parsed = _parse_json_strict(inter.output_text or "")',
            '                parsed = _parse_json_strict(inter.output_text or "")\n'
            '                if _v22004_usage is not None:\n'
            '                    _v22004_usage(m, getattr(inter, "usage", None), "video")',
        ),
        (
            'last_err = f"{m}: {type(exc).__name__}: {err_s[:180]}"',
            '_kind04, _ra04 = _v22004_classify_error(exc)\n'
            '                last_err = _v22004_redact(f"{m}: {type(exc).__name__}: {err_s[:180]}", api_key)\n'
            '                if _kind04 == "fatal_auth":\n'
            '                    raise RuntimeError(f"V22004 paid Gemini API authentication/billing failure: {last_err}") from None',
        ),
        (
            "time.sleep(min(12.0, 2.5 * (attempt + 1)))",
            "time.sleep(_v22004_backoff(attempt, cap=20.0))",
        ),
    ]
    for before, after in edits:
        if src.count(before) != 1:
            raise RuntimeError(f"Base video auditor changed: {before}")
        src = src.replace(before, after)

    ns = fn.__globals__
    ns["_v22004_classify_error"] = classify_api_error
    ns["_v22004_redact"] = redact
    ns["_v22004_backoff"] = compute_backoff
    ns["_v22004_usage"] = usage_hook
    exec(compile(src, "<V22004 video api>", "exec"), ns)


def install_api_hardening(
    t: Any,
    folder: Optional[Path] = None,
    api_key: Optional[str] = None,
    verify: bool = True,
    request_timeout: int = REQUEST_TIMEOUT_SECONDS,
    chunk_deadline: int = VIDEO_CHUNK_DEADLINE_SECONDS,
) -> Dict[str, Any]:
    """Enforce paid-only Gemini API access, 90s request timeouts, and retry/recovery in V22004."""
    key = api_key if api_key is not None else load_paid_api_key()
    verification: Dict[str, Any] = {"ok": True, "key_suffix": key[-4:], "skipped": not verify}
    if verify:
        verification = verify_paid_api_key(key)
        print(
            f"V22004 paid API key verified (...{verification['key_suffix']}), "
            f"{len(verification['flash_models'])} Flash models available",
            flush=True,
        )

    enforce_paid_only_keys(key)
    usage_hook = make_usage_recorder(folder) if folder is not None else None

    import khmer_dub_pro_cli as k

    k.call_gemini_json = _build_hardened_call_gemini_json(
        k,
        key,
        request_timeout=request_timeout,
        usage_hook=usage_hook,
    )
    t.V219_CFG["audit_models"] = list(DEFAULT_VIDEO_MODELS)
    _patch_video_auditor(
        t,
        key,
        request_timeout=request_timeout,
        chunk_deadline=chunk_deadline,
        usage_hook=usage_hook,
    )
    return verification
