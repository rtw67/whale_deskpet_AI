"""桌宠 AI Agent（聊天）接口设置。入口在 AI Agent 窗口标题栏；聊天关着时退回右键菜单。"""

import json
import hashlib
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import messagebox, ttk
from urllib.parse import urlsplit

NAME = "ai_settings"
MODES = ("Claude Code", "OpenAI 兼容", "OpenAI Responses", "Anthropic")
AUTH = ("环境变量", "本地明文", "无需密钥")
NO_KEY = "DESKPET_UNUSED_API_KEY"
ROUTE_APIS = {
    "openai": "chat_completions",
    "chat_completions": "chat_completions",
    "anthropic": "messages",
    "messages": "messages",
    "responses": "responses",
    "gemini": "gemini",
}
LMFPD_DATA_URLS = (
    "https://lm.ikale.io/data/",
    "https://cdn.jsdmirror.com/npm/lmfpd-data@latest/",
)
LMFPD_DATA_SCHEMA = "lmfpd-data-v1"
LMFPD_DETECTOR_SCHEMA = "shared-detector-v2"
LMFPD_DETECTOR_FILE = "shared_detector.bin"
_cache_lock = threading.Lock()


def read_config(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict) or not isinstance(data.get("chat", {}), dict):
        raise ValueError("配置根节点和 chat 必须是 JSON 对象。")
    return data


def save_chat(path, original_chat, new_chat):
    data = read_config(path)
    if data.get("chat", {}) != original_chat:
        raise ValueError("AI Agent 配置已被修改，请重新打开窗口。")
    data["chat"] = new_chat
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def normalize_base(url, fmt):
    url = url.strip().rstrip("/")
    p = urlsplit(url)
    if (p.scheme not in ("http", "https") or not p.hostname or p.username is not None
            or "?" in url or "#" in url or re.search(r"[\s\\]", url)):
        raise ValueError("请填写 HTTP(S) 地址，不含账号、密码、查询参数或片段。")
    if p.scheme == "http" and p.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("远程接口请使用 HTTPS。")
    if p.port == 0:
        raise ValueError("端口无效。")
    suffix = (
        "/messages" if fmt == "anthropic"
        else "/responses" if fmt == "responses"
        else "/chat/completions"
    )
    return url.removesuffix(suffix)


def selected_chat_config(chat, index=0):
    """Return the merged configuration of one profile without mutating chat."""
    profiles = chat.get("profiles")
    if profiles:
        if not isinstance(profiles, list) or not 0 <= index < len(profiles):
            raise ValueError("模型配置索引无效。")
        profile = profiles[index]
        if not isinstance(profile, dict):
            raise ValueError("模型配置格式无效。")
        config = {key: value for key, value in chat.items() if key != "profiles"}
        config.update(profile)
        return config
    return {key: value for key, value in chat.items() if key != "profiles"}


def _route_headers(env, api, api_kind):
    headers = {}
    if api_kind == "messages" and "headers" not in api:
        for line in str(env.get("ANTHROPIC_CUSTOM_HEADERS") or "").splitlines():
            name, sep, value = line.partition(":")
            name = name.strip()
            value = value.strip()
            if sep and name and value:
                headers[name] = value
    explicit = api.get("headers")
    if isinstance(explicit, dict):
        for name, value in explicit.items():
            name = str(name).strip()
            if name and value is not None:
                headers[name] = str(value)
    return headers


def route_detect_request(config, env=None):
    """Build the stdin payload for lmfpd_runner.mjs without sending a request."""
    if not isinstance(config, dict):
        raise ValueError("模型配置格式无效。")
    if str(config.get("backend") or "claude").casefold() != "api":
        raise ValueError("只有 HTTP API 配置支持直接路由检测。")
    api = config.get("api") if isinstance(config.get("api"), dict) else {}
    fmt = str(api.get("format") or "anthropic").strip().casefold()
    api_kind = ROUTE_APIS.get(fmt)
    if not api_kind:
        raise ValueError("当前接口格式不支持模型路由检测。")
    env = {
        str(key): str(value)
        for key, value in (env or {}).items()
        if value is not None
    }
    base = str(api.get("base_url") or "").strip().rstrip("/")
    if not base and api_kind == "messages":
        base = str(env.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").strip().rstrip("/")
    elif not base and api_kind == "gemini":
        base = "https://generativelanguage.googleapis.com/v1beta"
    if not base:
        raise ValueError("请填写接口地址。")

    model = str(api.get("model") or config.get("model") or "").strip()
    if model.endswith("[1m]"):
        model = model[:-4]
    if not model:
        raise ValueError("请填写模型名称。")

    key = str(api.get("key") or "").strip()
    key_env = str(api.get("key_env") or "").strip()
    use_env_key = api.get("use_env_key", True) is not False
    if not key and use_env_key and key_env and key_env != NO_KEY:
        key = str(env.get(key_env) or "").strip()
    if not key and use_env_key and not key_env:
        names = {
            "chat_completions": ("OPENAI_API_KEY",),
            "responses": ("OPENAI_API_KEY",),
            "messages": ("ANTHROPIC_API_KEY",),
            "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        }.get(api_kind, ())
        for name in names:
            key = str(env.get(name) or "").strip()
            if key:
                break

    try:
        timeout = float(config.get("timeout", 120))
    except (TypeError, ValueError):
        timeout = 120.0
    if timeout <= 0:
        timeout = 120.0
    stream = api.get("stream", True)
    if not isinstance(stream, bool):
        stream = True
    return {
        "mode": "detect",
        "baseUrl": base,
        "apiKey": key or NO_KEY,
        "hasKey": bool(key),
        "model": model,
        "api": api_kind,
        "headers": _route_headers(env, api, api_kind),
        "stream": stream,
        "timeout": timeout,
    }


def _redact(text, secret=""):
    value = " ".join(str(text or "").split())
    if secret and len(secret) >= 4:
        value = value.replace(secret, "[REDACTED]")
    return value


def _lmfpd_cache_path(env=None):
    merged = dict(os.environ)
    merged.update({
        str(key): str(value)
        for key, value in (env or {}).items()
        if value is not None
    })
    explicit = str(merged.get("LMFPD_CACHE") or "").strip()
    if explicit:
        return Path(explicit)
    xdg = str(merged.get("XDG_CACHE_HOME") or "").strip()
    if xdg:
        root = Path(xdg)
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Caches"
    elif sys.platform == "win32":
        root = Path(merged.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        root = Path.home() / ".cache"
    return root / "lmfpd" / "data.bin"


def _resolve_route_proxy(config=None):
    if isinstance(config, dict):
        direct = str(config.get("proxy") or "").strip()
        if direct:
            return direct
    candidates = []
    try:
        from deskpet.util import ROOT
        candidates.append(Path(ROOT) / "config.json")
    except ImportError:
        pass
    candidates.append(Path(__file__).resolve().parent.parent / "desktop-pet" / "config.json")
    for path in candidates:
        try:
            data = read_config(path)
        except (OSError, ValueError):
            continue
        if not data:
            continue
        for value in (
            (data.get("chat") or {}).get("proxy") if isinstance(data.get("chat"), dict) else None,
            ((data.get("usage") or {}).get("quota") or {}).get("proxy")
            if isinstance(data.get("usage"), dict) and isinstance((data.get("usage") or {}).get("quota"), dict)
            else None,
            (data.get("weather") or {}).get("proxy") if isinstance(data.get("weather"), dict) else None,
            (data.get("stock") or {}).get("proxy") if isinstance(data.get("stock"), dict) else None,
        ):
            text = str(value or "").strip()
            if text:
                return text
    return ""


def _ensure_lmfpd_cache(env=None, proxy=""):
    """Populate lmfpd's local data.bin via deskpet.net when a proxy is configured."""
    merged = dict(os.environ)
    merged.update({
        str(key): str(value)
        for key, value in (env or {}).items()
        if value is not None
    })
    if str(merged.get("LMFPD_DATA_DIR") or "").strip():
        return False
    cache_path = _lmfpd_cache_path(merged)
    if cache_path.is_file() and cache_path.stat().st_size > 4:
        return False
    proxy = str(proxy or "").strip()
    if not proxy:
        return False
    try:
        from compression import zstd
        from deskpet import net
    except ImportError:
        return False

    with _cache_lock:
        if cache_path.is_file() and cache_path.stat().st_size > 4:
            return False
        failures = []
        for source in LMFPD_DATA_URLS:
            try:
                bundle_bytes = net.get_bytes(source + "bundle.json", proxy, timeout=30)
                bundle = json.loads(bundle_bytes.decode("utf-8"))
                if (
                    not isinstance(bundle, dict)
                    or bundle.get("schema") != LMFPD_DATA_SCHEMA
                    or bundle.get("detector_schema") != LMFPD_DETECTOR_SCHEMA
                ):
                    raise RuntimeError("参考数据格式与内置检测器不匹配")
                file_info = (bundle.get("files") or {}).get(LMFPD_DETECTOR_FILE)
                parts_list = file_info.get("parts") if isinstance(file_info, dict) else None
                if not isinstance(parts_list, list) or not parts_list:
                    raise RuntimeError("参考数据分片列表缺失")
                chunks = [
                    net.get_bytes(source + "chunks/" + str(part), proxy, timeout=120)
                    for part in parts_list
                ]
                detector_bytes = zstd.decompress(b"".join(chunks))
                expected_sha = str(file_info.get("sha256") or "").strip().lower()
                if expected_sha and hashlib.sha256(detector_bytes).hexdigest() != expected_sha:
                    raise RuntimeError("参考数据校验失败")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=cache_path.parent, delete=False) as handle:
                    tmp = Path(handle.name)
                    handle.write(struct.pack("<I", len(bundle_bytes)))
                    handle.write(bundle_bytes)
                    handle.write(detector_bytes)
                try:
                    tmp.replace(cache_path)
                finally:
                    tmp.unlink(missing_ok=True)
                return True
            except Exception as exc:  # noqa: BLE001
                failures.append("%s (%s)" % (source, _redact(exc)[:120]))
        raise RuntimeError("通过代理下载参考数据失败：" + ", ".join(failures))


def _run_lmfpd(request, env=None, timeout=180, proxy=""):
    node = shutil.which("node")
    if not node:
        raise RuntimeError("未找到 Node.js；模型路由检测需要 Node.js 22+。")
    if isinstance(request, dict) and request.get("mode") in ("detect", "analyze"):
        _ensure_lmfpd_cache(env, proxy=proxy)
    runner = Path(__file__).with_name("lmfpd_runner.mjs")
    process_env = dict(os.environ)
    process_env.update({
        str(key): str(value)
        for key, value in (env or {}).items()
        if value is not None
    })
    process_env["NODE_USE_ENV_PROXY"] = "1"
    try:
        completed = subprocess.run(
            [node, str(runner)],
            input=json.dumps(request, ensure_ascii=False).encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=float(timeout),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env=process_env,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("模型路由检测超时。") from exc
    except OSError as exc:
        raise RuntimeError("无法启动模型路由检测：%s" % exc) from exc
    stdout = completed.stdout.decode("utf-8", "replace").strip()
    stderr = completed.stderr.decode("utf-8", "replace").strip()
    try:
        payload = json.loads(stdout)
    except ValueError as exc:
        detail = _redact(stdout or stderr or ("Node 返回 %d" % completed.returncode), request.get("apiKey"))
        raise RuntimeError(detail[:300] or "模型路由检测返回异常。") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("模型路由检测返回格式异常。")
    if completed.returncode and not payload.get("error"):
        raise RuntimeError("Node 返回 %d" % completed.returncode)
    return payload


def _detect_claude_route(config, client, env, proxy=""):
    challenge_payload = _run_lmfpd({"mode": "challenges", "count": 3}, env, timeout=30)
    challenges = challenge_payload.get("challenges")
    if not isinstance(challenges, list) or len(challenges) != 3:
        raise RuntimeError(challenge_payload.get("error") or "无法生成检测挑战。")

    def ask(challenge):
        reply, _session = client._ask_claude(
            config,
            "Follow the user's instructions exactly. Return only the requested numbers.",
            challenge["prompt"],
            None,
        )
        return str(reply or "")

    outputs = []
    errors = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(ask, challenge) for challenge in challenges]
        for challenge, future in zip(challenges, futures):
            try:
                text = future.result()
            except Exception as exc:  # noqa: BLE001
                text = ""
                errors.append(_redact(exc)[:200])
            outputs.append({
                "text": text,
                "expected_count": int(challenge["expected_count"]),
            })
    if not any(item["text"].strip() for item in outputs):
        raise RuntimeError("Claude Code 未取得有效回复：" + (errors[0] if errors else "空回复"))
    payload = _run_lmfpd({"mode": "analyze", "outputs": outputs}, env, timeout=240, proxy=proxy)
    if payload.get("analysis") is None and payload.get("error"):
        raise RuntimeError(payload["error"])
    payload["via"] = "claude_cli"
    return payload


def detect_model_route(config):
    """Run one local Dubias fingerprint detection against the selected configuration."""
    try:
        from deskpet.extensions import chat as client
    except ImportError as exc:
        raise RuntimeError("未找到桌宠聊天客户端。") from exc
    env = client._env(config)
    proxy = _resolve_route_proxy(config)
    if str(config.get("backend") or "claude").casefold() != "api":
        return _detect_claude_route(config, client, env, proxy=proxy)
    request = route_detect_request(config, env)
    payload = _run_lmfpd(
        request,
        env,
        timeout=max(180.0, float(request["timeout"]) + 60.0),
        proxy=proxy,
    )
    if payload.get("analysis") is None and payload.get("error"):
        raise RuntimeError(_redact(payload["error"], request.get("apiKey")))
    return payload


def _percent_text(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    percent = max(0.0, min(100.0, float(value) * 100.0))
    if 0 < percent < 1:
        return "<1%"
    return "%.0f%%" % percent


def format_route_result(payload):
    if not isinstance(payload, dict):
        return "模型路由检测失败：返回格式异常。"
    analysis = payload.get("analysis")
    if not isinstance(analysis, dict):
        error = _redact(payload.get("error") or "没有返回检测结果")
        return "模型路由检测失败：" + (error[:240] or "没有返回检测结果。")

    decision = str(analysis.get("decision") or "")
    prediction = str(analysis.get("prediction") or "").strip()
    display = str(analysis.get("prediction_name") or prediction).strip()
    if decision in ("scored", "partial") and prediction:
        probability = analysis.get("probability")
        percent = _percent_text(probability) if decision == "scored" else None
        if percent:
            summary = "模型路由：%s（%s 置信度" % (display or prediction, percent)
            if float(probability) < 0.75:
                summary += "，偏低"
            summary += "）"
        else:
            used = analysis.get("used_outputs")
            detail = "%s/3 条有效" % used if used else "排名"
            summary = "模型路由：%s（%s，无置信度）" % (display or prediction, detail)

        if decision == "scored":
            others = []
            for item in analysis.get("results") or ():
                if not isinstance(item, dict):
                    continue
                model = str(item.get("model") or "").strip()
                if model == prediction:
                    continue
                name = str(item.get("display_name") or model).strip()
                item_probability = _percent_text(item.get("probability"))
                if not name:
                    continue
                others.append("%s %s" % (name, item_probability) if item_probability else name)
                if len(others) == 2:
                    break
            if others:
                summary += "\n次选：" + "、".join(others)
        return summary
    if decision == "not_model":
        return "模型路由：回答数字分布不像语言模型，未给出排名。"
    if decision == "unscorable":
        return "模型路由：有效回答不足，未给出排名。"
    error = _redact(payload.get("error") or "")
    if error:
        return "模型路由检测失败：" + error[:240]
    return "模型路由：未得到可排序结果。"


def chat_links(pet):
    """AI Agent 窗口标题栏上的「AI 设置」按钮（排在「新话题」「记忆」右边）。"""
    return [{"label": "AI 设置", "cb": lambda: open_settings(pet), "priority": 10}]


def menu_items(pet):
    """聊天关着时 AI Agent 窗口打不开，右键菜单留一个「AI 设置」入口用来启用。"""
    if (pet.cfg.get("chat") or {}).get("enabled"):
        return []
    return [{"label": "AI 设置", "icon": "chat", "tip": "启用对话", "priority": 95,
             "cb": lambda: open_settings(pet)}]


def open_settings(pet):
    from deskpet.config import CONFIG_PATH

    win = getattr(pet, "_ai_settings", None)
    if win and win.winfo_exists():
        win.deiconify()
        win.lift()
        return
    try:
        pet._ai_settings = Settings(pet.root, Path(CONFIG_PATH))
    except (ValueError, OSError) as e:
        messagebox.showerror("无法打开 AI 设置", str(e), parent=pet.root)


class Settings(tk.Toplevel):
    def __init__(self, root, path):
        self.path = path
        self.chat = read_config(path).get("chat", {})
        profiles = self.chat.get("profiles") or [{}]
        if not isinstance(profiles, list) or not all(
            isinstance(p, dict) and isinstance(p.get("api", self.chat.get("api", {})), dict)
            for p in profiles
        ):
            raise ValueError("请先检查 chat.profiles 和 api 格式。")
        super().__init__(root)
        self.title("桌宠 · AI 设置")
        self.resizable(False, False)
        form = ttk.Frame(self, padding=20)
        form.pack(fill="both")
        self.enabled = tk.BooleanVar(self, self.chat.get("enabled", False))
        ttk.Checkbutton(form, text="启用 AI Agent", variable=self.enabled).grid(
            row=0, columnspan=2, sticky="w", pady=(0, 10))

        def field(row, label, choices=None, **kw):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=(0, 18))
            if choices:
                widget = ttk.Combobox(form, state="readonly", values=choices, width=38)
            else:
                widget = ttk.Entry(form, width=40, **kw)
            widget.grid(row=row, column=1, sticky="ew", pady=5)
            return widget

        self.profile = field(1, "模型配置", [
            f"{i + 1} · {p.get('name') or '默认'}" for i, p in enumerate(profiles)])
        self.profile.current(0)
        self.profile.bind("<<ComboboxSelected>>", self.load_profile)
        self.mode = field(2, "接入方式", MODES)
        self.mode.bind("<<ComboboxSelected>>", self.refresh)
        self.model = field(3, "模型名称")
        self.url = field(4, "接口地址")
        self.auth = field(5, "密钥来源", AUTH)
        self.auth.bind("<<ComboboxSelected>>", self.refresh)
        self.env = field(6, "变量名")
        self.key = field(7, "API Key", show="•")
        self.timeout = field(8, "超时（秒）")
        self.status = ttk.Label(form, foreground="#34677b", wraplength=370)
        self.status.grid(row=9, columnspan=2, sticky="w", pady=10)
        bar = ttk.Frame(form)
        bar.grid(row=10, columnspan=2, sticky="ew")
        self.test = ttk.Button(bar, text="测试连接", command=lambda: self.submit(True))
        self.test.pack(side="left")
        self.route = ttk.Button(bar, text="检测模型路由", command=self.detect_route)
        self.route.pack(side="left", padx=(8, 0))
        ttk.Button(bar, text="保存", command=lambda: self.submit(False)).pack(side="right")
        ttk.Button(bar, text="取消", command=self.destroy).pack(side="right", padx=8)
        self.load_profile()

    def load_profile(self, event=None):
        i = self.profile.current()
        self.source = (self.chat.get("profiles") or [{}])[i]
        self.current = {**self.chat, **self.source}
        c = self.current
        api = c.get("api", {})
        fmt = api.get("format")
        mode = 0 if c.get("backend") != "api" else (
            1 if fmt == "openai" else 2 if fmt == "responses" else 3
        )
        self.mode.current(mode)
        self.auth.current(
            1 if api.get("key")
            else 2 if (api.get("key_env") == NO_KEY or api.get("use_env_key") is False)
            else 0
        )
        for field, value in (
            (self.model, (mode and api.get("model")) or c.get("model", "")),
            (self.url, api.get("base_url", "")), (self.key, api.get("key", "")),
            (self.env, (api.get("key_env") or ("OPENAI_API_KEY" if mode in (1, 2) else
                        "ANTHROPIC_API_KEY" if mode == 3 else "")) if self.auth.current() == 0 else ""),
            (self.timeout, c.get("timeout", 120)),
        ):
            field.configure(state="normal")
            field.delete(0, "end")
            field.insert(0, value or "")
        self.refresh()

    def refresh(self, event=None):
        api = self.mode.current() != 0
        auth = self.auth.current()
        for field, active in ((self.url, api), (self.auth, api),
                              (self.env, api and auth == 0), (self.key, api and auth == 1)):
            field.configure(state=("readonly" if field == self.auth else "normal")
                            if active else "disabled")
        note = "本地明文会写入 config.json。" if api and auth == 1 else ""
        note += "测试连接发送 1 次请求，检测模型路由发送 3 次挑战，均可能计费。"
        if self.chat.get("profiles"):
            note += " 切换配置前请先保存。"
        self.status.configure(text=note)

    def build(self):
        chat = dict(self.chat, enabled=self.enabled.get())
        target = chat
        if chat.get("profiles"):
            chat["profiles"] = list(chat["profiles"])
            target = dict(self.source)
            chat["profiles"][self.profile.current()] = target
        timeout = self.timeout.get().strip()
        if not timeout.isdecimal() or not 1 <= int(timeout) <= 3600:
            raise ValueError("超时应为 1 到 3600 秒的整数。")
        target["timeout"] = int(timeout)
        mode = self.mode.current()
        model = self.model.get().strip()
        if mode == 0:
            target.update(backend="claude", model=model or "sonnet")
            return chat
        if not model:
            raise ValueError("请填写模型名称。")
        fmt = "openai" if mode == 1 else "responses" if mode == 2 else "anthropic"
        base = normalize_base(self.url.get(), fmt)
        old = self.current.get("api", {})
        api = dict(old, format=fmt, base_url=base, model=model)
        api.pop("key", None)
        api.pop("key_env", None)
        api.pop("use_env_key", None)
        auth = self.auth.current()
        if auth == 0:
            name = self.env.get().strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
                raise ValueError("请填写密钥环境变量名，例如 DEEPSEEK_API_KEY。")
            api["key_env"] = name
        elif auth == 1:
            api["key"] = self.key.get().strip()
            if not api["key"]:
                raise ValueError("请填写 API Key。")
        else:
            api["key_env"] = NO_KEY
            api["use_env_key"] = False
            api["headers"] = {}
        if base != str(old.get("base_url", "")).rstrip("/") or fmt != old.get("format", "anthropic"):
            if old.get("headers"):
                raise ValueError("原接口有自定义请求头，请先在配置文件中核对并移除。")
            api["headers"] = {}  # 不向新地址透传 Claude Code 的代理凭据
            if old.get("key") and old["key"] == api.get("key"):
                raise ValueError("地址或协议已变更，请更换密钥。")
            previous = old.get("key_env") or ("OPENAI_API_KEY" if old.get("format") in ("openai", "responses")
                                               else "ANTHROPIC_API_KEY")
            if old and auth == 0 and previous == api["key_env"]:
                if not messagebox.askyesno("确认密钥用途", f"允许向 {base} 发送 {previous} 中的密钥？",
                                           parent=self):
                    raise ValueError("未更改配置。")
        target.update(backend="api", api=api)
        return chat

    def set_busy(self, busy):
        state = "disabled" if busy else "normal"
        self.test.configure(state=state)
        self.route.configure(state=state)

    def detect_route(self):
        try:
            chat = self.build()
            config = selected_chat_config(chat, self.profile.current())
        except (ValueError, OSError) as exc:
            messagebox.showerror("检测模型路由", str(exc), parent=self)
            return
        result = queue.Queue()

        def run():
            try:
                payload = detect_model_route(config)
                result.put(format_route_result(payload))
            except Exception as exc:  # noqa: BLE001
                result.put("模型路由检测失败：" + (_redact(exc)[:240] or "未知错误"))

        def poll():
            if not self.winfo_exists():
                return
            try:
                message = result.get_nowait()
            except queue.Empty:
                self.after(100, poll)
                return
            self.status.configure(text=message)
            self.set_busy(False)

        self.set_busy(True)
        self.status.configure(text="正在检测模型路由：发送 3 次挑战请求，可能计费…")
        threading.Thread(target=run, daemon=True).start()
        poll()

    def submit(self, test):
        try:
            chat = self.build()
            if not test:
                save_chat(self.path, self.chat, chat)
                self.destroy()
                return
        except (ValueError, OSError) as e:
            messagebox.showerror("AI 设置", str(e), parent=self)
            return
        config = selected_chat_config(chat, self.profile.current())
        result = queue.Queue()

        def run():
            try:
                from deskpet.extensions import chat as client
                if config["backend"] == "api":
                    name = config["api"].get("key_env")
                    if name and name != NO_KEY and not client._env(config).get(name):
                        result.put("未找到密钥环境变量，请检查变量名或重启桌宠。")
                        return
                    client._ask_api(config, "Reply OK.", "ping", [])
                else:
                    client._ask_claude(config, "Reply OK.", "ping", None)
            except Exception as e:
                msg = re.sub(r"\s+", " ", str(e)).strip()
                code = re.search(r"接口报错 (\d{3})", msg)
                result.put("连接失败，请检查地址、模型和凭据。"
                           + (" HTTP " + code[1] if code else "")
                           + ("：" + msg[:160] if msg else ""))
            else:
                result.put("测试成功，已收到模型回复。")

        def poll():
            if not self.winfo_exists():
                return
            try:
                self.status.configure(text=result.get_nowait())
            except queue.Empty:
                self.after(100, poll)
                return
            self.set_busy(False)

        self.set_busy(True)
        self.status.configure(text="正在测试…")
        threading.Thread(target=run, daemon=True).start()
        poll()
