"""桌宠聊天接口设置。扩展入口不依赖聊天开关。"""

import json
import queue
import re
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from urllib.parse import urlsplit

NAME = "ai_settings"
MODES = ("Claude Code", "OpenAI 兼容", "Anthropic")
AUTH = ("环境变量", "本地明文", "无需密钥")
NO_KEY = "DESKPET_UNUSED_API_KEY"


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
        raise ValueError("聊天配置已被修改，请重新打开窗口。")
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
    suffix = "/messages" if fmt == "anthropic" else "/chat/completions"
    return url.removesuffix(suffix)


def menu_items(pet):
    return [{"label": "AI 设置", "icon": "chat", "cb": lambda: open_settings(pet)}]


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
        ttk.Checkbutton(form, text="启用桌宠聊天", variable=self.enabled).grid(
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
        ttk.Button(bar, text="保存", command=lambda: self.submit(False)).pack(side="right")
        ttk.Button(bar, text="取消", command=self.destroy).pack(side="right", padx=8)
        self.load_profile()

    def load_profile(self, event=None):
        i = self.profile.current()
        self.source = (self.chat.get("profiles") or [{}])[i]
        self.current = {**self.chat, **self.source}
        c = self.current
        api = c.get("api", {})
        mode = 0 if c.get("backend") != "api" else (1 if api.get("format") == "openai" else 2)
        self.mode.current(mode)
        self.auth.current(1 if api.get("key") else 2 if api.get("key_env") == NO_KEY else 0)
        for field, value in (
            (self.model, (mode and api.get("model")) or c.get("model", "")),
            (self.url, api.get("base_url", "")), (self.key, api.get("key", "")),
            (self.env, (api.get("key_env") or ("OPENAI_API_KEY" if mode == 1 else
                        "ANTHROPIC_API_KEY" if mode == 2 else "")) if self.auth.current() == 0 else ""),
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
        note = "本地明文会写入 config.json。" if api and auth == 1 else "测试会发送一次简短请求，可能计费。"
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
        fmt = "openai" if mode == 1 else "anthropic"
        base = normalize_base(self.url.get(), fmt)
        old = self.current.get("api", {})
        api = dict(old, format=fmt, base_url=base, model=model)
        api.pop("key", None)
        api.pop("key_env", None)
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
            api["headers"] = {}
        if base != str(old.get("base_url", "")).rstrip("/") or fmt != old.get("format", "anthropic"):
            if old.get("headers"):
                raise ValueError("原接口有自定义请求头，请先在配置文件中核对并移除。")
            api["headers"] = {}  # 不向新地址透传 Claude Code 的代理凭据
            if old.get("key") and old["key"] == api.get("key"):
                raise ValueError("地址或协议已变更，请更换密钥。")
            previous = old.get("key_env") or ("OPENAI_API_KEY" if old.get("format") == "openai"
                                               else "ANTHROPIC_API_KEY")
            if old and auth == 0 and previous == api["key_env"]:
                if not messagebox.askyesno("确认密钥用途", f"允许向 {base} 发送 {previous} 中的密钥？",
                                           parent=self):
                    raise ValueError("未更改配置。")
        target.update(backend="api", api=api)
        return chat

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
        profile = (chat.pop("profiles", None) or [{}])[self.profile.current()]
        config = {**chat, **profile}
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
                code = re.search(r"接口报错 (\d{3})", str(e))
                result.put("连接失败，请检查地址、模型和凭据。" + (" HTTP " + code[1] if code else ""))
            else:
                result.put("测试成功，已收到模型回复。")

        def poll():
            try:
                self.status.configure(text=result.get_nowait())
            except queue.Empty:
                self.after(100, poll)
                return
            self.test.configure(state="normal")

        self.test.configure(state="disabled")
        self.status.configure(text="正在测试…")
        threading.Thread(target=run, daemon=True).start()
        poll()
