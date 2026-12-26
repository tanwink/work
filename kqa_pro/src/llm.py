import json
import re
import time

import requests

from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL


class LLMError(RuntimeError):
    pass


def chat(prompt, system=None, temperature=0.0, max_tokens=400, json_mode=False, retries=3, timeout=90):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    payload = {"model": LLM_MODEL, "messages": msgs, "temperature": temperature, "max_tokens": max_tokens}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    last = None
    for i in range(retries):
        try:
            r = requests.post(
                LLM_BASE_URL + "/chat/completions",
                headers={"Authorization": "Bearer " + LLM_API_KEY, "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
            if r.status_code != 200:
                last = "HTTP %s: %s" % (r.status_code, r.text[:200])
                time.sleep(1.5 * (i + 1))
                continue
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            last = repr(e)
            time.sleep(1.5 * (i + 1))
    raise LLMError(str(last))


def parse_json(text):
    if not text:
        return {}
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return {}


def chat_json(prompt, system=None, temperature=0.0, max_tokens=300, retries=3):
    for _ in range(retries):
        txt = chat(prompt, system=system, temperature=temperature, max_tokens=max_tokens, json_mode=True, retries=2)
        obj = parse_json(txt)
        if obj:
            return obj
    return {}
