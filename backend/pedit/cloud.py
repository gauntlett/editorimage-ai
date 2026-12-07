"""Modelli di immagini via API, con la chiave di chi usa l'editor.

Accanto all'IA locale (rembg, OpenCV, ComfyUI) pedit sa usare servizi in rete:
generazione da testo, modifica da immagine (image-to-image), riempimento con
maschera, descrizione di un'immagine (image-to-text), upscale e scontorno.
Ogni servizio dichiara in ``fa`` i compiti che sa fare e per ognuno un modello
predefinito, che si cambia nelle impostazioni.

- ``openai``: GPT Image (``/images/generations`` e ``/images/edits``), visione
  con ``/chat/completions``. Lo stesso protocollo vale per ``custom``: qualunque
  servizio compatibile OpenAI (anche locale) con indirizzo e chiave;
- ``gemini``: Google Gemini immagini ("Nano Banana") con ``generateContent``;
- ``stability``: Stability AI v2beta (generate, inpaint, upscale, remove-background);
- ``openrouter``: modelli di immagini via chat con ``modalities: ["image"]``;
- ``replicate``: qualunque modello ``owner/nome`` (FLUX e simili);
- ``anthropic``: Claude per descrivere le immagini;
- ``ollama``: un modello di visione sul computer, senza chiave;
- ``brave``: Brave Search, non un modello: ricerca web e di immagini per
  ``web.py``. Sta qui per avere la chiave nello stesso posto delle altre.

Le chiavi stanno in ``~/.pedit/ai_api.json``, mai nel documento. Se manca, vale
quella dell'assistente (``llm.json``, stessi id) o la variabile d'ambiente: una
chiave OpenAI incollata una volta serve alla chat e alle immagini.

Qui si parla con i servizi e basta: immagini PIL in entrata e in uscita. Dove
mettere il risultato nel documento lo decide ``Store``. Le chiamate HTTP
passano tutte da ``_http``, cosi' i test la sostituiscono e non vanno in rete.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

COMPITI = ("generate", "edit", "inpaint", "describe", "upscale", "cutout", "search")

PROVIDERS: list[dict] = [
    {"id": "openai", "nome": "OpenAI (GPT Image)", "tipo": "openai", "chiave": True, "env": "OPENAI_API_KEY",
     "base": "https://api.openai.com/v1",
     "fa": {"generate": "gpt-image-2.6-sunburst", "edit": "gpt-image-2.6-sunburst",
            "inpaint": "gpt-image-2.6-sunburst", "describe": "gpt-5-mini"},
     "suggeriti": ["gpt-image-2.6-sunburst", "gpt-image-2.6-flare", "gpt-5", "gpt-5-mini"],
     "nota": "Key from platform.openai.com. The same key as the assistant works."},
    {"id": "gemini", "nome": "Google Gemini (Nano Banana)", "tipo": "gemini", "chiave": True, "env": "GEMINI_API_KEY",
     "base": "https://generativelanguage.googleapis.com/v1beta",
     "fa": {"generate": "gemini-2.5-flash-image", "edit": "gemini-2.5-flash-image",
            "inpaint": "gemini-2.5-flash-image", "describe": "gemini-2.5-flash"},
     "suggeriti": ["gemini-2.5-flash-image", "gemini-3-pro-image-preview", "gemini-2.5-flash", "gemini-2.5-pro"],
     "nota": "Key from aistudio.google.com"},
    {"id": "stability", "nome": "Stability AI", "tipo": "stability", "chiave": True, "env": "STABILITY_API_KEY",
     "base": "https://api.stability.ai",
     "fa": {"generate": "core", "edit": "sd3.5-large", "inpaint": "inpaint", "upscale": "fast",
            "cutout": "remove-background"},
     "suggeriti": ["core", "ultra", "sd3.5-large", "sd3.5-large-turbo", "sd3.5-medium", "fast", "conservative"],
     "nota": "Key from platform.stability.ai. Also does upscale and background removal."},
    {"id": "openrouter", "nome": "OpenRouter", "tipo": "openrouter", "chiave": True, "env": "OPENROUTER_API_KEY",
     "base": "https://openrouter.ai/api/v1",
     "fa": {"generate": "google/gemini-2.5-flash-image", "edit": "google/gemini-2.5-flash-image",
            "inpaint": "google/gemini-2.5-flash-image", "describe": "google/gemini-2.5-flash"},
     "suggeriti": ["google/gemini-2.5-flash-image", "openai/gpt-5-image", "google/gemini-2.5-flash"],
     "nota": "One key for many image and vision models: openrouter.ai"},
    {"id": "replicate", "nome": "Replicate", "tipo": "replicate", "chiave": True, "env": "REPLICATE_API_TOKEN",
     "base": "https://api.replicate.com/v1",
     "fa": {"generate": "black-forest-labs/flux-schnell", "edit": "black-forest-labs/flux-kontext-pro",
            "inpaint": "black-forest-labs/flux-fill-pro"},
     "suggeriti": ["black-forest-labs/flux-schnell", "black-forest-labs/flux-1.1-pro",
                   "black-forest-labs/flux-kontext-pro", "black-forest-labs/flux-fill-pro"],
     "nota": "Any owner/model from replicate.com (prompt, image, mask inputs)"},
    {"id": "anthropic", "nome": "Anthropic (Claude vision)", "tipo": "anthropic", "chiave": True,
     "env": "ANTHROPIC_API_KEY", "base": "https://api.anthropic.com/v1",
     "fa": {"describe": "claude-sonnet-5-5"},
     "suggeriti": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"],
     "nota": "Describes images. The same key as the assistant works."},
    {"id": "ollama", "nome": "Ollama (on this computer)", "tipo": "openai", "chiave": False,
     "base": "http://localhost:11434/v1", "fa": {"describe": "qwen2.5vl"},
     "suggeriti": ["qwen2.5vl", "llava", "gemma3"],
     "nota": "A local vision model: ollama pull qwen2.5vl"},
    {"id": "brave", "nome": "Brave Search (web search)", "tipo": "brave", "chiave": True, "env": "BRAVE_API_KEY",
     "base": "https://api.search.brave.com/res/v1", "fa": {"search": "web"}, "suggeriti": ["web"],
     "nota": "Lets the assistant search the whole web for pages and images. Key from "
             "api-dashboard.search.brave.com (free plan). Without it: Wikipedia, Openverse, Wikimedia Commons."},
    {"id": "custom", "nome": "Other (OpenAI compatible)", "tipo": "openai", "chiave": True, "base": "",
     "fa": {"generate": "", "edit": "", "inpaint": "", "describe": ""}, "suggeriti": [],
     "nota": "Any service exposing /images/generations, /images/edits or /chat/completions"},
]

# Modelli suggeriti PER COMPITO: un modello che descrive (gpt-5) non fa immagini,
# e uno che fa immagini non descrive. Un servizio o un
# compito che manca qui ripiega sull'elenco "suggeriti" del servizio.
_OPENAI_IMG = ["gpt-image-2.6-sunburst", "gpt-image-2.6-flare"]
_GEMINI_IMG = ["gemini-2.5-flash-image", "gemini-3-pro-image-preview"]
_OPENROUTER_IMG = ["google/gemini-2.5-flash-image", "openai/gpt-5-image"]
PER_COMPITO: dict[str, dict[str, list[str]]] = {
    "openai": {"generate": _OPENAI_IMG, "edit": _OPENAI_IMG, "inpaint": _OPENAI_IMG,
               "describe": ["gpt-5", "gpt-5-mini"]},
    "gemini": {"generate": _GEMINI_IMG, "edit": _GEMINI_IMG, "inpaint": _GEMINI_IMG,
               "describe": ["gemini-2.5-flash", "gemini-2.5-pro"]},
    "stability": {"generate": ["core", "ultra", "sd3.5-large", "sd3.5-large-turbo", "sd3.5-medium"],
                  "edit": ["sd3.5-large", "sd3.5-large-turbo", "sd3.5-medium", "ultra"],
                  "inpaint": ["inpaint"], "upscale": ["fast", "conservative"], "cutout": ["remove-background"]},
    "openrouter": {"generate": _OPENROUTER_IMG, "edit": _OPENROUTER_IMG, "inpaint": _OPENROUTER_IMG,
                   "describe": ["google/gemini-2.5-flash"]},
    "replicate": {"generate": ["black-forest-labs/flux-schnell", "black-forest-labs/flux-1.1-pro"],
                  "edit": ["black-forest-labs/flux-kontext-pro"], "inpaint": ["black-forest-labs/flux-fill-pro"]},
}


def suggeriti(p: dict, compito: str) -> list[str]:
    return PER_COMPITO.get(p["id"], {}).get(compito) or list(p.get("suggeriti", []))


# Due parole accanto al nome nell'elenco della UI: quando sceglierlo.
NOTE_MODELLI: dict[str, str] = {
    "gpt-image-2.6-sunburst": "best for edits (recommended)",
    "gpt-image-2.6-flare": "faster, a bit less detail",
    "gpt-5": "best image descriptions",
    "gpt-5-mini": "cheaper, fine for most descriptions",
}


class CloudError(RuntimeError):
    pass


def provider(pid: str) -> dict:
    p = next((p for p in PROVIDERS if p["id"] == pid), None)
    if p is None:
        raise CloudError(f"unknown AI service {pid!r}; available: {', '.join(x['id'] for x in PROVIDERS)}")
    return p


def ids() -> list[str]:
    return [p["id"] for p in PROVIDERS]


# --------------------------------------------------------------------------
# configurazione (solo su questa macchina)
# --------------------------------------------------------------------------


def _file() -> Path:
    base = Path(os.environ.get("PEDIT_HOME") or (Path.home() / ".pedit"))
    base.mkdir(parents=True, exist_ok=True)
    return base / "ai_api.json"


def carica() -> dict:
    try:
        cfg = json.loads(_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    cfg.setdefault("default", "")
    for k in ("chiavi", "modelli", "indirizzi", "qualita", "complessita"):
        cfg.setdefault(k, {})
    return cfg


# Qualita' delle immagini GPT Image (parametro "quality" di /images/generations
# e /images/edits). GPT Image 2.6 accetta anche xhigh e max; un modello che
# non le conosce le rifiuta e l'errore del servizio arriva cosi' com'e'.
# Non impostata = non si manda, e decide OpenAI.
QUALITA = ("auto", "low", "medium", "high", "xhigh", "max")


def qualita(p: dict, cfg: dict | None = None) -> str:
    cfg = cfg or carica()
    return cfg["qualita"].get(p["id"], "")


# Complessita' (parametro "complexity", GPT Image 2.6): quanto il modello ragiona
# sulla scena prima di disegnarla. Non impostata = non si manda, e OpenAI usa high.
# Ai modelli che non la conoscono non si manda mai.
COMPLESSITA = ("low", "medium", "high")


def complessita(p: dict, cfg: dict | None = None) -> str:
    cfg = cfg or carica()
    return cfg["complessita"].get(p["id"], "")


def salva(cfg: dict) -> None:
    f = _file()
    tmp = f.with_name(f"~{f.name}")
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, f)
    try:
        os.chmod(f, 0o600)
    except OSError:
        pass


def imposta(provider_id: str, chiave: str | None = None, modelli: dict | None = None,
            indirizzo: str | None = None, default: bool | None = None,
            quality: str | None = None, complexity: str | None = None) -> dict:
    """Aggiorna la configurazione. ``chiave=""`` la cancella, ``None`` la lascia com'e'.

    ``default=True`` fa di questo servizio quello che ``backend="auto"`` usa per
    generare e riempire; ``False`` lo toglie (si torna all'IA locale).
    ``quality`` (solo servizi tipo OpenAI): una di ``QUALITA``; ``""`` la toglie.
    ``complexity`` (idem): una di ``COMPLESSITA``; ``""`` la toglie.
    """
    p = provider(provider_id)
    cfg = carica()
    if quality is not None:
        q = quality.strip().lower()
        if q and p["tipo"] != "openai":
            raise CloudError(f"{p['nome']} has no quality setting (only OpenAI-type services)")
        if q and q not in QUALITA:
            raise CloudError(f"quality must be one of {', '.join(QUALITA)} (or empty to unset)")
        if q:
            cfg["qualita"][provider_id] = q
        else:
            cfg["qualita"].pop(provider_id, None)
    if complexity is not None:
        c = complexity.strip().lower()
        if c and p["tipo"] != "openai":
            raise CloudError(f"{p['nome']} has no complexity setting (only OpenAI-type services)")
        if c and c not in COMPLESSITA:
            raise CloudError(f"complexity must be one of {', '.join(COMPLESSITA)} (or empty to unset)")
        if c:
            cfg["complessita"][provider_id] = c
        else:
            cfg["complessita"].pop(provider_id, None)
    if chiave is not None:
        if chiave.strip():
            cfg["chiavi"][provider_id] = chiave.strip()
        else:
            cfg["chiavi"].pop(provider_id, None)
    if modelli:
        attuali = cfg["modelli"].setdefault(provider_id, {})
        for compito, nome in modelli.items():
            if compito not in p["fa"]:
                raise CloudError(f"{p['nome']} does not do {compito}; it does {', '.join(p['fa'])}")
            if nome is None:
                continue
            if str(nome).strip():
                attuali[compito] = str(nome).strip()
            else:
                attuali.pop(compito, None)
    if indirizzo is not None:
        cfg["indirizzi"][provider_id] = indirizzo.strip().rstrip("/")
    if default is True:
        cfg["default"] = provider_id
    elif default is False and cfg["default"] == provider_id:
        cfg["default"] = ""
    salva(cfg)
    return stato()


def _chiave(p: dict, cfg: dict) -> str:
    k = cfg["chiavi"].get(p["id"])
    if k:
        return k
    try:
        from . import llm

        k = llm.carica()["chiavi"].get(p["id"], "")
    except Exception:  # noqa: BLE001 - la configurazione della chat non e' obbligatoria
        k = ""
    return k or (os.environ.get(p["env"], "") if p.get("env") else "")


def modello(p: dict, compito: str, cfg: dict | None = None) -> str:
    cfg = cfg or carica()
    return (cfg["modelli"].get(p["id"]) or {}).get(compito) or p["fa"].get(compito, "")


def _indirizzo(p: dict, cfg: dict) -> str:
    return (cfg["indirizzi"].get(p["id"]) or p.get("base", "")).rstrip("/")


def _pronto(p: dict, cfg: dict, compito: str | None = None) -> str | None:
    """None se il servizio si puo' usare (per ``compito``), altrimenti il motivo in parole."""
    if compito is not None and compito not in p["fa"]:
        return f"{p['nome']} does not do {compito}"
    if p["chiave"] and not _chiave(p, cfg):
        return f"paste the {p['nome']} API key"
    if not _indirizzo(p, cfg):
        return "the service address is missing"
    if compito is not None and not modello(p, compito, cfg):
        return f"type the model for {compito}"
    return None


def _maschera(k: str) -> str:
    return "" if not k else (k[:4] + "…" + k[-4:] if len(k) > 12 else "••••")


def stato() -> dict:
    """Quello che vede la UI (e l'agente): mai le chiavi intere."""
    cfg = carica()
    elenco = []
    for p in PROVIDERS:
        k = _chiave(p, cfg)
        elenco.append({
            "id": p["id"], "nome": p["nome"], "vuole_chiave": p["chiave"], "nota": p.get("nota", ""),
            "fa": list(p["fa"]), "modelli": {c: modello(p, c, cfg) for c in p["fa"]},
            "qualita": qualita(p, cfg), "complessita": complessita(p, cfg), "suggeriti_per": {c: suggeriti(p, c) for c in p["fa"]},
            "note_modelli": NOTE_MODELLI,
            "suggeriti": p.get("suggeriti", []), "indirizzo": _indirizzo(p, cfg),
            "indirizzo_modificabile": p["tipo"] == "openai",
            "chiave": _maschera(k), "chiave_da_altrove": bool(k) and p["id"] not in cfg["chiavi"],
            "pronto": _pronto(p, cfg) is None, "motivo": _pronto(p, cfg),
        })
    return {"default": cfg["default"], "providers": elenco}


def riassunto() -> dict:
    """Per ai_status: quali servizi sono pronti e per cosa."""
    cfg = carica()
    pronti = {p["id"]: list(p["fa"]) for p in PROVIDERS if p["chiave"] and _pronto(p, cfg) is None}
    return {"default": cfg["default"] or None, "ready": pronti,
            "hint": "" if pronti else "paste an API key in AI models settings (OpenAI, Gemini, Stability, "
                                      "OpenRouter, Replicate, Anthropic) to use online models"}


def scegli(compito: str, backend: str = "auto") -> str | None:
    """Il servizio da usare per ``compito``.

    ``backend`` = id di un servizio -> quello (con errore chiaro se non va);
    ``auto`` -> il servizio predefinito se sa farlo, altrimenti None (IA locale).
    Per ``describe``, che in locale non c'e', ``auto`` prende il primo con la chiave.
    """
    cfg = carica()
    if backend not in ("auto", None):
        p = provider(backend)
        motivo = _pronto(p, cfg, compito)
        if motivo:
            raise CloudError(motivo)
        return p["id"]
    d = cfg["default"]
    if d and d in ids() and _pronto(provider(d), cfg, compito) is None:
        return d
    if compito == "describe":
        for p in PROVIDERS:
            if p["chiave"] and _pronto(p, cfg, compito) is None:
                return p["id"]
    return None


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------


def _http(method: str, url: str, headers: dict, body: bytes | None = None,
          timeout: float = 300.0) -> tuple[int, dict, bytes]:
    """L'unica uscita verso la rete. Ritorna (stato, header, corpo) anche per gli errori HTTP."""
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers or {}), exc.read()
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        host = urllib.parse.urlsplit(url).netloc
        raise CloudError(f"cannot reach {host}: {exc}") from exc


def _errore(nome: str, stato: int, corpo: bytes) -> CloudError:
    testo = corpo.decode("utf-8", "replace")
    try:
        j = json.loads(testo)
        e = j.get("error") if isinstance(j, dict) else None
        if isinstance(e, dict):
            testo = e.get("message") or json.dumps(e)
        elif isinstance(e, str):
            testo = e
        elif isinstance(j, dict) and j.get("errors"):
            testo = "; ".join(map(str, j["errors"]))
        elif isinstance(j, dict) and j.get("detail"):
            testo = str(j["detail"])
    except ValueError:
        pass
    if stato in (401, 403):
        return CloudError(f"{nome}: invalid key or missing permissions ({stato}): {testo[:300]}")
    if stato == 402:
        return CloudError(f"{nome}: out of credits ({testo[:300]})")
    if stato == 429:
        return CloudError(f"{nome}: rate limit or quota reached, retry later ({testo[:300]})")
    return CloudError(f"{nome} refused the request ({stato}): {testo[:400]}")


def _json(nome: str, method: str, url: str, headers: dict, body: dict | None = None,
          timeout: float = 300.0) -> Any:
    h = {"Content-Type": "application/json", **headers}
    stato, _, corpo = _http(method, url, h, json.dumps(body).encode() if body is not None else None, timeout)
    if stato >= 400:
        raise _errore(nome, stato, corpo)
    try:
        return json.loads(corpo or b"{}")
    except ValueError as exc:
        raise CloudError(f"{nome}: the answer is not JSON") from exc


def _multipart(campi: dict[str, Any]) -> tuple[bytes, str]:
    """Campi testo e file (``(nome_file, bytes, mime)``). Le liste ripetono il campo."""
    b = uuid.uuid4().hex
    parti: list[bytes] = []
    for k, v in campi.items():
        for x in (v if isinstance(v, list) else [v]):
            if x is None:
                continue
            if isinstance(x, tuple):
                fname, data, mime = x
                parti.append(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fname}\"\r\n"
                             f"Content-Type: {mime}\r\n\r\n".encode() + data + b"\r\n")
            else:
                parti.append(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{x}\r\n".encode())
    parti.append(f"--{b}--\r\n".encode())
    return b"".join(parti), f"multipart/form-data; boundary={b}"


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _data_uri(img: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(_png(img.convert("RGB"))).decode()


# OpenAI: un'immagine dentro un corpo JSON e' un data URI di al massimo 20.971.520 caratteri
_URI_MAX = 20_971_520


def _uri_png(img: Image.Image, nome: str = "image") -> str:
    """Data URI che tiene la trasparenza. Una foto troppo pesante in PNG parte in JPEG."""
    uri = "data:image/png;base64," + base64.b64encode(_png(img)).decode()
    if len(uri) > _URI_MAX and img.mode != "RGBA":
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=92)
        uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    if len(uri) > _URI_MAX:
        raise CloudError(f"the {nome} is too large to send: edit a smaller area")
    return uri


def _immagine(data: bytes) -> Image.Image:
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        return im.convert("RGBA")
    except OSError as exc:
        raise CloudError("the service did not return an image") from exc


def _scarica(url: str) -> Image.Image:
    if url.startswith("data:"):
        return _immagine(base64.b64decode(url.split(",", 1)[1]))
    stato, _, corpo = _http("GET", url, {"User-Agent": "pedit"})
    if stato >= 400:
        raise CloudError(f"downloading the result failed ({stato})")
    return _immagine(corpo)


def _da_mandare(p: dict, model: str, img: Image.Image) -> Image.Image:
    """L'immagine alla misura in cui la si manda. GPT Image 2.6 la riceve gia' alla misura che
    si chiede indietro (stesso rapporto della sorgente, niente stiramenti); agli altri basta
    il lato lungo a 1024."""
    if p["tipo"] == "openai" and _gpt_image_26(model):
        misura = _misura_libera(*img.size)
        return img if img.size == misura else img.resize(misura, Image.Resampling.LANCZOS)
    return _riduci(img)


def _riduci(img: Image.Image, lato: int = 1024) -> Image.Image:
    k = lato / max(img.size)
    if k >= 1:
        return img
    return img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))), Image.Resampling.LANCZOS)


_RAPPORTI = ("1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9", "9:21")


def rapporto(w: int, h: int, scelte: tuple[str, ...] = _RAPPORTI) -> str:
    """Il rapporto d'aspetto ammesso piu' vicino a w:h."""
    import math

    r = math.log(w / max(h, 1))
    return min(scelte, key=lambda s: abs(math.log(int(s.split(":")[0]) / int(s.split(":")[1])) - r))


def _gpt_image_26(model: str) -> bool:
    """True per GPT Image 2.6 e per le serie che verranno (``gpt-image-2.6-sunburst``, un 2.7...).

    Sono i soli modelli a cui si mandano le opzioni nuove di GPT Image. Tutto il resto
    (un servizio compatibile OpenAI, un id che non si conosce) riceve la richiesta
    semplice di sempre: di quelli non si sa cosa accettano."""
    m = re.search(r"gpt-image-(\d+)(?:\.(\d+))?(?:-|$)", (model or "").strip().lower())
    return bool(m) and (int(m[1]), int(m[2] or 0)) >= (2, 6)


# Misure libere di GPT Image 2.6: lati multipli di 16, rapporto fra 1:3 e 3:1,
# lato fino a 3840, almeno 655.360 pixel. Sopra 2560x1440 OpenAI le chiama
# sperimentali: ci si ferma li'.
_PX_MIN, _PX_MAX, _LATO_MAX = 655_360, 2560 * 1440, 3840


def _misura_libera(w: int, h: int) -> tuple[int, int]:
    """La misura ammessa piu' vicina a ``w x h``: stesso rapporto, quanti pixel si puo'."""
    r = min(3.0, max(1 / 3, w / max(h, 1)))
    area = min(_PX_MAX, max(_PX_MIN, w * h))
    alt = math.sqrt(area / r)
    scelte = []
    for kh in range(-2, 3):
        H = (int(alt) // 16 + kh) * 16
        for kw in range(-1, 2):
            W = (round(H * r / 16) + kw) * 16
            if (min(W, H) >= 16 and max(W, H) <= _LATO_MAX and max(W, H) <= 3 * min(W, H)
                    and _PX_MIN <= W * H <= _PX_MAX):
                scelte.append((abs(math.log(W / H / r)), abs(W * H - area), W, H))
    return min(scelte)[2:]


def _misura_openai(w: int, h: int, model: str) -> str:
    if _gpt_image_26(model):
        return "%dx%d" % _misura_libera(w, h)
    return {"1:1": "1024x1024", "3:2": "1536x1024", "2:3": "1024x1536"}[rapporto(w, h, ("1:1", "3:2", "2:3"))]


# --------------------------------------------------------------------------
# servizi
# --------------------------------------------------------------------------


def _ctx(pid: str, compito: str, opzioni: dict | None = None) -> tuple[dict, str, str, str]:
    """Servizio, chiave, indirizzo e modello per ``compito``. ``opzioni["model"]`` vale per questa
    chiamata al posto di quello delle impostazioni."""
    cfg = carica()
    p = provider(pid)
    model = str((opzioni or {}).get("model") or "").strip()
    # con un modello dato a mano non serve che nelle impostazioni ce ne sia uno
    motivo = _pronto(p, cfg) if model and compito in p["fa"] else _pronto(p, cfg, compito)
    if motivo:
        raise CloudError(motivo)
    return p, _chiave(p, cfg), _indirizzo(p, cfg), model or modello(p, compito, cfg)


# Opzioni di una singola chiamata (da Store, quindi da MCP, chat e UI). Vincono
# sulle impostazioni. Un'opzione chiesta a un servizio che non la sa onorare e'
# un errore detto in chiaro: ignorarla farebbe pagare un risultato diverso da
# quello chiesto.
OPZIONI = ("model", "quality", "complexity", "references", "background", "n", "markup")
MAX_VARIANTI = 4            # OpenAI ne darebbe 10: ogni variante si paga come un'immagine
SFONDI = ("auto", "transparent", "opaque")
MAX_RIFERIMENTI = 15        # GPT Image: 16 immagini in tutto, la prima e' quella da modificare


def _opzioni(p: dict, model: str, opzioni: dict | None, compito: str = "generate") -> dict:
    """Le opzioni convalidate per ``p``/``model``, con le impostazioni dove la chiamata tace."""
    o = {k: v for k, v in (opzioni or {}).items() if v is not None and v != "" and v != []}
    ignote = sorted(set(o) - set(OPZIONI))
    if ignote:
        raise CloudError(f"unknown AI option {', '.join(ignote)}; available: {', '.join(OPZIONI)}")
    openai = p["tipo"] == "openai"
    q = str(o.get("quality") or "").strip().lower()
    if q and not openai:
        raise CloudError(f"{p['nome']} has no quality option (only OpenAI-type services)")
    if q and q not in QUALITA:
        raise CloudError(f"quality must be one of {', '.join(QUALITA)}")
    c = str(o.get("complexity") or "").strip().lower()
    if c and c not in COMPLESSITA:
        raise CloudError(f"complexity must be one of {', '.join(COMPLESSITA)}")
    if c and not (openai and _gpt_image_26(model)):
        raise CloudError(f"complexity needs a GPT Image 2.6 model; {model or p['nome']} does not take it")
    if not c and openai and _gpt_image_26(model):
        c = complessita(p)          # dalle impostazioni, solo per chi la capisce
    rif = list(o.get("references") or [])
    if rif:
        if compito != "edit":
            raise CloudError("reference images only work with edit_image")
        if len(rif) > MAX_RIFERIMENTI:
            raise CloudError(f"at most {MAX_RIFERIMENTI} reference images ({MAX_RIFERIMENTI + 1} images in all)")
        if not (p["tipo"] in ("gemini", "openrouter") or (openai and _gpt_image_26(model))):
            raise CloudError(f"{p['nome']}{' with ' + model if openai and model else ''} does not take reference "
                             "images: use GPT Image 2.6, Gemini or OpenRouter")
    sfondo = str(o.get("background") or "").strip().lower()
    if sfondo and sfondo not in SFONDI:
        raise CloudError(f"background must be one of {', '.join(SFONDI)}")
    if sfondo == "auto":
        sfondo = ""                 # e' il predefinito di OpenAI: non si manda
    if sfondo and compito not in ("generate", "edit"):
        raise CloudError("background only works with generate_image and edit_image")
    if sfondo and not (openai and _gpt_image_26(model)):
        raise CloudError(f"a {sfondo} background needs a GPT Image 2.6 model; "
                         f"{model if openai and model else p['nome']} does not take it")
    try:
        n = int(o.get("n") or 1)
    except (TypeError, ValueError) as exc:
        raise CloudError("n must be a whole number") from exc
    if not 1 <= n <= MAX_VARIANTI:
        raise CloudError(f"n must be between 1 and {MAX_VARIANTI}")
    if n > 1 and compito not in ("generate", "edit"):
        raise CloudError("variants (n) only work with generate_image and edit_image")
    if n > 1 and not (openai and _gpt_image_26(model)):
        raise CloudError(f"{model if openai and model else p['nome']} returns one image per call: "
                         "n needs a GPT Image 2.6 model")
    segni = o.get("markup")
    if segni is not None:
        if compito == "inpaint":
            raise CloudError("markup cannot be combined with a mask: use edit_image, not inpaint")
        if compito != "edit":
            raise CloudError("markup only works with edit_image")
        if not (openai and _gpt_image_26(model)):
            raise CloudError(f"markup-guided edits need a GPT Image 2.6 model; "
                             f"{model if openai and model else p['nome']} does not take them")
    return {"quality": q or qualita(p), "complexity": c, "references": [_riduci(im, 2048) for im in rif],
            "background": sfondo, "n": n, "markup": segni}


def _su_bianco(img: Image.Image) -> Image.Image:
    """RGB con il bianco dove l'immagine e' trasparente (convert("RGB") ci metterebbe il nero)."""
    if img.mode != "RGBA":
        return img.convert("RGB")
    return Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img).convert("RGB")


# per chi riceve le immagini in fila senza sapere quale e' quale
_NOTA_RIFERIMENTI = "\nEdit the first image. The other images are references: use them, do not return them."


def _openai_campi(o: dict) -> dict:
    """I campi facoltativi di una richiesta a GPT Image: solo quelli che hanno un valore."""
    campi = {k: o[k] for k in ("quality", "complexity", "background") if o.get(k)}
    if o.get("background") == "transparent":
        campi["output_format"] = "png"      # la trasparenza vuole png (o webp)
    return campi


def _auth(p: dict, chiave: str) -> dict:
    return {"Authorization": f"Bearer {chiave}"} if chiave else {}


# ---- OpenAI e compatibili ---------------------------------------------------

def _openai_risultato(p: dict, j: dict) -> list[Image.Image]:
    """Tutte le immagini della risposta (una per variante chiesta)."""
    # GPT Image risponde sempre in base64; "url" resta per i servizi compatibili
    out = []
    for data in j.get("data") or []:
        if data.get("b64_json"):
            out.append(_immagine(base64.b64decode(data["b64_json"])))
        elif data.get("url"):
            out.append(_scarica(data["url"]))
    if not out:
        raise CloudError(f"{p['nome']} returned no image")
    return out


def _openai_genera(p, chiave, base, model, prompt, w, h, negative, seed, o):
    body = {"model": model, "prompt": prompt + (f"\nAvoid: {negative}" if negative else ""),
            "n": o.get("n", 1), "size": _misura_openai(w, h, model), **_openai_campi(o)}
    return _openai_risultato(p, _json(p["nome"], "POST", f"{base}/images/generations", _auth(p, chiave), body))


def _openai_modifica_json(p, chiave, base, model, img, prompt, o):
    """Modifica guidata da segni. Il campo ``markup`` e' documentato solo per il corpo JSON,
    con le immagini come data URI: un PNG trasparente grande come la prima immagine, con i
    segni (frecce, cerchi, scritte) che dicono al modello dove e cosa cambiare."""
    w, h = img.size
    segni = o["markup"].convert("RGBA")
    if segni.size != img.size:
        segni = segni.resize(img.size, Image.Resampling.LANCZOS)
    body = {"model": model, "prompt": prompt, "n": o.get("n", 1), "size": _misura_openai(w, h, model),
            "images": [{"image_url": _uri_png(img.convert("RGB"))}] + [
                {"image_url": _uri_png(r.convert("RGBA"), "reference image")} for r in o.get("references") or []],
            "markup": {"image_url": _uri_png(segni, "markup")}, **_openai_campi(o)}
    return _openai_risultato(p, _json(p["nome"], "POST", f"{base}/images/edits", _auth(p, chiave), body))


def _openai_modifica(p, chiave, base, model, img, prompt, o, mask=None):
    if o.get("markup") is not None:
        return _openai_modifica_json(p, chiave, base, model, img, prompt, o)
    w, h = img.size
    campi: dict[str, Any] = {"model": model, "prompt": prompt, "n": o.get("n", 1),
                             "size": _misura_openai(w, h, model)}
    rif = o.get("references") or []
    if rif:
        # piu' immagini: il campo si ripete come image[]; la prima e' quella da modificare
        campi["image[]"] = [("image.png", _png(img.convert("RGBA")), "image/png")] + [
            (f"reference{i}.png", _png(r.convert("RGBA")), "image/png") for i, r in enumerate(rif, 1)]
    else:
        campi["image"] = ("image.png", _png(img.convert("RGBA")), "image/png")
    if mask is not None:
        # OpenAI: la zona da rifare e' quella TRASPARENTE della maschera
        m = Image.new("RGBA", img.size, (0, 0, 0, 255))
        m.putalpha(Image.eval(mask.convert("L").resize(img.size), lambda v: 255 - v))
        campi["mask"] = ("mask.png", _png(m), "image/png")
    campi.update(_openai_campi(o))
    corpo, ctype = _multipart(campi)
    stato, _, risposta = _http("POST", f"{base}/images/edits", {**_auth(p, chiave), "Content-Type": ctype}, corpo)
    if stato >= 400:
        raise _errore(p["nome"], stato, risposta)
    return _openai_risultato(p, json.loads(risposta))


def _openai_descrivi(p, chiave, base, model, img, domanda):
    body = {"model": model, "messages": [{"role": "user", "content": [
        {"type": "text", "text": domanda},
        {"type": "image_url", "image_url": {"url": _data_uri(img)}}]}]}
    j = _json(p["nome"], "POST", f"{base}/chat/completions", _auth(p, chiave), body)
    try:
        testo = j["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise CloudError(f"{p['nome']} returned no text") from exc
    if isinstance(testo, list):
        testo = "".join(x.get("text", "") for x in testo if isinstance(x, dict))
    return (testo or "").strip()


# ---- Gemini -----------------------------------------------------------------

def _gemini(p, chiave, base, model, parti, immagine=True, aspetto=None):
    gen: dict[str, Any] = {}
    if immagine:
        gen["responseModalities"] = ["TEXT", "IMAGE"]
        if aspetto:
            gen["imageConfig"] = {"aspectRatio": aspetto}
    body = {"contents": [{"role": "user", "parts": parti}], **({"generationConfig": gen} if gen else {})}
    url = f"{base}/models/{urllib.parse.quote(model, safe='-._')}:generateContent"
    j = _json(p["nome"], "POST", url, {"x-goog-api-key": chiave}, body)
    testi, immagini = [], []
    for c in j.get("candidates") or []:
        for parte in (c.get("content") or {}).get("parts") or []:
            dati = parte.get("inlineData") or parte.get("inline_data")
            if dati and dati.get("data"):
                immagini.append(_immagine(base64.b64decode(dati["data"])))
            elif parte.get("text"):
                testi.append(parte["text"])
    if immagine:
        if not immagini:
            motivo = " ".join(testi)[:300] or (j.get("promptFeedback") or {}).get("blockReason", "")
            raise CloudError(f"{p['nome']} returned no image{': ' + motivo if motivo else ''}")
        return immagini[0]
    return "\n".join(testi).strip()


def _parte_img(img: Image.Image) -> dict:
    return {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(_png(img.convert("RGB"))).decode()}}


# ---- Stability --------------------------------------------------------------

def _stability(p, chiave, base, percorso, campi):
    corpo, ctype = _multipart({**campi, "output_format": "png"})
    stato, _, risposta = _http("POST", f"{base}/v2beta/{percorso}",
                               {"Authorization": f"Bearer {chiave}", "Accept": "image/*", "Content-Type": ctype}, corpo)
    if stato >= 400:
        raise _errore(p["nome"], stato, risposta)
    return _immagine(risposta)


def _file_png(img: Image.Image, nome: str = "image.png") -> tuple:
    return (nome, _png(img), "image/png")


# ---- OpenRouter ---------------------------------------------------------------

def _openrouter_img(p, chiave, base, model, testo, immagini, aspetto=None):
    contenuto: list[dict] = [{"type": "text", "text": testo}]
    contenuto += [{"type": "image_url", "image_url": {"url": _data_uri(im)}} for im in immagini]
    body: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": contenuto}],
                            "modalities": ["image", "text"]}
    if aspetto:
        body["image_config"] = {"aspect_ratio": aspetto}
    j = _json(p["nome"], "POST", f"{base}/chat/completions", _auth(p, chiave), body)
    try:
        msg = j["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise CloudError(f"{p['nome']} returned no answer") from exc
    for im in msg.get("images") or []:
        url = (im.get("image_url") or {}).get("url") if isinstance(im, dict) else None
        if url:
            return _scarica(url)
    raise CloudError(f"{p['nome']} returned no image (is {model} an image model?)")


# ---- Replicate ----------------------------------------------------------------

def _replicate(p, chiave, base, model, entrate, attesa: float = 600.0):
    if "/" not in model:
        raise CloudError("a Replicate model is owner/name, e.g. black-forest-labs/flux-schnell")
    owner_nome, _, versione = model.partition(":")
    h = {**_auth(p, chiave), "Prefer": "wait=60"}
    if versione:
        j = _json(p["nome"], "POST", f"{base}/predictions", h, {"version": versione, "input": entrate})
    else:
        j = _json(p["nome"], "POST", f"{base}/models/{owner_nome}/predictions", h, {"input": entrate})
    t0 = time.monotonic()
    while j.get("status") not in ("succeeded", "failed", "canceled"):
        if time.monotonic() - t0 > attesa:
            raise CloudError(f"{p['nome']}: the prediction took too long")
        time.sleep(1.5)
        url = (j.get("urls") or {}).get("get") or f"{base}/predictions/{j.get('id')}"
        j = _json(p["nome"], "GET", url, _auth(p, chiave))
    if j.get("status") != "succeeded":
        raise CloudError(f"{p['nome']}: {j.get('error') or j.get('status')}")
    out = j.get("output")
    if isinstance(out, list):
        out = out[0] if out else None
    if not isinstance(out, str):
        raise CloudError(f"{p['nome']} returned no image")
    return _scarica(out)


def _replicate_img_key(model: str) -> str:
    return "input_image" if "kontext" in model else "image"


# ---- Anthropic ----------------------------------------------------------------

def _anthropic_descrivi(p, chiave, base, model, img, domanda):
    body = {"model": model, "max_tokens": 1024, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                      "data": base64.b64encode(_png(img.convert("RGB"))).decode()}},
        {"type": "text", "text": domanda}]}]}
    j = _json(p["nome"], "POST", f"{base}/messages", {"x-api-key": chiave, "anthropic-version": "2023-06-01"}, body)
    return "".join(b.get("text", "") for b in j.get("content") or [] if b.get("type") == "text").strip()


# --------------------------------------------------------------------------
# compiti
# --------------------------------------------------------------------------


def generate_n(pid: str, prompt: str, width: int, height: int, negative: str | None = None,
               seed: int | None = None, opzioni: dict | None = None) -> list[Image.Image]:
    """Tutte le varianti chieste con ``opzioni["n"]`` (di solito una: piu' d'una solo GPT Image 2.6)."""
    p, chiave, base, model = _ctx(pid, "generate", opzioni)
    o = _opzioni(p, model, opzioni)
    if p["tipo"] == "openai":
        return _openai_genera(p, chiave, base, model, prompt, width, height, negative, seed, o)
    return [_genera(p, chiave, base, model, prompt, width, height, negative, seed)]


def generate(pid: str, prompt: str, width: int, height: int, negative: str | None = None,
             seed: int | None = None, opzioni: dict | None = None) -> Image.Image:
    return generate_n(pid, prompt, width, height, negative, seed, opzioni)[0]


def _genera(p, chiave, base, model, prompt, width, height, negative, seed) -> Image.Image:
    """Generazione con i servizi che ridanno una sola immagine."""
    t = p["tipo"]
    if t == "gemini":
        testo = prompt + (f"\nAvoid: {negative}" if negative else "")
        return _gemini(p, chiave, base, model, [{"text": testo}], aspetto=rapporto(width, height))
    if t == "stability":
        campi = {"prompt": prompt, "negative_prompt": negative, "aspect_ratio": rapporto(
            width, height, ("1:1", "2:3", "3:2", "4:5", "5:4", "9:16", "16:9", "21:9", "9:21")),
            "seed": seed if seed is not None and seed >= 0 else None}
        if model.startswith("sd3"):
            return _stability(p, chiave, base, "stable-image/generate/sd3", {**campi, "model": model})
        return _stability(p, chiave, base, f"stable-image/generate/{model}", campi)
    if t == "openrouter":
        return _openrouter_img(p, chiave, base, model, prompt + (f"\nAvoid: {negative}" if negative else ""), [],
                               aspetto=rapporto(width, height))
    if t == "replicate":
        entrate: dict[str, Any] = {"prompt": prompt, "aspect_ratio": rapporto(width, height), "output_format": "png"}
        if seed is not None and seed >= 0:
            entrate["seed"] = int(seed)
        return _replicate(p, chiave, base, model, entrate)
    raise CloudError(f"{p['nome']} does not generate images")


def edit(pid: str, img: Image.Image, prompt: str, strength: float = 0.6, seed: int | None = None,
         opzioni: dict | None = None) -> Image.Image:
    """Image-to-image: la stessa immagine cambiata secondo il prompt. Ritorna la misura di ``img``."""
    return edit_n(pid, img, prompt, strength, seed, opzioni)[0]


def edit_n(pid: str, img: Image.Image, prompt: str, strength: float = 0.6, seed: int | None = None,
           opzioni: dict | None = None) -> list[Image.Image]:
    """Come ``edit``, con tutte le varianti chieste con ``opzioni["n"]``."""
    p, chiave, base, model = _ctx(pid, "edit", opzioni)
    o = _opzioni(p, model, opzioni, "edit")
    t = p["tipo"]
    rif = o["references"]
    testo = prompt + (_NOTA_RIFERIMENTI if rif else "")
    src = _da_mandare(p, model, img.convert("RGB"))
    if t == "openai":
        out = _openai_modifica(p, chiave, base, model, src, prompt, o)
    elif o["n"] > 1:        # _opzioni l'ha gia' rifiutato: qui non si arriva
        raise CloudError(f"{p['nome']} returns one image per call")
    elif t == "gemini":
        out = _gemini(p, chiave, base, model, [{"text": testo}, _parte_img(src)] + [
            _parte_img(_su_bianco(r)) for r in rif], aspetto=rapporto(*src.size))
    elif t == "stability":
        campi = {"prompt": prompt, "image": _file_png(src), "strength": f"{min(1.0, max(0.0, strength)):.2f}",
                 "seed": seed if seed is not None and seed >= 0 else None}
        if model == "ultra":
            out = _stability(p, chiave, base, "stable-image/generate/ultra", campi)
        else:
            out = _stability(p, chiave, base, "stable-image/generate/sd3",
                             {**campi, "mode": "image-to-image", "model": model if model.startswith("sd3") else "sd3.5-large"})
    elif t == "openrouter":
        out = _openrouter_img(p, chiave, base, model, testo, [src] + [_su_bianco(r) for r in rif])
    elif t == "replicate":
        entrate = {"prompt": prompt, _replicate_img_key(model): _data_uri(src), "output_format": "png"}
        if "kontext" not in model:
            entrate["prompt_strength"] = float(strength)
        out = _replicate(p, chiave, base, model, entrate)
    else:
        raise CloudError(f"{p['nome']} does not edit images")
    # con lo sfondo trasparente chiesto, l'alpha del risultato e' il risultato
    modo = "RGBA" if o["background"] == "transparent" else "RGB"
    return [x.convert(modo).resize(img.size, Image.Resampling.LANCZOS) for x in (out if isinstance(out, list) else [out])]


def inpaint(pid: str, img: Image.Image, mask: Image.Image, prompt: str, seed: int | None = None,
            opzioni: dict | None = None) -> Image.Image:
    """Rifa la zona bianca di ``mask``. Ritorna un'immagine grande come ``img``.

    I servizi senza maschera (Gemini, OpenRouter) ricevono la maschera come
    seconda immagine con un'istruzione; in ogni caso ``Store`` tiene solo la
    zona mascherata, quindi un ritocco fuori zona non passa.
    """
    p, chiave, base, model = _ctx(pid, "inpaint", opzioni)
    o = _opzioni(p, model, opzioni, "inpaint")
    t = p["tipo"]
    src = _da_mandare(p, model, img.convert("RGB"))
    m = mask.convert("L").resize(src.size, Image.Resampling.BILINEAR)
    istruzione = (f"Edit the first image: change ONLY the area that is white in the second image (a mask) so it "
                  f"shows: {prompt}. Keep everything else identical, same framing and size, seamless.")
    if t == "openai":
        out = _openai_modifica(p, chiave, base, model, src, prompt, o, mask=m)[0]
    elif t == "stability":
        out = _stability(p, chiave, base, "stable-image/edit/inpaint", {
            "prompt": prompt, "image": _file_png(src), "mask": _file_png(m, "mask.png"),
            "seed": seed if seed is not None and seed >= 0 else None})
    elif t == "gemini":
        out = _gemini(p, chiave, base, model, [{"text": istruzione}, _parte_img(src), _parte_img(m.convert("RGB"))],
                      aspetto=rapporto(*src.size))
    elif t == "openrouter":
        out = _openrouter_img(p, chiave, base, model, istruzione, [src, m.convert("RGB")])
    elif t == "replicate":
        out = _replicate(p, chiave, base, model, {"prompt": prompt, "image": _data_uri(src),
                                                  "mask": _data_uri(m.convert("RGB")), "output_format": "png"})
    else:
        raise CloudError(f"{p['nome']} does not fill images")
    return out.convert("RGB").resize(img.size, Image.Resampling.LANCZOS)


def describe(pid: str, img: Image.Image, question: str | None = None) -> str:
    p, chiave, base, model = _ctx(pid, "describe")
    domanda = question or ("Describe this image precisely: subject, setting, composition, light, colors, "
                           "style, and any visible text. Be concise.")
    src = _riduci(img.convert("RGB"), 1536)
    t = p["tipo"]
    if t == "openai":
        return _openai_descrivi(p, chiave, base, model, src, domanda)
    if t == "openrouter":
        return _openai_descrivi(p, chiave, base, model, src, domanda)
    if t == "gemini":
        return _gemini(p, chiave, base, model, [{"text": domanda}, _parte_img(src)], immagine=False)
    if t == "anthropic":
        return _anthropic_descrivi(p, chiave, base, model, src, domanda)
    raise CloudError(f"{p['nome']} does not describe images")


def upscale(pid: str, img: Image.Image) -> Image.Image:
    p, chiave, base, model = _ctx(pid, "upscale")
    if p["tipo"] != "stability":
        raise CloudError(f"{p['nome']} does not upscale")
    src = img.convert("RGB")
    if model == "fast":
        return _stability(p, chiave, base, "stable-image/upscale/fast", {"image": _file_png(src)})
    return _stability(p, chiave, base, f"stable-image/upscale/{model}",
                      {"image": _file_png(src), "prompt": "high quality, detailed photo"})


def cutout(pid: str, img: Image.Image) -> Image.Image:
    """Maschera L del soggetto (255 = soggetto) dallo scontorno del servizio."""
    p, chiave, base, _ = _ctx(pid, "cutout")
    if p["tipo"] != "stability":
        raise CloudError(f"{p['nome']} does not remove backgrounds")
    out = _stability(p, chiave, base, "stable-image/edit/remove-background", {"image": _file_png(img.convert("RGB"))})
    return out.getchannel("A").resize(img.size, Image.Resampling.BILINEAR)
