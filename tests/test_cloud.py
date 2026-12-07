"""Servizi in rete con la chiave dell'utente: richieste giuste, risposte lette, errori chiari.

Niente rete: ``cloud._http`` e' sostituita da un finto server che registra cosa
riceve e risponde come il servizio vero.
"""

import base64
import io
import json

import pytest
from PIL import Image

from pedit import ai, cloud, llm, render
from pedit.store import EditError

from conftest import px


def _png(color=(0, 200, 0), size=(64, 48)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _b64(color=(0, 200, 0), size=(64, 48)):
    return base64.b64encode(_png(color, size)).decode()


class Finto:
    """Risponde in ordine con le risposte date; registra le richieste."""

    def __init__(self, *risposte):
        self.risposte = list(risposte)
        self.richieste = []

    def __call__(self, method, url, headers, body=None, timeout=300.0):
        self.richieste.append({"method": method, "url": url, "headers": headers, "body": body})
        stato, corpo = self.risposte.pop(0)
        if isinstance(corpo, (dict, list)):
            corpo = json.dumps(corpo).encode()
        return stato, {}, corpo

    def json(self, i=0):
        return json.loads(self.richieste[i]["body"])


@pytest.fixture
def finto(monkeypatch):
    def fai(*risposte):
        f = Finto(*risposte)
        monkeypatch.setattr(cloud, "_http", f)
        return f
    return fai


@pytest.fixture(autouse=True)
def _senza_chiavi(monkeypatch):
    for p in cloud.PROVIDERS:
        if p.get("env"):
            monkeypatch.delenv(p["env"], raising=False)


def test_status_never_shows_the_key():
    cloud.imposta("openai", chiave="sk-abcdefghijklmnop")
    st = cloud.stato()
    o = next(p for p in st["providers"] if p["id"] == "openai")
    assert o["pronto"] and "abcdefghijkl" not in json.dumps(st)
    assert o["chiave"].startswith("sk-a")


def test_key_from_the_assistant_settings_is_reused():
    cfg = llm.carica()
    cfg["chiavi"]["openai"] = "sk-from-chat"
    llm.salva(cfg)
    assert cloud.riassunto()["ready"]["openai"]


def test_auto_never_spends_without_a_default():
    cloud.imposta("openai", chiave="sk-x")
    assert cloud.scegli("generate") is None
    assert cloud.scegli("describe") == "openai"      # niente di locale per descrivere
    cloud.imposta("openai", default=True)
    assert cloud.scegli("generate") == "openai"
    assert cloud.scegli("upscale") is None            # openai non lo fa: si resta in locale


def test_named_service_without_key_explains():
    with pytest.raises(cloud.CloudError, match="paste the Stability AI API key"):
        cloud.scegli("generate", "stability")
    with pytest.raises(cloud.CloudError, match="does not do upscale"):
        cloud.scegli("upscale", "gemini")


def test_models_are_per_task_and_validated():
    cloud.imposta("replicate", modelli={"generate": "owner/model-x"})
    assert cloud.modello(cloud.provider("replicate"), "generate") == "owner/model-x"
    assert cloud.modello(cloud.provider("replicate"), "inpaint") == "black-forest-labs/flux-fill-pro"
    with pytest.raises(cloud.CloudError):
        cloud.imposta("anthropic", modelli={"generate": "x"})


def test_openai_generate(finto):
    cloud.imposta("openai", chiave="sk-test")
    f = finto((200, {"data": [{"b64_json": _b64()}]}))
    img = cloud.generate("openai", "a cat", 1600, 900)
    r = f.richieste[0]
    assert r["url"] == "https://api.openai.com/v1/images/generations"
    assert r["headers"]["Authorization"] == "Bearer sk-test"
    assert f.json() == {"model": "gpt-image-2.6-sunburst", "prompt": "a cat", "n": 1, "size": "1536x864"}
    assert img.size == (64, 48)


def test_gpt_image_2_sizes_follow_the_source():
    for w, h in [(4032, 3024), (3024, 4032), (1600, 900), (200, 100), (64, 64), (5000, 500), (300, 2000),
                 (2560, 1440), (1920, 1920), (1023, 767), (8000, 8000)]:
        W, H = cloud._misura_libera(w, h)
        assert W % 16 == 0 and H % 16 == 0 and max(W, H) <= 3840
        assert 655_360 <= W * H <= 2560 * 1440
        assert max(W, H) <= 3 * min(W, H)
        r = min(3.0, max(1 / 3, w / h))
        assert abs(W / H - r) / r < 0.03, (w, h, W, H)
        assert cloud._misura_libera(W, H) == (W, H)       # una misura ammessa resta quella
    assert cloud._misura_libera(4032, 3024) == (2176, 1632)   # 4:3, sotto il tetto di 2560x1440
    assert cloud._misura_libera(2560, 1440) == (2560, 1440)
    for nuovo in ("gpt-image-2.6-sunburst", "gpt-image-2.6-flare", "GPT-Image-2.6-Flare-2026-11-03",
                  "gpt-image-2.7-x", "gpt-image-3"):
        assert cloud._gpt_image_26(nuovo) and cloud._misura_openai(1600, 900, nuovo) == "1536x864"
    # tutto il resto (servizi compatibili, id che non si conoscono): le tre misure fisse
    for altro in ("gpt-image-2", "gpt-image-2.5-flare", "flux", "chatgpt-image-latest", "gpt-5", ""):
        assert not cloud._gpt_image_26(altro) and cloud._misura_openai(1600, 900, altro) == "1536x1024"


def _campo(corpo: bytes, nome: str) -> bytes:
    """Il contenuto di un campo di una richiesta multipart."""
    parte = corpo.split(b'name="' + nome.encode() + b'"', 1)[1]
    return parte.split(b"\r\n\r\n", 1)[1].split(b"\r\n--", 1)[0]


def test_openai_edit_keeps_resolution_and_aspect(finto):
    cloud.imposta("openai", chiave="sk-test")
    f = finto((200, {"data": [{"b64_json": _b64(size=(2176, 1632))}]}))
    out = cloud.edit("openai", Image.new("RGB", (4032, 3024), (9, 9, 9)), "night")
    corpo = f.richieste[0]["body"]
    assert _campo(corpo, "size") == b"2176x1632"
    # l'immagine parte gia' a quella misura: entrata e uscita hanno lo stesso rapporto
    assert Image.open(io.BytesIO(_campo(corpo, "image"))).size == (2176, 1632)
    assert out.size == (4032, 3024)


def test_openai_inpaint_mask_matches_the_image(finto):
    cloud.imposta("openai", chiave="sk-test")
    f = finto((200, {"data": [{"b64_json": _b64(size=(1152, 576))}]}))
    cloud.inpaint("openai", Image.new("RGB", (200, 100)), Image.new("L", (200, 100), 255), "grass")
    corpo = f.richieste[0]["body"]
    assert Image.open(io.BytesIO(_campo(corpo, "image"))).size == Image.open(io.BytesIO(_campo(corpo, "mask"))).size
    assert _campo(corpo, "size") == b"%dx%d" % Image.open(io.BytesIO(_campo(corpo, "mask"))).size


def test_other_models_keep_the_fixed_sizes(finto):
    cloud.imposta("custom", chiave="k", indirizzo="http://localhost:8080/v1", modelli={"edit": "flux-kontext"})
    f = finto((200, {"data": [{"b64_json": _b64()}]}))
    out = cloud.edit("custom", Image.new("RGB", (4032, 3024)), "night")
    corpo = f.richieste[0]["body"]
    assert _campo(corpo, "size") == b"1536x1024"
    assert Image.open(io.BytesIO(_campo(corpo, "image"))).size == (1024, 768)
    assert out.size == (4032, 3024)


def test_openai_never_sends_response_format(finto):
    # GPT Image lo rifiuta: serviva solo a DALL-E, che non c'e' piu'
    cloud.imposta("openai", chiave="sk-test", modelli={"generate": "dall-e-3", "edit": "dall-e-2"})
    f = finto((200, {"data": [{"b64_json": _b64()}]}), (200, {"data": [{"url": "https://x.test/a.png"}]}),
              (200, _png()))
    cloud.generate("openai", "a cat", 1600, 900)
    assert "response_format" not in f.json() and f.json()["size"] == "1536x1024"
    out = cloud.edit("openai", Image.new("RGB", (64, 48)), "night")
    assert b"response_format" not in f.richieste[1]["body"]
    # un servizio compatibile che risponde con un indirizzo si legge ancora
    assert f.richieste[2]["url"] == "https://x.test/a.png" and out.size == (64, 48)


def test_openai_quality_sent_when_set(finto):
    cloud.imposta("openai", chiave="sk-test", quality="Medium")
    f = finto((200, {"data": [{"b64_json": _b64()}]}))
    cloud.generate("openai", "a cat", 1024, 1024)
    assert f.json()["quality"] == "medium"
    cloud.imposta("openai", quality="")
    f = finto((200, {"data": [{"b64_json": _b64()}]}))
    cloud.generate("openai", "a cat", 1024, 1024)
    assert "quality" not in f.json()
    with pytest.raises(cloud.CloudError):
        cloud.imposta("openai", quality="ultra")
    with pytest.raises(cloud.CloudError):
        cloud.imposta("gemini", quality="high")


def test_openai_complexity_only_for_gpt_image_2_6(finto):
    ok = (200, {"data": [{"b64_json": _b64()}]})
    cloud.imposta("openai", chiave="sk-test")
    f = finto(ok, ok, ok, ok)
    cloud.generate("openai", "a cat", 1024, 1024)
    assert "complexity" not in f.json()                      # non impostata: decide OpenAI (high)
    cloud.imposta("openai", complexity="Low")
    assert next(p for p in cloud.stato()["providers"] if p["id"] == "openai")["complessita"] == "low"
    cloud.generate("openai", "a cat", 1024, 1024)
    assert f.json(1)["complexity"] == "low"
    cloud.edit("openai", Image.new("RGB", (64, 48)), "night", opzioni={"complexity": "medium"})
    assert _campo(f.richieste[2]["body"], "complexity") == b"medium"
    # un altro modello: dalle impostazioni non parte, chiesta per quella chiamata e' un errore
    cloud.generate("openai", "a cat", 1024, 1024, opzioni={"model": "some-image-model"})
    assert "complexity" not in f.json(3)
    with pytest.raises(cloud.CloudError, match="complexity needs a GPT Image 2.6 model"):
        cloud.generate("openai", "a cat", 1024, 1024, opzioni={"model": "some-image-model", "complexity": "low"})
    with pytest.raises(cloud.CloudError, match="complexity must be one of"):
        cloud.generate("openai", "a cat", 1024, 1024, opzioni={"complexity": "extreme"})
    with pytest.raises(cloud.CloudError):
        cloud.imposta("openai", complexity="extreme")
    with pytest.raises(cloud.CloudError, match="no complexity setting"):
        cloud.imposta("gemini", complexity="low")
    cloud.imposta("openai", complexity="")
    assert cloud.complessita(cloud.provider("openai")) == ""


def test_suggestions_are_per_task():
    o = next(p for p in cloud.stato()["providers"] if p["id"] == "openai")
    assert "gpt-5-mini" not in o["suggeriti_per"]["edit"]
    assert not any("dall-e" in m for m in o["suggeriti"] + sum(o["suggeriti_per"].values(), []))
    assert o["suggeriti_per"]["describe"] == ["gpt-5", "gpt-5-mini"]


def test_openai_inpaint_sends_transparent_mask(finto):
    cloud.imposta("openai", chiave="sk-test")
    f = finto((200, {"data": [{"b64_json": _b64(size=(1024, 1024))}]}))
    src = Image.new("RGB", (200, 100), (255, 0, 0))
    m = Image.new("L", (200, 100), 0)
    m.paste(255, (50, 25, 150, 75))
    out = cloud.inpaint("openai", src, m, "a bench")
    r = f.richieste[0]
    assert r["url"].endswith("/images/edits") and "multipart/form-data" in r["headers"]["Content-Type"]
    assert b'name="mask"' in r["body"] and b'name="image"' in r["body"] and b"a bench" in r["body"]
    assert out.size == (200, 100)


def test_gemini_generate_and_describe(finto):
    cloud.imposta("gemini", chiave="g-key")
    f = finto((200, {"candidates": [{"content": {"parts": [{"text": "here"}, {"inlineData": {"mimeType": "image/png", "data": _b64()}}]}}]}),
              (200, {"candidates": [{"content": {"parts": [{"text": "A red square."}]}}]}))
    img = cloud.generate("gemini", "a fox", 1080, 1920)
    assert img.size == (64, 48)
    r = f.richieste[0]
    assert "models/gemini-2.5-flash-image:generateContent" in r["url"] and r["headers"]["x-goog-api-key"] == "g-key"
    assert f.json()["generationConfig"]["imageConfig"]["aspectRatio"] == "9:16"
    testo = cloud.describe("gemini", Image.new("RGB", (10, 10), (255, 0, 0)), "what is it?")
    assert testo == "A red square."
    corpo = f.json(1)
    assert "generationConfig" not in corpo and corpo["contents"][0]["parts"][0]["text"] == "what is it?"


def test_gemini_without_image_explains(finto):
    cloud.imposta("gemini", chiave="g-key")
    finto((200, {"candidates": [{"content": {"parts": [{"text": "I cannot draw that."}]}}]}))
    with pytest.raises(cloud.CloudError, match="cannot draw"):
        cloud.generate("gemini", "x", 512, 512)


def test_stability_generate_edit_inpaint_upscale_cutout(finto):
    cloud.imposta("stability", chiave="st-key")
    rgba = io.BytesIO()
    im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    im.paste((255, 0, 0, 255), (8, 8, 24, 24))
    im.save(rgba, "PNG")
    f = finto((200, _png()), (200, _png()), (200, _png()), (200, _png(size=(128, 96))), (200, rgba.getvalue()))
    cloud.generate("stability", "a castle", 1920, 1080, negative="blurry", seed=7)
    cloud.edit("stability", Image.new("RGB", (64, 48)), "winter", strength=0.3)
    cloud.inpaint("stability", Image.new("RGB", (64, 48)), Image.new("L", (64, 48), 255), "grass")
    up = cloud.upscale("stability", Image.new("RGB", (32, 24)))
    m = cloud.cutout("stability", Image.new("RGB", (32, 32)))
    urls = [r["url"] for r in f.richieste]
    assert urls == ["https://api.stability.ai/v2beta/stable-image/generate/core",
                    "https://api.stability.ai/v2beta/stable-image/generate/sd3",
                    "https://api.stability.ai/v2beta/stable-image/edit/inpaint",
                    "https://api.stability.ai/v2beta/stable-image/upscale/fast",
                    "https://api.stability.ai/v2beta/stable-image/edit/remove-background"]
    assert f.richieste[0]["headers"]["Accept"] == "image/*"
    corpo = f.richieste[0]["body"]
    assert b"16:9" in corpo and b"blurry" in corpo and b'name="seed"\r\n\r\n7' in corpo
    assert b"image-to-image" in f.richieste[1]["body"] and b"0.30" in f.richieste[1]["body"]
    assert up.size == (128, 96)
    assert m.getpixel((16, 16)) == 255 and m.getpixel((2, 2)) == 0


def test_openrouter_image_from_chat(finto):
    cloud.imposta("openrouter", chiave="or-key")
    f = finto((200, {"choices": [{"message": {"content": "", "images": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _b64()}}]}}]}))
    out = cloud.edit("openrouter", Image.new("RGB", (100, 50)), "make it night")
    corpo = f.json()
    assert corpo["modalities"] == ["image", "text"] and corpo["model"] == "google/gemini-2.5-flash-image"
    assert corpo["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert out.size == (100, 50)


def test_replicate_polls_until_done(finto, monkeypatch):
    monkeypatch.setattr(cloud.time, "sleep", lambda s: None)
    cloud.imposta("replicate", chiave="r8-key")
    f = finto((201, {"id": "p1", "status": "starting", "urls": {"get": "https://api.replicate.com/v1/predictions/p1"}}),
              (200, {"id": "p1", "status": "succeeded", "output": ["https://replicate.delivery/x.png"]}),
              (200, _png()))
    img = cloud.generate("replicate", "a lighthouse", 1024, 1024, seed=3)
    assert f.richieste[0]["url"] == "https://api.replicate.com/v1/models/black-forest-labs/flux-schnell/predictions"
    assert f.json()["input"] == {"prompt": "a lighthouse", "aspect_ratio": "1:1", "output_format": "png", "seed": 3}
    assert f.richieste[1]["method"] == "GET" and f.richieste[2]["url"] == "https://replicate.delivery/x.png"
    assert img.size == (64, 48)


def test_replicate_kontext_uses_input_image(finto):
    cloud.imposta("replicate", chiave="r8-key")
    f = finto((201, {"status": "succeeded", "output": "data:image/png;base64," + _b64()}))
    cloud.edit("replicate", Image.new("RGB", (20, 20)), "sketch style")
    assert "input_image" in f.json()["input"]


def test_anthropic_describe(finto):
    cloud.imposta("anthropic", chiave="sk-ant")
    f = finto((200, {"content": [{"type": "text", "text": "A gradient."}]}))
    assert cloud.describe("anthropic", Image.new("RGB", (8, 8))) == "A gradient."
    r = f.richieste[0]
    assert r["url"] == "https://api.anthropic.com/v1/messages" and r["headers"]["x-api-key"] == "sk-ant"
    assert f.json()["messages"][0]["content"][0]["source"]["media_type"] == "image/png"


def test_custom_openai_compatible_address(finto):
    cloud.imposta("custom", chiave="k", indirizzo="http://localhost:8080/v1/", modelli={"generate": "flux"})
    f = finto((200, {"data": [{"b64_json": _b64()}]}))
    cloud.generate("custom", "x", 512, 512)
    assert f.richieste[0]["url"] == "http://localhost:8080/v1/images/generations"


def test_errors_are_readable(finto):
    cloud.imposta("openai", chiave="sk-bad")
    finto((401, {"error": {"message": "Incorrect API key provided"}}))
    with pytest.raises(cloud.CloudError, match="invalid key.*Incorrect API key"):
        cloud.generate("openai", "x", 512, 512)
    finto((429, {"error": {"message": "quota"}}))
    with pytest.raises(cloud.CloudError, match="rate limit"):
        cloud.generate("openai", "x", 512, 512)


# --------------------------------------------------------------------------
# dall'editor
# --------------------------------------------------------------------------


def test_store_generate_with_a_named_service(store, finto):
    cloud.imposta("openai", chiave="sk-test")
    finto((200, {"data": [{"b64_json": _b64(size=(1024, 1024))}]}))
    v = store.generate_image("a lake", backend="openai")
    assert v["backend"] == "openai" and v["type"] == "image"


def test_store_generate_asks_the_document_size(store, finto):
    cloud.imposta("openai", chiave="sk-test")
    W, H = store.project.width, store.project.height
    f = finto((200, {"data": [{"b64_json": _b64()}]}), (200, {"data": [{"b64_json": _b64()}]}))
    store.generate_image("a lake", backend="openai")
    assert f.json()["size"] == "%dx%d" % cloud._misura_libera(W, H)
    store.generate_image("a lake", width=1024, height=1024, backend="openai")
    assert f.json(1)["size"] == "1024x1024"


def test_store_inpaint_uses_default_service_with_prompt(store, finto):
    store.add_fill(color="#808080")
    cloud.imposta("stability", chiave="st", default=True)
    f = finto((200, _png(size=(300, 200))))
    v = store.inpaint([100, 50, 60, 60], prompt="a red ball")
    assert v["backend"] == "stability" and "edit/inpaint" in f.richieste[0]["url"]
    # senza prompt resta la rimozione locale, che non costa niente
    v = store.inpaint([10, 10, 20, 20])
    assert v["backend"] in ("opencv", "diffusion") and len(f.richieste) == 1


def test_store_describe_and_errors(store, finto):
    store.add_fill(color="#ff0000")
    with pytest.raises(EditError, match="vision model"):
        store.describe_image()
    cloud.imposta("anthropic", chiave="sk-ant")
    finto((200, {"content": [{"type": "text", "text": "Red."}]}))
    assert store.describe_image() == {"text": "Red.", "backend": "anthropic"}


def test_store_expand_with_service(store, finto, photo):
    store.add_image(path=photo, fit="cover")
    cloud.imposta("openai", chiave="sk-test")
    f = finto((200, {"data": [{"b64_json": _b64(size=(1536, 1024))}]}))
    v = store.expand_canvas(left=100, right=100, backend="openai")
    assert v["backend"] == "openai" and v["width"] == 600
    assert b"continue the scene" in f.richieste[0]["body"]


def test_per_call_model_and_quality_win_over_settings(store, finto):
    store.add_fill(color="#808080")
    cloud.imposta("openai", chiave="sk-test", quality="low")
    f = finto(*[(200, {"data": [{"b64_json": _b64()}]})] * 5)
    store.generate_image("a lake", backend="openai")
    assert f.json()["model"] == "gpt-image-2.6-sunburst" and f.json()["quality"] == "low"
    store.generate_image("a lake", backend="openai", model="gpt-image-2.6-flare", quality="High")
    assert f.json(1)["model"] == "gpt-image-2.6-flare" and f.json(1)["quality"] == "high"
    store.edit_image("night", backend="openai", quality="medium")
    assert _campo(f.richieste[2]["body"], "quality") == b"medium"
    store.inpaint([10, 10, 40, 40], prompt="a ball", backend="openai", model="gpt-image-2.6-flare")
    assert _campo(f.richieste[3]["body"], "model") == b"gpt-image-2.6-flare"
    assert _campo(f.richieste[3]["body"], "quality") == b"low"
    store.expand_canvas(left=16, backend="openai", quality="max")
    assert _campo(f.richieste[4]["body"], "quality") == b"max"
    # le impostazioni non sono cambiate
    assert cloud.qualita(cloud.provider("openai")) == "low"
    assert cloud.modello(cloud.provider("openai"), "generate") == "gpt-image-2.6-sunburst"


def test_per_call_options_are_checked(store, finto):
    store.add_fill(color="#808080")
    cloud.imposta("openai", chiave="sk-test")
    cloud.imposta("gemini", chiave="g-key")
    f = finto()
    with pytest.raises(EditError, match="quality must be one of"):
        store.generate_image("x", backend="openai", quality="ultra")
    with pytest.raises(EditError, match="Gemini.*has no quality option"):
        store.edit_image("x", backend="gemini", quality="high")
    # senza un servizio in rete l'opzione non ha chi la capisca: meglio dirlo che ignorarla
    with pytest.raises(EditError, match="quality only work with an online AI service"):
        store.generate_image("x", quality="high")
    with pytest.raises(EditError, match="model only work with an online AI service"):
        store.inpaint([10, 10, 40, 40], model="gpt-image-2.6-flare")
    assert f.richieste == []


def test_per_call_model_needs_no_model_in_settings(finto):
    cloud.imposta("custom", chiave="k", indirizzo="http://localhost:8080/v1")
    with pytest.raises(cloud.CloudError, match="type the model"):
        cloud.generate("custom", "x", 512, 512)
    f = finto((200, {"data": [{"b64_json": _b64()}]}))
    cloud.generate("custom", "x", 512, 512, opzioni={"model": "flux"})
    assert f.json()["model"] == "flux"
    with pytest.raises(cloud.CloudError, match="unknown AI option"):
        cloud.generate("custom", "x", 512, 512, opzioni={"model": "flux", "steps": 4})


def _campi(corpo: bytes, nome: str) -> list[bytes]:
    """Tutti i contenuti di un campo ripetuto di una richiesta multipart, in ordine."""
    return [x.split(b"\r\n\r\n", 1)[1].split(b"\r\n--", 1)[0] for x in corpo.split(b'name="' + nome.encode() + b'"')[1:]]


def test_openai_edit_sends_reference_images_in_order(finto):
    cloud.imposta("openai", chiave="sk-test")
    f = finto((200, {"data": [{"b64_json": _b64()}]}))
    rif = [Image.new("RGBA", (40, 30), (255, 0, 0, 255)), Image.new("RGBA", (20, 50), (0, 0, 255, 128))]
    cloud.edit("openai", Image.new("RGB", (1024, 1024), (0, 255, 0)), "put them on the table",
               opzioni={"references": rif})
    corpo = f.richieste[0]["body"]
    assert b'name="image"\r\n' not in corpo and b'name="image";' not in corpo
    viste = [Image.open(io.BytesIO(b)) for b in _campi(corpo, "image[]")]
    assert [im.size for im in viste] == [(1024, 1024), (40, 30), (20, 50)]      # la prima e' la sorgente
    assert viste[2].mode == "RGBA" and viste[2].getpixel((0, 0))[3] == 128       # la trasparenza resta
    assert _campo(corpo, "prompt") == b"put them on the table"


def test_references_on_gemini_and_openrouter(finto):
    cloud.imposta("gemini", chiave="g")
    cloud.imposta("openrouter", chiave="or")
    f = finto((200, {"candidates": [{"content": {"parts": [{"inlineData": {"data": _b64()}}]}}]}),
              (200, {"choices": [{"message": {"images": [{"image_url": {"url": "data:image/png;base64," + _b64()}}]}}]}))
    rif = [Image.new("RGBA", (40, 30), (0, 0, 0, 0))]
    cloud.edit("gemini", Image.new("RGB", (64, 48)), "use it", opzioni={"references": rif})
    parti = f.json()["contents"][0]["parts"]
    assert len(parti) == 3 and "first image" in parti[0]["text"]
    # il trasparente arriva bianco, non nero
    assert Image.open(io.BytesIO(base64.b64decode(parti[2]["inline_data"]["data"]))).getpixel((5, 5)) == (255, 255, 255)
    cloud.edit("openrouter", Image.new("RGB", (64, 48)), "use it", opzioni={"references": rif})
    assert len(f.json(1)["messages"][0]["content"]) == 3


def test_references_are_refused_where_they_cannot_work(finto):
    cloud.imposta("stability", chiave="st")
    cloud.imposta("openai", chiave="sk-test")
    cloud.imposta("custom", chiave="k", indirizzo="http://localhost:8080/v1", modelli={"edit": "flux-kontext"})
    f = finto()
    rif = [Image.new("RGBA", (8, 8), (1, 2, 3, 255))]
    src = Image.new("RGB", (64, 48))
    with pytest.raises(cloud.CloudError, match="Stability AI does not take reference images"):
        cloud.edit("stability", src, "x", opzioni={"references": rif})
    with pytest.raises(cloud.CloudError, match="flux-kontext does not take reference images"):
        cloud.edit("custom", src, "x", opzioni={"references": rif})
    with pytest.raises(cloud.CloudError, match="some-image-model does not take reference images: use GPT Image 2.6"):
        cloud.edit("openai", src, "x", opzioni={"references": rif, "model": "some-image-model"})
    with pytest.raises(cloud.CloudError, match="at most 15 reference images"):
        cloud.edit("openai", src, "x", opzioni={"references": rif * 16})
    with pytest.raises(cloud.CloudError, match="only work with edit_image"):
        cloud.inpaint("openai", src, Image.new("L", (64, 48), 255), "x", opzioni={"references": rif})
    assert f.richieste == []


def test_store_edit_with_reference_layers(store, photo, finto):
    a = store.add_image(path=photo, x=30, y=20)
    b = store.add_shape(kind="rect", x=300, y=100, w=50, h=40, fill="#ff0000", name="Swatch")
    store.set_layer(b["id"], visible=False)        # un riferimento nascosto vale lo stesso
    cloud.imposta("openai", chiave="sk-test")
    f = finto((200, {"data": [{"b64_json": _b64()}]}))
    v = store.edit_image("paint it like the swatch", layer=a["id"], backend="openai", references=["Swatch"])
    viste = [Image.open(io.BytesIO(x)) for x in _campi(f.richieste[0]["body"], "image[]")]
    assert len(viste) == 2 and abs(viste[1].width - 50) <= 2 and abs(viste[1].height - 40) <= 2 and viste[1].getpixel((10, 10))[:3] == (255, 0, 0)
    assert v["backend"] == "openai" and "references" not in v
    with pytest.raises(EditError, match="cannot also be a reference"):
        store.edit_image("x", layer=a["id"], backend="openai", references=[a["id"]])
    with pytest.raises(EditError, match="only work with an online AI service"):
        store.edit_image("x", layer=a["id"], references=[b["id"]])
    assert len(f.richieste) == 1


def _b64_rgba():
    """Un cerchio rosso su trasparente, come lo ridarebbe un modello con lo sfondo trasparente."""
    from PIL import ImageDraw
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse([16, 16, 48, 48], fill=(255, 0, 0, 255))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_transparent_background_is_asked_and_kept(store, photo, finto):
    a = store.add_image(path=photo)
    cloud.imposta("openai", chiave="sk-test")
    f = finto(*[(200, {"data": [{"b64_json": _b64_rgba()}]})] * 4)
    v = store.generate_image("a red ball", backend="openai", background="transparent")
    assert f.json()["background"] == "transparent" and f.json()["output_format"] == "png"
    asset = store._asset_img(store.project.layer(v["id"]).asset)
    assert asset.mode == "RGBA" and asset.getpixel((2, 2))[3] == 0 and asset.getpixel((32, 32))[3] == 255
    v = store.edit_image("cut it out", layer=a["id"], backend="openai", background="transparent")
    corpo = f.richieste[1]["body"]
    assert _campo(corpo, "background") == b"transparent" and _campo(corpo, "output_format") == b"png"
    asset = store._asset_img(store.project.layer(v["id"]).asset)
    assert asset.size == (240, 120) and asset.getpixel((2, 2))[3] == 0 and asset.getpixel((120, 60))[3] == 255
    # auto e' il predefinito di OpenAI: non parte niente; senza chiederlo il risultato resta opaco
    store.generate_image("a red ball", backend="openai", background="auto")
    assert "background" not in f.json(2) and "output_format" not in f.json(2)
    v = store.edit_image("night", box=[0, 0, 100, 100], backend="openai")
    assert b'name="background"' not in f.richieste[3]["body"]
    assert store._asset_img(store.project.layer(v["id"]).asset).getpixel((2, 2))[3] == 255


def test_transparent_background_is_refused_where_it_cannot_work(store, finto):
    store.add_fill(color="#808080")
    cloud.imposta("openai", chiave="sk-test")
    cloud.imposta("gemini", chiave="g")
    f = finto()
    with pytest.raises(EditError, match="transparent background needs a GPT Image 2.6 model; Google Gemini"):
        store.generate_image("x", backend="gemini", background="transparent")
    with pytest.raises(EditError, match="some-image-model does not take it"):
        store.generate_image("x", backend="openai", model="some-image-model", background="transparent")
    with pytest.raises(EditError, match="background must be one of"):
        store.generate_image("x", backend="openai", background="clear")
    with pytest.raises(cloud.CloudError, match="only works with generate_image and edit_image"):
        cloud.inpaint("openai", Image.new("RGB", (64, 48)), Image.new("L", (64, 48), 255), "x",
                      opzioni={"background": "transparent"})
    assert f.richieste == []


def test_variants_land_in_a_group_with_the_first_visible(store, photo, finto):
    a = store.add_image(path=photo, x=30, y=20)
    cloud.imposta("openai", chiave="sk-test")
    tre = {"data": [{"b64_json": _b64(c)} for c in ((255, 0, 0), (0, 255, 0), (0, 0, 255))]}
    f = finto((200, tre), (200, {"data": tre["data"][:2]}), (200, {"data": tre["data"][:1]}))
    v = store.generate_image("a lake", backend="openai", n=3)
    assert f.json()["n"] == 3 and len(v["variants"]) == 3 and v["id"] == v["variants"][0]
    g = store.project.layer(v["group"])
    assert g.type == "group" and g.name == "Generated" and {x.id for x in g.children} == set(v["variants"])
    assert [store.project.layer(i).visible for i in v["variants"]] == [True, False, False]
    assert [store.project.layer(i).name for i in v["variants"]] == ["Generated #1", "Generated #2", "Generated #3"]
    # la prima variante e' quella che si vede
    assert px(render.render(store.project, store.base_dir), 200, 100)[:3] == (255, 0, 0)
    store.undo()                                         # un undo solo toglie tutto il gruppo
    assert [ly.id for ly in store.project.layers] == [a["id"]]
    # edit: il gruppo va sopra l'originale, ogni variante al suo posto
    v = store.edit_image("night", layer=a["id"], backend="openai", n=2)
    assert _campo(f.richieste[1]["body"], "n") == b"2" and len(v["variants"]) == 2
    assert [ly.id for ly in store.project.layers] == [a["id"], v["group"]]
    assert all((store.project.layer(i).x, store.project.layer(i).y) == (30, 20) for i in v["variants"])
    # una sola: un livello e basta, niente gruppo
    v = store.generate_image("a lake", backend="openai")
    assert f.json(2)["n"] == 1 and "variants" not in v and "group" not in v


def test_variants_are_refused_where_they_cannot_work(store, finto):
    store.add_fill(color="#808080")
    cloud.imposta("openai", chiave="sk-test")
    cloud.imposta("gemini", chiave="g")
    f = finto()
    with pytest.raises(EditError, match="n must be between 1 and 4"):
        store.generate_image("x", backend="openai", n=5)
    with pytest.raises(EditError, match="Google Gemini.*returns one image per call"):
        store.generate_image("x", backend="gemini", n=2)
    with pytest.raises(EditError, match="some-image-model returns one image per call: n needs a GPT Image 2.6"):
        store.generate_image("x", backend="openai", model="some-image-model", n=2)
    with pytest.raises(EditError, match="n only work with an online AI service"):
        store.generate_image("x", n=2)
    with pytest.raises(cloud.CloudError, match="only work with generate_image and edit_image"):
        cloud.inpaint("openai", Image.new("RGB", (64, 48)), Image.new("L", (64, 48), 255), "x", opzioni={"n": 2})
    assert f.richieste == []


def _da_uri(uri: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))


def test_markup_edit_goes_as_json_with_matching_sizes(finto):
    cloud.imposta("openai", chiave="sk-test")
    f = finto((200, {"data": [{"b64_json": _b64()}]}))
    segni = Image.new("RGBA", (800, 600), (0, 0, 0, 0))
    segni.paste((255, 0, 0, 255), (100, 100, 200, 200))
    out = cloud.edit("openai", Image.new("RGB", (800, 600), (90, 90, 90)), "remove what is circled",
                     opzioni={"markup": segni, "references": [Image.new("RGBA", (30, 30), (0, 0, 255, 255))]})
    r = f.richieste[0]
    assert r["url"].endswith("/images/edits") and r["headers"]["Content-Type"] == "application/json"
    corpo = f.json()
    prima, segni_visti = _da_uri(corpo["images"][0]["image_url"]), _da_uri(corpo["markup"]["image_url"])
    # i segni sono un PNG trasparente grande come la prima immagine, e la misura chiesta e' quella
    assert prima.size == segni_visti.size and corpo["size"] == "%dx%d" % prima.size
    assert segni_visti.mode == "RGBA" and segni_visti.getextrema()[3] == (0, 255)
    assert len(corpo["images"]) == 2 and "mask" not in corpo and corpo["model"] == "gpt-image-2.6-sunburst"
    assert out.size == (800, 600)


def test_markup_is_refused_where_it_cannot_work(finto):
    cloud.imposta("openai", chiave="sk-test")
    cloud.imposta("gemini", chiave="g")
    f = finto()
    segni = Image.new("RGBA", (64, 48), (255, 0, 0, 255))
    src = Image.new("RGB", (64, 48))
    with pytest.raises(cloud.CloudError, match="need a GPT Image 2.6 model; some-image-model does not"):
        cloud.edit("openai", src, "x", opzioni={"markup": segni, "model": "some-image-model"})
    with pytest.raises(cloud.CloudError, match="Google Gemini.*does not take them"):
        cloud.edit("gemini", src, "x", opzioni={"markup": segni})
    with pytest.raises(cloud.CloudError, match="cannot be combined with a mask"):
        cloud.inpaint("openai", src, Image.new("L", (64, 48), 255), "x", opzioni={"markup": segni})
    assert f.richieste == []


def test_store_markup_edit_keeps_the_marks_out_of_the_source(store, finto):
    store.add_fill(color="#808080")
    store.paint_stroke([[100, 100], [140, 100]], color="#ff0000", size=20, hardness=1.0)
    segni = store.project.layers[-1]
    cloud.imposta("openai", chiave="sk-test")
    f = finto((200, {"data": [{"b64_json": _b64()}]}))
    v = store.edit_image("remove what the red line crosses", backend="openai", markup_layer=segni.id)
    corpo = f.json()
    prima, visti = _da_uri(corpo["images"][0]["image_url"]), _da_uri(corpo["markup"]["image_url"])
    kx, ky = prima.width / 400, prima.height / 200
    punto = (int(120 * kx), int(100 * ky))
    # nella sorgente il segno non c'e' (resta il grigio), nei segni c'e' solo lui
    assert prima.convert("RGB").getpixel(punto) == (128, 128, 128)
    assert visti.getpixel(punto)[0] > 200 and visti.getpixel(punto)[3] == 255 and visti.getpixel((2, 2))[3] == 0
    # dopo: il livello dei segni e' nascosto, il risultato in cima; un undo rimette tutto
    assert segni.visible is False and store.project.layers[-1].id == v["id"] and v["backend"] == "openai"
    store.undo()
    assert store.project.layers[-1].visible is True and len(store.project.layers) == 2


def test_store_markup_errors(store, photo, finto):
    a = store.add_image(path=photo)
    vuoto = store.add_paint_layer(name="Marks")
    cloud.imposta("openai", chiave="sk-test")
    f = finto()
    with pytest.raises(EditError, match="not with layer="):
        store.edit_image("x", layer=a["id"], backend="openai", markup_layer="Marks")
    with pytest.raises(EditError, match="has no marks in that area"):
        store.edit_image("x", backend="openai", markup_layer=vuoto["id"])
    store.paint_stroke([[10, 10], [30, 10]], layer="Marks", color="#ff0000")
    with pytest.raises(EditError, match="has no marks in that area"):
        store.edit_image("x", box=[200, 100, 100, 80], backend="openai", markup_layer="Marks")
    with pytest.raises(EditError, match="markup only work with an online AI service"):
        store.edit_image("x", markup_layer="Marks")
    # un errore non lascia il livello dei segni nascosto
    assert store.project.layer("Marks").visible is True and f.richieste == []


def test_ai_status_lists_online_services():
    cloud.imposta("gemini", chiave="g")
    st = ai.status(check_comfy=False)
    assert "gemini" in st["online"]["ready"] and st["online"]["default"] is None


def test_unknown_backend_is_explained(store):
    with pytest.raises(EditError, match="unknown backend"):
        store.generate_image("x", backend="midjourney")
