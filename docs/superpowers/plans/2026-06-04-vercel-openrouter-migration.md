# Migração para Vercel + Classificação via OpenRouter — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tornar o Classificador de Emails (Flask) deployável 100% na Vercel, trocando o modelo PyTorch/Transformers local (~2,2 GB, incompatível com serverless) por uma chamada à API da OpenRouter.

**Architecture:** Um módulo isolado `utils/classifier.py` encapsula a chamada HTTP ao OpenRouter e devolve `{categoria, ranking, produtividade}`. O `app.py` perde todo o stack de ML, ganha um `app = create_app()` em nível de módulo (que a Vercel detecta como WSGI app) e passa a chamar o classificador. Estáticos migram para `public/` (padrão Vercel). Contrato das rotas/templates permanece idêntico.

**Tech Stack:** Python 3.12, Flask 3, requests, OpenRouter (compatível OpenAI), pytest (dev), Vercel Python Runtime.

---

## File Structure

- `utils/classifier.py` (**criar**) — chamada OpenRouter + parsing/validação. Responsabilidade única: dado texto + categorias, retornar classificação estruturada. Sem dependência de Flask.
- `tests/test_classifier.py` (**criar**) — testa parsing/validação e tratamento de erro com `requests` mockado.
- `tests/test_routes.py` (**criar**) — smoke test das rotas com `classify_email` mockado.
- `app.py` (**modificar**) — remover ML, usar classificador, expor `app` em nível de módulo.
- `requirements.txt` (**modificar**) — remover torch/transformers/nltk/sentencepiece/protobuf; adicionar requests.
- `requirements-dev.txt` (**criar**) — pytest.
- `public/` (**criar**, mover de `static/`) — assets servidos pela CDN da Vercel.
- `.env.example` (**criar**) — variáveis de ambiente documentadas.
- `.gitignore` (**modificar**) — ignorar `.vercel/`.
- `templates/index.html` (**modificar**) — corrigir dica que menciona download de modelo.

---

## Task 1: Módulo classificador OpenRouter (TDD)

**Files:**
- Create: `utils/classifier.py`
- Create: `tests/test_classifier.py`
- Create: `requirements-dev.txt`

- [ ] **Step 1: Criar requirements-dev.txt**

```
# Dependências de desenvolvimento/teste
pytest>=8.0.0
```

- [ ] **Step 2: Instalar pytest**

Run: `pip install -r requirements-dev.txt`
Expected: instala pytest sem erro.

- [ ] **Step 3: Escrever os testes que falham**

`tests/test_classifier.py`:

```python
import json
from unittest.mock import patch, MagicMock

import pytest

from utils.classifier import classify_email, _parse_response, ClassifierError

CATEGORIES = ["Fatura", "Comprovante", "Spam", "Suporte"]


def _llm_json(categoria, produtividade, ranking):
    return json.dumps({
        "categoria": categoria,
        "produtividade": produtividade,
        "ranking": [{"categoria": c, "score": s} for c, s in ranking],
    })


def test_parse_response_valid_sorts_and_normalizes_case():
    content = _llm_json("fatura", "produtivo", [("Spam", 0.1), ("Fatura", 0.9)])
    out = _parse_response(content, CATEGORIES)
    assert out["categoria"] == "Fatura"  # casing normalizado para o da lista
    assert out["produtividade"] == "Produtivo"
    assert out["ranking"][0] == ("Fatura", 0.9)  # ordenado desc
    assert out["ranking"][1][0] == "Spam"


def test_parse_response_unknown_category_falls_back_to_top_ranking():
    content = _llm_json("Inexistente", "Improdutivo", [("Suporte", 0.7), ("Spam", 0.3)])
    out = _parse_response(content, CATEGORIES)
    assert out["categoria"] == "Suporte"


def test_parse_response_invalid_json_raises():
    with pytest.raises(ClassifierError):
        _parse_response("not json", CATEGORIES)


def test_parse_response_invalid_productivity_defaults_to_produtivo():
    content = _llm_json("Fatura", "qualquer", [("Fatura", 1.0)])
    out = _parse_response(content, CATEGORIES)
    assert out["produtividade"] == "Produtivo"


def test_classify_email_without_key_raises(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ClassifierError):
        classify_email("oi", CATEGORIES)


def test_classify_email_success(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    fake = MagicMock()
    fake.status_code = 200
    fake.json.return_value = {
        "choices": [{"message": {"content": _llm_json("Suporte", "Produtivo", [("Suporte", 0.8), ("Spam", 0.2)])}}]
    }
    with patch("utils.classifier.requests.post", return_value=fake) as post:
        out = classify_email("preciso de ajuda no sistema", CATEGORIES)
    assert out["categoria"] == "Suporte"
    assert out["produtividade"] == "Produtivo"
    assert post.call_args.kwargs["json"]["model"]  # modelo enviado


def test_classify_email_http_error_raises(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    fake = MagicMock()
    fake.status_code = 401
    fake.text = "unauthorized"
    with patch("utils.classifier.requests.post", return_value=fake):
        with pytest.raises(ClassifierError):
            classify_email("oi", CATEGORIES)
```

- [ ] **Step 4: Rodar os testes e confirmar que falham**

Run: `python -m pytest tests/test_classifier.py -v`
Expected: FAIL com `ModuleNotFoundError: No module named 'utils.classifier'`.

- [ ] **Step 5: Implementar `utils/classifier.py`**

```python
import os
import json
from typing import List, Tuple, Dict

import requests

DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
REQUEST_TIMEOUT = 30
MAX_CHARS = 4000


class ClassifierError(Exception):
    """Erro ao classificar via LLM (chave ausente, falha de rede ou resposta inválida)."""


def _build_messages(text: str, categories: List[str]) -> list:
    cat_list = ", ".join(categories)
    system = (
        "Você é um classificador de emails em português do Brasil. "
        "Classifique o email em UMA das categorias fornecidas e avalie a produtividade. "
        "Responda APENAS com JSON válido, sem nenhum texto extra."
    )
    user = (
        f"Categorias possíveis: {cat_list}.\n"
        "Produtividade deve ser exatamente 'Produtivo' ou 'Improdutivo'.\n"
        "Retorne um JSON com este formato exato:\n"
        '{"categoria": "<uma das categorias>", '
        '"produtividade": "Produtivo|Improdutivo", '
        '"ranking": [{"categoria": "<categoria>", "score": <numero entre 0 e 1>}]}\n'
        "O ranking deve conter TODAS as categorias com scores entre 0 e 1 somando aproximadamente 1.\n\n"
        f"Email:\n{(text or '')[:MAX_CHARS]}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _parse_response(content: str, categories: List[str]) -> Dict:
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ClassifierError(f"Resposta da LLM não é JSON válido: {exc}")
    if not isinstance(data, dict):
        raise ClassifierError("Resposta da LLM não é um objeto JSON.")

    valid = {c.lower(): c for c in categories}

    pairs: List[Tuple[str, float]] = []
    for item in data.get("ranking") or []:
        if not isinstance(item, dict):
            continue
        label = (item.get("categoria") or item.get("label") or "").strip()
        key = label.lower()
        if key in valid:
            try:
                score = float(item.get("score", 0.0))
            except (TypeError, ValueError):
                score = 0.0
            pairs.append((valid[key], score))

    categoria = (data.get("categoria") or "").strip()
    if categoria.lower() in valid:
        categoria = valid[categoria.lower()]
    else:
        categoria = pairs[0][0] if pairs else categories[0]

    if not pairs:
        pairs = [(categoria, 1.0)] + [(c, 0.0) for c in categories if c != categoria]
    pairs.sort(key=lambda p: p[1], reverse=True)

    produtividade = (data.get("produtividade") or "").strip().capitalize()
    if produtividade not in ("Produtivo", "Improdutivo"):
        produtividade = "Produtivo"

    return {"categoria": categoria, "ranking": pairs, "produtividade": produtividade}


def classify_email(text: str, categories: List[str]) -> Dict:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ClassifierError("OPENROUTER_API_KEY não configurada.")

    model = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)
    base_url = os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.getenv("OPENROUTER_REFERER", "https://github.com/MuriloROL/ClassificadorDeEmails"),
        "X-Title": "Classificador de Emails",
    }
    payload = {
        "model": model,
        "messages": _build_messages(text, categories),
        "response_format": {"type": "json_object"},
        "temperature": 0,
    }
    try:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        raise ClassifierError(f"Falha ao chamar OpenRouter: {exc}")

    if resp.status_code != 200:
        raise ClassifierError(f"OpenRouter retornou {resp.status_code}: {resp.text[:200]}")

    try:
        content = resp.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise ClassifierError(f"Resposta inesperada da OpenRouter: {exc}")

    return _parse_response(content, categories)
```

- [ ] **Step 6: Rodar os testes e confirmar que passam**

Run: `python -m pytest tests/test_classifier.py -v`
Expected: PASS (7 passed).

- [ ] **Step 7: Commit**

```bash
git add utils/classifier.py tests/test_classifier.py requirements-dev.txt
git commit -m "feat: adiciona classificador de emails via OpenRouter"
```

---

## Task 2: Enxugar requirements.txt

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: Substituir o conteúdo de `requirements.txt`**

```
# Dependências principais
flask>=3.0.0

# Cliente HTTP para a API de classificação (OpenRouter)
requests>=2.31.0

# Processamento de PDF
pypdf>=4.2.0

# Carregar variáveis de ambiente do .env em desenvolvimento
python-dotenv>=1.0.0
```

- [ ] **Step 2: Verificar que não há mais imports de torch/transformers/nltk no código de produção**

Run: `grep -rnE "transformers|torch|nltk|sentencepiece" app.py utils/classifier.py`
Expected: nenhuma saída (exit 1).

- [ ] **Step 3: Commit**

```bash
git add requirements.txt
git commit -m "chore: remove dependências de ML pesado do requirements"
```

---

## Task 3: Refatorar `app.py` (usar classificador + WSGI app na raiz)

**Files:**
- Modify: `app.py`
- Create: `tests/test_routes.py`

- [ ] **Step 1: Escrever smoke test das rotas (falha primeiro)**

`tests/test_routes.py`:

```python
from unittest.mock import patch

import pytest

import app as app_module


@pytest.fixture
def client():
    application = app_module.create_app()
    application.config.update(TESTING=True)
    return application.test_client()


def test_index_ok(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Classificador de Emails".encode() in resp.data


def test_trivial_message_is_spam_without_calling_llm(client):
    with patch("app.classify_email") as clf:
        resp = client.post("/processar", data={"email-text": "oi"})
        clf.assert_not_called()
    assert resp.status_code == 200
    assert "spam".encode() in resp.data.lower()


def test_api_uses_classifier(client):
    fake = {
        "categoria": "Suporte",
        "ranking": [("Suporte", 0.8), ("Spam", 0.2)],
        "produtividade": "Produtivo",
    }
    with patch("app.classify_email", return_value=fake):
        resp = client.post(
            "/api/processar",
            data={"email-text": "Estou com um problema grave no sistema, podem ajudar?"},
        )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["categoria"] == "Suporte"
    assert body["produtividade"] == "Produtivo"


def test_api_classifier_error_returns_502(client):
    from utils.classifier import ClassifierError
    with patch("app.classify_email", side_effect=ClassifierError("boom")):
        resp = client.post(
            "/api/processar",
            data={"email-text": "Mensagem longa o suficiente para não ser trivial e disparar a LLM."},
        )
    assert resp.status_code == 502
    assert "error" in resp.get_json()


def test_module_level_app_exists():
    from flask import Flask
    assert isinstance(app_module.app, Flask)
```

- [ ] **Step 2: Rodar e confirmar falha**

Run: `python -m pytest tests/test_routes.py -v`
Expected: FAIL (import de `app.classify_email` inexistente / `app.app` ausente / rota chama modelo antigo).

- [ ] **Step 3: Reescrever o topo de `app.py` (imports e remoções)**

Substituir o bloco de imports e tudo relacionado a ML. As linhas 1–14 atuais:

```python
import os
from typing import List, Tuple, Optional

from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

# NLP imports
from transformers import pipeline, AutoTokenizer
import re
import nltk
from nltk.corpus import stopwords

# Local utils
from utils.extract import extract_text_from_pdf
```

passam a ser:

```python
import os
import re
from typing import List, Tuple, Optional

from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

# Carrega .env em desenvolvimento (na Vercel as envs vêm do painel)
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# Local utils
from utils.extract import extract_text_from_pdf
from utils.classifier import classify_email, ClassifierError
```

- [ ] **Step 4: Remover `classifier`/`get_classifier`/`classify_text`/`preprocess_text`/`classify_productivity` e o bloco NLTK**

Apagar do `app.py`:
- A variável global `classifier = None` e a função `get_classifier()`.
- A função `classify_text(...)`.
- O bloco `try/except` que faz `stopwords.words("portuguese")` / `nltk.download(...)`.
- A função `preprocess_text(...)`.
- A função `classify_productivity(...)`.

Manter: `ALLOWED_EXTENSIONS`, `MAX_UPLOAD_*`, `DEFAULT_CATEGORIES`, `CATEGORY_TO_PRODUCTIVITY`, `get_categories`, `allowed_file`, `is_trivial_message`, `_get_file_size_bytes`, `generate_response_for_category`, `read_uploaded_text`.

- [ ] **Step 5: Atualizar a rota `/processar`**

Substituir o corpo do `else` (linhas que chamavam `classify_text`/`classify_productivity`) por:

```python
        if is_trivial_message(text):
            categoria = "spam"
            ranking = [("spam", 1.0)]
            resposta = ""  # Sem resposta sugerida para SPAM
            prod_label = "Improdutivo"
            prod_ranking = [("Improdutivo", 1.0), ("Produtivo", 0.0)]
            is_spam = True
        else:
            try:
                result = classify_email(text, get_categories())
            except ClassifierError as exc:
                flash(f"Não foi possível classificar o email: {exc}")
                return redirect(url_for("index"))
            categoria = result["categoria"]
            ranking = result["ranking"]
            resposta = generate_response_for_category(text, categoria)
            cat_key = (categoria or "").strip().lower()
            mapped = CATEGORY_TO_PRODUCTIVITY.get(cat_key)
            if mapped:
                prod_label = mapped
                prod_ranking = (
                    [("Produtivo", 1.0), ("Improdutivo", 0.0)] if mapped == "Produtivo"
                    else [("Improdutivo", 1.0), ("Produtivo", 0.0)]
                )
            else:
                prod_label = result["produtividade"]
                prod_ranking = (
                    [("Produtivo", 1.0), ("Improdutivo", 0.0)] if prod_label == "Produtivo"
                    else [("Improdutivo", 1.0), ("Produtivo", 0.0)]
                )
            is_spam = (cat_key == "spam")
```

- [ ] **Step 6: Atualizar a rota `/api/processar`**

Substituir o bloco que chamava `classify_text`/`classify_productivity` por:

```python
        if is_trivial_message(text):
            categoria = "spam"
            ranking = [("spam", 1.0)]
            resposta = ""
            prod_label = "Improdutivo"
            prod_ranking = [("Improdutivo", 1.0), ("Produtivo", 0.0)]
        else:
            try:
                result = classify_email(text, get_categories())
            except ClassifierError as exc:
                return {"error": f"Falha na classificação: {exc}"}, 502
            categoria = result["categoria"]
            ranking = result["ranking"]
            resposta = generate_response_for_category(text, categoria)
            cat_key = (categoria or "").strip().lower()
            mapped = CATEGORY_TO_PRODUCTIVITY.get(cat_key)
            if mapped:
                prod_label = mapped
                prod_ranking = (
                    [("Produtivo", 1.0), ("Improdutivo", 0.0)] if mapped == "Produtivo"
                    else [("Improdutivo", 1.0), ("Produtivo", 0.0)]
                )
            else:
                prod_label = result["produtividade"]
                prod_ranking = (
                    [("Produtivo", 1.0), ("Improdutivo", 0.0)] if prod_label == "Produtivo"
                    else [("Improdutivo", 1.0), ("Produtivo", 0.0)]
                )
```

- [ ] **Step 7: Configurar Flask para estáticos em `public/` e expor `app` na raiz**

Mudar a assinatura em `create_app()`:

```python
def create_app():
    app = Flask(__name__, static_folder="public", static_url_path="")
    app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret")
```

E o final do arquivo passa a ser:

```python
    return app


# Instância em nível de módulo — a Vercel detecta este `app` como WSGI app.
app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    host = os.getenv("HOST", "0.0.0.0")
    app.run(host=host, port=port, debug=True)
```

- [ ] **Step 8: Rodar os testes e confirmar que passam**

Run: `python -m pytest tests/ -v`
Expected: PASS (todos os testes de classifier e routes).

- [ ] **Step 9: Commit**

```bash
git add app.py tests/test_routes.py
git commit -m "refactor: usa classificador OpenRouter e expõe WSGI app na raiz"
```

---

## Task 4: Mover estáticos para `public/`

**Files:**
- Move: `static/270-ring.svg`, `static/style.css`, `static/logo-autou.png` → `public/`

- [ ] **Step 1: Mover os arquivos preservando o histórico do git**

```bash
mkdir -p public
git mv static/270-ring.svg public/270-ring.svg
git mv static/style.css public/style.css
git mv static/logo-autou.png public/logo-autou.png
rmdir static 2>/dev/null || true
```

- [ ] **Step 2: Confirmar que `url_for('static', ...)` resolve para a raiz**

Run: `python -c "import app; c=app.app.test_client(); r=c.get('/'); print('270-ring.svg' in r.get_data(as_text=True))"`
Expected: imprime `True` e o HTML referencia `/270-ring.svg`.

- [ ] **Step 3: Confirmar que o asset é servido**

Run: `python -c "import app; c=app.app.test_client(); print(c.get('/270-ring.svg').status_code)"`
Expected: `200`.

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "chore: move assets estáticos para public/ (padrão Vercel)"
```

---

## Task 5: Config de ambiente, gitignore e ajuste de texto

**Files:**
- Create: `.env.example`
- Modify: `.gitignore`
- Modify: `templates/index.html:127`

- [ ] **Step 1: Criar `.env.example`**

```
# Chave da API OpenRouter (obrigatória) — https://openrouter.ai/keys
OPENROUTER_API_KEY=

# Modelo a usar (opcional; default: openai/gpt-4o-mini)
OPENROUTER_MODEL=openai/gpt-4o-mini

# Segredo do Flask para assinar sessões/flash (gere com:
#   python -c "import secrets; print(secrets.token_hex(32))")
FLASK_SECRET_KEY=

# Limite de upload em KB (opcional; default 100)
MAX_UPLOAD_KB=100

# Categorias customizadas separadas por vírgula (opcional)
# CATEGORIES=Fatura, Cobrança, Suporte, Spam
```

- [ ] **Step 2: Adicionar `.vercel/` ao `.gitignore`**

Acrescentar ao final de `.gitignore`:

```
# Vercel
.vercel/
```

- [ ] **Step 3: Corrigir a dica no `index.html`**

Trocar a linha 127:

```html
      <p class="mt-4 text-center text-xs sm:text-sm text-slate-500 dark:text-neutral-400">Dica: O primeiro processamento pode demorar para baixar o modelo. ☕</p>
```

por:

```html
      <p class="mt-4 text-center text-xs sm:text-sm text-slate-500 dark:text-neutral-400">Dica: a classificação usa IA e leva alguns segundos. ☕</p>
```

- [ ] **Step 4: Commit**

```bash
git add .env.example .gitignore templates/index.html
git commit -m "docs: adiciona .env.example, ignora .vercel e ajusta dica da UI"
```

---

## Task 6: Verificação final

**Files:** nenhum (verificação)

- [ ] **Step 1: Rodar a suíte completa**

Run: `python -m pytest tests/ -v`
Expected: todos PASS.

- [ ] **Step 2: Subir o app localmente com chave real e classificar um email de verdade**

Run (com `.env` preenchido): `python app.py` e em outro terminal:
`curl -s -X POST localhost:5000/api/processar -F "email-text=Segue em anexo a fatura no valor de R$ 250,00 com vencimento em 10/06/2026"`
Expected: JSON com `categoria` plausível (ex.: "Fatura"), `produtividade` e `ranking`.

- [ ] **Step 3: Verificar que o `app` importa sem nenhuma dependência de ML instalada (simula o ambiente Vercel)**

Run: `python -c "import app; print(type(app.app))"`
Expected: `<class 'flask.app.Flask'>` sem ImportError.

- [ ] **Step 4: Atualizar o README** (seção "Como Executar" + tecnologias) para refletir OpenRouter no lugar de Transformers/PyTorch e o deploy na Vercel. (Edição de documentação; sem código.)

- [ ] **Step 5: Commit final**

```bash
git add README.md
git commit -m "docs: atualiza README para OpenRouter + deploy Vercel"
```

---

## Notas de deploy (pós-implementação, feito pelo usuário)

1. Conectar o repo na Vercel (ou `vercel` via CLI).
2. Em **Settings → Environment Variables**, definir:
   - `OPENROUTER_API_KEY` = sua chave da OpenRouter
   - `FLASK_SECRET_KEY` = valor aleatório (token_hex(32))
   - (opcional) `OPENROUTER_MODEL`
3. Deploy. A Vercel detecta `app` em `app.py`, instala `requirements.txt` e serve `public/` pela CDN.
