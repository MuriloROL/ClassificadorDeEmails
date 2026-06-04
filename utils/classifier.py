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
        "HTTP-Referer": os.getenv(
            "OPENROUTER_REFERER", "https://github.com/MuriloROL/ClassificadorDeEmails"
        ),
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
        raise ClassifierError(
            f"OpenRouter retornou {resp.status_code}: {resp.text[:200]}"
        )

    try:
        content = resp.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise ClassifierError(f"Resposta inesperada da OpenRouter: {exc}")

    return _parse_response(content, categories)
