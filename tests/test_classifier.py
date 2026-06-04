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
