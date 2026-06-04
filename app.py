import os
import re
from typing import List, Optional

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

ALLOWED_EXTENSIONS = {"txt", "pdf"}
# Tamanho máximo padrão para upload em KB (configurável via env MAX_UPLOAD_KB)
MAX_UPLOAD_KB = int(os.getenv("MAX_UPLOAD_KB", "100"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_KB * 1024

# Default categories for finance email classification (can be overridden via env VAR CATEGORIES)
DEFAULT_CATEGORIES = [
    "Fatura",
    "Comprovante",
    "Cobrança",
    "Oferta",
    "Spam",
    "Suporte",
    "Relatório",
    "Alerta de segurança",
    "Demissão",
]

# Deterministic mapping from category -> produtividade (case-insensitive)
_CATEGORY_TO_PRODUCTIVITY_RAW = {
    "Demissão": "Produtivo",
    "Comprovante": "Produtivo",
    "Cobrança": "Produtivo",
    "Relatório": "Produtivo",
    "Oferta": "Improdutivo",
    "Suporte": "Produtivo",
    "Alerta de segurança": "Improdutivo",
    "Spam": "Improdutivo",
    "Fatura": "Produtivo",
}
# Normalize keys to lowercase for lookup after lowercasing detected category
CATEGORY_TO_PRODUCTIVITY = {k.lower(): v for k, v in _CATEGORY_TO_PRODUCTIVITY_RAW.items()}


def get_categories() -> List[str]:
    cats = os.getenv("CATEGORIES")
    if not cats:
        return DEFAULT_CATEGORIES
    # allow comma-separated labels
    return [c.strip() for c in cats.split(",") if c.strip()]


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# Regras simples para mensagens triviais
def is_trivial_message(text: str) -> bool:
    """Retorna True se o texto tiver apenas uma palavra ou for composto apenas por números.

    - Uma palavra: considera tokens alfanuméricos; se houver <= 1 token, considera trivial.
    - Apenas números: todos os tokens são dígitos.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False  # vazio já é tratado anteriormente
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+", cleaned)
    # Regra ajustada: até 5 tokens é considerado trivial
    if len(tokens) <= 5:
        return True
    if all(tok.isdigit() for tok in tokens):
        return True
    return False


# Helper: obter tamanho do arquivo sem consumir o stream
def _get_file_size_bytes(file) -> int:
    try:
        pos = file.stream.tell()
        file.stream.seek(0, os.SEEK_END)
        size = file.stream.tell()
        file.stream.seek(pos)
        return int(size)
    except Exception:
        # Fallback: tente ler sem quebrar demasiado
        try:
            data = file.read()
            size = len(data)
            # reposiciona para início para processamento posterior
            from io import BytesIO
            file.stream = BytesIO(data)
            return int(size)
        except Exception:
            return 0


def generate_response_for_category(text: str, category: str) -> str:
    """Heuristic, template-based reply generator by category, enriched with info
    extracted from the email body (e.g., valores e datas).

    This avoids external LLMs and keeps things deterministic.
    """
    # Extract simple entities
    # Money (e.g., R$ 123,45)
    money_match = re.search(r"(?:R\$\s*)?[\d\.]{1,3}(?:\.[\d]{3})*(?:,[\d]{2})|R\$\s*[\d,\.]+", text, flags=re.IGNORECASE)
    valor = money_match.group(0) if money_match else None
    # Dates in DD/MM/YYYY or DD/MM/YY
    date_match = re.search(r"\b(\d{1,2}/\d{1,2}/\d{2,4})\b", text)
    data_ref = date_match.group(1) if date_match else None

    # Small helper to assemble optional parts
    def opt(parts: List[str]) -> str:
        return " ".join([p for p in parts if p])

    # Normalize category for comparisons
    cat = (category or "").strip().lower()

    if cat == "fatura":
        return opt([
            "Olá,",
            f"Recebemos sua fatura{f' no valor de {valor}' if valor else ''}{f' com referência em {data_ref}' if data_ref else ''}.",
            "Estamos conferindo os detalhes e enviaremos a confirmação/posicionamento em breve.",
            "Caso precise de algo adicional, fique à vontade para responder este email.",
            "Atenciosamente,",
            "Equipe de Suporte",
        ])
    if cat == "comprovante":
        return opt([
            "Olá,",
            f"Obrigado por enviar o comprovante{f' de {valor}' if valor else ''}{f' referente a {data_ref}' if data_ref else ''}.",
            "Vamos validar o recebimento e atualizaremos o status assim que possível.",
            "Se houver qualquer divergência, retornaremos com orientações.",
            "Atenciosamente,",
            "Equipe Financeira",
        ])
    if cat == "cobrança":
        return opt([
            "Olá,",
            f"Identificamos sua mensagem sobre cobrança{f' de {valor}' if valor else ''}{f' com vencimento/competência em {data_ref}' if data_ref else ''}.",
            "Estamos analisando o caso e retornaremos com os próximos passos.",
            "Se possível, confirme dados do pagamento ou anexe documentos complementares.",
            "Atenciosamente,",
            "Equipe Financeira",
        ])
    if cat == "oferta":
        return opt([
            "Olá,",
            "Agradecemos o contato e a proposta compartilhada.",
            "Encaminhamos internamente para avaliação e retornaremos caso seja de interesse.",
            "Obrigado pela compreensão.",
            "Atenciosamente,",
            "Equipe de Parcerias",
        ])
    if cat == "spam":
        return opt([
            "Olá,",
            "Agradecemos a mensagem. No momento, não temos interesse.",
            "Por gentileza, remova este email de listas de distribuição, se aplicável.",
            "Atenciosamente,",
            "Equipe",
        ])
    if cat == "suporte":
        return opt([
            "Olá,",
            "Obrigado por entrar em contato com o suporte.",
            "Registramos seu chamado e nossa equipe está investigando o ocorrido.",
            "Assim que tivermos uma atualização, retornaremos com instruções.",
            "Atenciosamente,",
            "Suporte Técnico",
        ])
    if cat == "relatório":
        return opt([
            "Olá,",
            f"Recebemos o relatório{f' referente a {data_ref}' if data_ref else ''}.",
            "Vamos revisar as informações e enviaremos um parecer em seguida.",
            "Obrigado pelo envio.",
            "Atenciosamente,",
            "Equipe",
        ])
    if cat == "alerta de segurança":
        return opt([
            "Olá,",
            "Agradecemos o alerta. Levamos segurança muito a sério.",
            "Nossa equipe já está verificando o incidente reportado e tomará as medidas cabíveis.",
            "Se possível, mantenha o canal aberto para trocarmos mais detalhes.",
            "Atenciosamente,",
            "Segurança da Informação",
        ])

    # Demissão / Carta de demissão
    if "demiss" in cat:
        return opt([
            "Olá,",
            f"Acusamos o recebimento do seu pedido de demissão{f' datado de {data_ref}' if data_ref else ''}.",
            "Agradecemos pela colaboração prestada até aqui.",
            "Nossa equipe de RH dará sequência aos procedimentos de desligamento e retornará com as orientações sobre documentos, prazos e eventuais acertos (ex.: aviso prévio, devolução de equipamentos).",
            "Se precisar de alguma declaração ou tiver dúvidas, por favor, responda este email.",
            "Desejamos sucesso em seus próximos passos.",
            "Atenciosamente,",
            "Recursos Humanos",
        ])

    # Fallback genérico
    return opt([
        "Olá,",
        "Obrigado pela sua mensagem.",
        "Estamos analisando o conteúdo e retornaremos em breve com os próximos passos.",
        "Atenciosamente,",
        "Equipe",
    ])


def read_uploaded_text() -> Optional[str]:
    # Priority: direct text > file upload
    raw_text = request.form.get("email-text", "").strip()
    if raw_text:
        return raw_text

    if "email-file" not in request.files:
        return None
    file = request.files["email-file"]
    if file and file.filename and allowed_file(file.filename):
        # Verificar tamanho do arquivo
        try:
            size = _get_file_size_bytes(file)
        except Exception:
            size = 0
        if size and size > MAX_UPLOAD_BYTES:
            flash(f"Arquivo excede o limite de {MAX_UPLOAD_KB} KB (tamanho: {size // 1024} KB).")
            return None
        filename = secure_filename(file.filename)
        ext = filename.rsplit(".", 1)[1].lower()
        if ext == "txt":
            # Read as UTF-8 with fallback
            data = file.read()
            try:
                return data.decode("utf-8")
            except UnicodeDecodeError:
                try:
                    return data.decode("latin-1")
                except Exception:
                    return data.decode("utf-8", errors="ignore")
        elif ext == "pdf":
            return extract_text_from_pdf(file)
    return None


def create_app():
    app = Flask(__name__, static_folder="public", static_url_path="")
    app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret")

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/processar", methods=["POST"])
    def processar():
        text = read_uploaded_text()
        if not text:
            flash("Nenhum conteúdo de email fornecido. Cole o texto ou envie um .txt/.pdf.")
            return redirect(url_for("index"))

        # Regra: se for mensagem trivial (uma palavra OU apenas números), classificar como spam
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
            # Determinar produtividade a partir da categoria (fallback para a LLM se desconhecida)
            cat_key = (categoria or "").strip().lower()
            mapped = CATEGORY_TO_PRODUCTIVITY.get(cat_key)
            if mapped:
                prod_label = mapped
                prod_ranking = [("Produtivo", 1.0), ("Improdutivo", 0.0)] if mapped == "Produtivo" else [("Improdutivo", 1.0), ("Produtivo", 0.0)]
            else:
                prod_label = result["produtividade"]
                prod_ranking = [("Produtivo", 1.0), ("Improdutivo", 0.0)] if prod_label == "Produtivo" else [("Improdutivo", 1.0), ("Produtivo", 0.0)]
            is_spam = (cat_key == "spam")
        return render_template(
            "resultados.html",
            texto=text,
            categoria=categoria,
            ranking=ranking,
            resposta=resposta,
            produtividade=prod_label,
            produtividade_ranking=prod_ranking,
            is_spam=is_spam,
        )

    @app.route("/api/processar", methods=["POST"])
    def api_processar():
        # Accept both form and JSON
        text = request.form.get("email-text")
        if not text and "email-file" in request.files:
            # Validação explícita de tamanho para API (resposta 413)
            upfile = request.files["email-file"]
            if upfile and upfile.filename and allowed_file(upfile.filename):
                size = _get_file_size_bytes(upfile)
                if size and size > MAX_UPLOAD_BYTES:
                    return {
                        "error": "Arquivo muito grande",
                        "limit_kb": int(MAX_UPLOAD_KB),
                        "size_kb": int(size // 1024),
                    }, 413
            text = read_uploaded_text()
        if not text:
            payload = request.get_json(silent=True) or {}
            text = (payload.get("texto") or payload.get("text") or "").strip()
        if not text:
            return {"error": "Nenhum conteúdo fornecido."}, 400

        # Alinhar API com a regra de mensagens triviais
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
                prod_ranking = [("Produtivo", 1.0), ("Improdutivo", 0.0)] if mapped == "Produtivo" else [("Improdutivo", 1.0), ("Produtivo", 0.0)]
            else:
                prod_label = result["produtividade"]
                prod_ranking = [("Produtivo", 1.0), ("Improdutivo", 0.0)] if prod_label == "Produtivo" else [("Improdutivo", 1.0), ("Produtivo", 0.0)]
        return {
            "categoria": categoria,
            "resposta": resposta,
            "ranking": [(l, float(s)) for l, s in ranking],
            "produtividade": prod_label,
            "produtividade_ranking": [(l, float(s)) for l, s in prod_ranking],
        }

    return app


# Instância em nível de módulo — a Vercel detecta este `app` como WSGI app.
app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    host = os.getenv("HOST", "0.0.0.0")
    app.run(host=host, port=port, debug=True)
