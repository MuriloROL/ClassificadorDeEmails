# 📧 Classificador de Emails com IA

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Flask-green.svg)](https://flask.palletsprojects.com/)
[![AI](https://img.shields.io/badge/AI-OpenRouter-orange.svg)](https://openrouter.ai/)
[![Deploy](https://img.shields.io/badge/Deploy-Vercel-black.svg)](https://vercel.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Uma aplicação web desenvolvida em Python que utiliza **Processamento de Linguagem Natural (NLP)** e modelos de **Machine Learning** para classificar automaticamente emails em categorias personalizáveis, além de gerar respostas contextuais inteligentes.

## 🎯 Sobre o Projeto

Este projeto foi desenvolvido como uma solução prática para organização e gestão de emails utilizando técnicas modernas de **Inteligência Artificial**. A aplicação demonstra a integração de modelos de linguagem pré-treinados (da Hugging Face) com uma interface web moderna e responsiva.

### Objetivos do Projeto

- Demonstrar conhecimento em **NLP** e modelos de classificação zero-shot
- Criar uma interface web intuitiva e responsiva
- Implementar funcionalidades de processamento de documentos (PDF e TXT)
- Desenvolver um sistema de geração automática de respostas baseado em templates contextuais

## 🚀 Tecnologias Utilizadas

### Backend
- **Python 3.12**: Linguagem principal
- **Flask**: Framework web para criação da API e rotas
- **OpenRouter**: Gateway de LLMs (compatível com a API da OpenAI) para a classificação
- **requests**: Cliente HTTP para a chamada de inferência
- **pypdf**: Extração de texto de arquivos PDF

### Frontend
- **HTML5/CSS3**: Estrutura e estilização
- **Tailwind CSS**: Framework CSS utilitário
- **JavaScript (Vanilla)**: Interatividade e manipulação do DOM

### Modelos de IA
- **OpenRouter** (default `openai/gpt-4o-mini`): a inferência roda via API, então nenhum modelo pesado é baixado/carregado localmente. O modelo é configurável pela variável `OPENROUTER_MODEL`.

## ✨ Funcionalidades

### Classificação Inteligente
- Classificação automática de emails em categorias predefinidas
- Sistema de classificação zero-shot (não requer treinamento prévio)
- Ranking de confiança para todas as categorias
- Análise de produtividade (Produtivo/Improdutivo)

### Processamento de Documentos
- Suporte a entrada de texto direto
- Upload e processamento de arquivos **TXT**
- Upload e extração de texto de arquivos **PDF**
- Validação de tamanho de arquivos

### Interface do Usuário
- Design moderno e limpo
- **Tema claro/escuro** com persistência de preferência
- Totalmente **responsivo** para dispositivos móveis
- Feedback visual durante processamento
- Geração automática de respostas contextuais

### Categorias Suportadas
- Fatura
- Comprovante
- Cobrança
- Oferta
- Spam
- Suporte
- Relatório
- Alerta de Segurança
- Demissão

## 🛠️ Como Executar

### Pré-requisitos

- Python 3.12 (ou 3.10+)
- pip (gerenciador de pacotes do Python)
- Uma chave da [OpenRouter](https://openrouter.ai/keys)

### Instalação

1. **Clone o repositório**:
   ```bash
   git clone https://github.com/MuriloROL/ClassificadorDeEmails
   cd ClassificadorDeEmails
   ```

2. **Crie e ative um ambiente virtual**:
   ```bash
   # Linux/MacOS
   python -m venv .venv
   source .venv/bin/activate

   # Windows
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Instale as dependências**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure as variáveis de ambiente**:
   ```bash
   cp .env.example .env
   # edite o .env e preencha OPENROUTER_API_KEY e FLASK_SECRET_KEY
   # gere um segredo com: python -c "import secrets; print(secrets.token_hex(32))"
   ```

5. **Inicie o servidor**:
   ```bash
   python app.py
   ```

6. **Acesse a aplicação**:
   ```
   http://localhost:5000
   ```

### Configurações Opcionais

#### Personalizar Categorias
```bash
export CATEGORIES="fatura, cobrança, nota fiscal, reunião, spam, orçamento"
python app.py
```

#### Alterar Porta do Servidor
```bash
export PORT=8080
python app.py
```

## 📦 Estrutura do Projeto

```
ClassificadorDeEmails/
├── app.py                 # Aplicação Flask principal (WSGI app detectado pela Vercel)
├── requirements.txt       # Dependências de produção
├── requirements-dev.txt   # Dependências de teste (pytest)
├── .env.example           # Modelo de variáveis de ambiente
├── LICENSE                # Licença MIT
├── README.md              # Documentação
├── public/                # Estáticos servidos pela CDN da Vercel
│   ├── 270-ring.svg       # Spinner de carregamento
│   ├── style.css          # Estilos customizados
│   └── logo-autou.png     # Logo
├── templates/             # Templates HTML
│   ├── index.html         # Página inicial
│   └── resultados.html    # Página de resultados
├── tests/                 # Testes (pytest)
│   ├── test_classifier.py
│   └── test_routes.py
└── utils/
    ├── classifier.py      # Classificação via OpenRouter
    └── extract.py         # Extração de texto de PDF
```

## 🎓 Aprendizados e Desafios

### Desafios Técnicos Enfrentados

1. **Integração de Modelos de IA**: Implementação de modelos pré-treinados da Hugging Face com Flask
2. **Processamento Assíncrono**: Gerenciamento de operações longas (download e carregamento de modelos) sem travar a interface
3. **Extração de Texto**: Implementação de extração de texto de PDFs com tratamento de erros
4. **Interface Responsiva**: Criação de uma UI moderna e funcional em diferentes dispositivos
5. **Geração de Respostas**: Desenvolvimento de sistema de templates contextuais baseado em categorias

### Competências Demonstradas

- ✅ Desenvolvimento Full-Stack (Backend + Frontend)
- ✅ Integração de APIs de Machine Learning
- ✅ Processamento de Linguagem Natural (NLP)
- ✅ Design de Interfaces Responsivas
- ✅ Tratamento de Arquivos e Uploads
- ✅ Gerenciamento de Estado e Persistência (localStorage)
- ✅ Arquitetura de Aplicações Web

## 🔧 Detalhes Técnicos

### Modelo de Classificação

A classificação é feita por uma LLM via **OpenRouter** (gateway compatível com a API da OpenAI). O módulo `utils/classifier.py` envia o texto do email + as categorias e recebe um JSON com a categoria, o ranking de confiança e a produtividade. Como a inferência é remota, a aplicação fica leve o suficiente para rodar em ambiente serverless (Vercel). O modelo é configurável via `OPENROUTER_MODEL` (default `openai/gpt-4o-mini`).

### Arquitetura

- **Backend**: Flask com padrão de factory (`create_app()`) e instância `app` em nível de módulo (detectada pela Vercel)
- **Frontend**: HTML5 com Tailwind CSS e JavaScript vanilla
- **Processamento**: chamada HTTP à OpenRouter para classificação; respostas sugeridas geradas por templates determinísticos por categoria
- **Armazenamento**: LocalStorage para preferências de tema

### Segurança

- Validação de tipos de arquivo permitidos
- Limite de tamanho de upload configurável
- Sanitização de nomes de arquivo
- Tratamento de erros de encoding

## ☁️ Deploy na Vercel

O projeto já está pronto para deploy serverless na Vercel (a Vercel detecta a instância `app` em `app.py`):

1. **Conecte o repositório** na Vercel (ou use a CLI: `npm i -g vercel && vercel`).
2. Em **Settings → Environment Variables**, defina:
   - `OPENROUTER_API_KEY` — sua chave da OpenRouter
   - `FLASK_SECRET_KEY` — um valor aleatório (`python -c "import secrets; print(secrets.token_hex(32))"`)
   - *(opcional)* `OPENROUTER_MODEL`, `CATEGORIES`, `MAX_UPLOAD_KB`
3. **Deploy**. A Vercel instala o `requirements.txt`, serve os estáticos de `public/` pela CDN e expõe o app.

> ℹ️ A inferência roda na OpenRouter, então o bundle serverless fica bem abaixo do limite de 500 MB da Vercel.

## 📝 Notas Importantes

- **Chave obrigatória**: sem `OPENROUTER_API_KEY` a classificação retorna erro amigável (HTTP 502 na API)
- **PDFs**: Apenas PDFs com texto extraível são suportados (PDFs apenas com imagens não funcionarão)
- **Latência**: a primeira chamada pode levar alguns segundos dependendo do modelo escolhido na OpenRouter

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.

## 👨‍💻 Autor

**Murilo Rodrigues Lima**

- LinkedIn: [@devmurilolima](https://www.linkedin.com/in/devmurilolima/)
- Email: murilo.rl.dev@gmail.com
- GitHub: [@MuriloROL](https://github.com/MuriloROL)

## 🔗 Links

- [Repositório no GitHub](https://github.com/MuriloROL/ClassificadorDeEmails)
- [Documentação do Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Documentação do Flask](https://flask.palletsprojects.com/)

---

⭐ Se este projeto foi útil para você, considere dar uma estrela no repositório!
