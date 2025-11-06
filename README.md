# 📧 Classificador de Emails com IA

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Flask-green.svg)](https://flask.palletsprojects.com/)
[![ML](https://img.shields.io/badge/ML-Transformers-orange.svg)](https://huggingface.co/transformers/)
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
- **Python 3.8+**: Linguagem principal
- **Flask**: Framework web para criação da API e rotas
- **Transformers (Hugging Face)**: Biblioteca para modelos de NLP
- **PyTorch**: Framework de deep learning
- **NLTK**: Processamento de linguagem natural
- **pypdf**: Extração de texto de arquivos PDF

### Frontend
- **HTML5/CSS3**: Estrutura e estilização
- **Tailwind CSS**: Framework CSS utilitário
- **JavaScript (Vanilla)**: Interatividade e manipulação do DOM

### Modelos de IA
- **joeddav/xlm-roberta-large-xnli**: Modelo multilíngue para classificação zero-shot (otimizado para português brasileiro)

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

- Python 3.8 ou superior
- pip (gerenciador de pacotes do Python)
- Conexão com a internet (para download do modelo na primeira execução)

### Instalação

1. **Clone o repositório**:
   ```bash
   git clone https://github.com/MuriloROL/ClassificadorDeEmails
   cd Desafio-AutoU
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
   
   > ⏱️ **Nota**: A primeira instalação pode demorar alguns minutos devido ao download do PyTorch e outras bibliotecas de ML.

4. **Inicie o servidor**:
   ```bash
   python app.py
   ```

5. **Acesse a aplicação**:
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
ClassificadorDeEmail/
├── app.py                 # Aplicação Flask principal
├── requirements.txt       # Dependências do projeto
├── LICENSE                # Licença MIT
├── README.md             # Documentação
├── static/               # Arquivos estáticos
│   ├── 270-ring.svg     # Spinner de carregamento
│   └── style.css        # Estilos customizados
├── templates/            # Templates HTML
│   ├── index.html       # Página inicial
│   └── resultados.html  # Página de resultados
└── utils/
    └── extract.py       # Utilitários para extração de PDF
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

O projeto utiliza o modelo **joeddav/xlm-roberta-large-xnli**, um modelo multilíngue baseado em XLM-RoBERTa, otimizado para classificação zero-shot. Este modelo é especialmente eficaz para português brasileiro.

### Arquitetura

- **Backend**: Flask com padrão de factory (`create_app()`)
- **Frontend**: HTML5 com Tailwind CSS e JavaScript vanilla
- **Processamento**: Pipeline do Transformers para classificação zero-shot
- **Armazenamento**: LocalStorage para preferências de tema

### Segurança

- Validação de tipos de arquivo permitidos
- Limite de tamanho de upload configurável
- Sanitização de nomes de arquivo
- Tratamento de erros de encoding

## 📝 Notas Importantes

- **Primeira Execução**: O modelo será baixado automaticamente na primeira classificação (pode demorar alguns minutos)
- **PDFs**: Apenas PDFs com texto extraível são suportados (PDFs apenas com imagens não funcionarão)
- **Performance**: A primeira classificação é mais lenta devido ao carregamento do modelo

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
