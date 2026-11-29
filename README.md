# Lumen: An Intelligent Research Assistant

BCSP-064 Project, Bachelor of Computer Applications, Indira Gandhi National Open University.

Lumen answers research questions in plain English with evidence from scholarly papers. It understands follow-up questions in the context of the conversation, ranks papers by meaning with a MiniLM transformer and FAISS, writes the answer with a language model, and links every cited statement to its source.

![Lumen in use](docs/demo.gif)

## Links

- Live application: [https://lumen-kcti.onrender.com](https://lumen-kcti.onrender.com)
- Source code: [https://github.com/Srishti-Kaushik-01/lumen](https://github.com/Srishti-Kaushik-01/lumen)

## Technology

Python 3.11, Flask, PostgreSQL (SQLite for local use), MiniLM (all-MiniLM-L6-v2) with ONNX Runtime, FAISS, spaCy, OpenAlex, and Groq (Google Gemini as backup).

## Running Locally

From the `code/` folder:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python model.py                   # downloads the MiniLM model once
python app.py                     # starts the application
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in a browser.

## Configuration

Settings are read from environment variables or from a `code/.env` file containing `NAME=value` lines. All are optional for local use.

| Variable                                                 | Purpose                                                                 |
| -------------------------------------------------------- | ----------------------------------------------------------------------- |
| `GROQ_API_KEY`                                         | Language model that writes the answers (free key from console.groq.com) |
| `GEMINI_API_KEY`                                       | Backup language model (free key from aistudio.google.com)               |
| `OPENALEX_API_KEY`                                     | Higher search allowance on OpenAlex                                     |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`           | Enables “Continue with Google”                                        |
| `DATABASE_URL`, `SECRET_KEY`, `APP_ENV=production` | Required for deployment                                                 |

Without a language model key, answers are given as quoted evidence from the papers.

## Testing

From the project root:

```bash
python tests/evaluate.py                    # unit and integration tests
python tests/evaluate.py --real --live      # adds model and live search checks
```

## Deployment

The application is deployed on Render with a PostgreSQL database on Neon. Start command:

```bash
gunicorn --workers 1 --threads 4 --timeout 120 app:app
```
