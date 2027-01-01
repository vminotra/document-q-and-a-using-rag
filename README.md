# Document Q&A with RAG

Upload PDF documents, ask questions about them, and check every answer against the source passages it came from.
You can try it out at [vminotra.duckdns.org](vminotra.duckdns.org), it is password protected, you may reach out to me at vminotra@gmail.com for access. 

<!-- Add a screenshot: ![Ask page](docs/ask-page.png) -->
<!-- Add your demo video link here -->

## Features

- **Ask questions** and get answers with their sources: document, page number and passage text
- **Declines to answer** when no retrieved passage is close enough to the question
- **Manage documents:** create collections, upload PDFs, list and delete documents
- **Two chunking strategies:** fixed token and sentence based
- **Measured retrieval:** a labelled question set with precision, recall and MRR

## Architecture

```mermaid
flowchart LR
    U[Browser] -->|HTTPS| C[Caddy]
    C --> N[Nginx<br/>React app, password, rate limits]
    N --> I[Ingestion API<br/>FastAPI]
    N --> Q[Q&A API<br/>FastAPI]
    I --> D[(ChromaDB)]
    Q --> D
    I --> H[Cohere API]
    Q --> H
```

Caddy is used in production only. Locally, you connect straight to Nginx.

| Part | Technology |
|---|---|
| Front end | React, TypeScript, Vite, React Router |
| APIs | Python 3.14, FastAPI, Pydantic |
| Vector database | ChromaDB 1.5.9 |
| Models | Cohere |
| PDF processing | PyMuPDF, NLTK, tiktoken |
| Infrastructure | Docker Compose, Nginx, Caddy, AWS EC2 |
| CI/CD | GitHub Actions with pull-based deployment |

## How it works

**Ingestion:** text is extracted from the PDF page by page, split into chunks, embedded and stored in ChromaDB with its document name and page number. Uploading a document with the same ID replaces it.

**Question answering:** the question is embedded and the 5 closest chunks are retrieved. Chunks beyond the distance threshold are dropped. If none remain, the app says the documents don't contain the answer without calling the chat model. Otherwise the remaining chunks become the context for the answer.

## Quick start

You need Docker with Compose 2.24 or later, and a Cohere API key.

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
cp .env.example .env    # then add your COHERE_API_KEY
```

Create a password for the web app. You will be asked to type it twice.

```bash
docker run --rm -it -v "${PWD}:/work" httpd:alpine htpasswd -cB /work/.htpasswd demo
```

Start the application:

```bash
docker compose up --build -d
```

Open http://localhost:3000 and sign in as `demo`. Create a collection on the **Documents** page, upload a PDF, then ask about it on the **Ask** page.

`docker compose down` keeps your data. `docker compose down -v` deletes it.

## API

| Service | Method | Path | Purpose |
|---|---|---|---|
| Q&A (port 8000) | POST | `/qa` | Ask a question |
| Ingestion (port 8001) | POST | `/documents/ingest` | Upload a PDF |
| Ingestion | GET | `/collections` | List collections |
| Ingestion | GET | `/documents` | List documents in a collection |
| Ingestion | GET | `/documents/{document_id}` | Document statistics |
| Ingestion | DELETE | `/documents/{document_id}` | Delete a document |

Both services also expose `/health`, and interactive documentation at `/docs`. These ports accept connections from your own machine only.

## Development

Run the tests:

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

Work on the front end with live reload, while the Compose services are running:

```bash
cd frontend
npm install
npm run dev
```

## Retrieval evaluation

Measured on 32 answerable and 8 unanswerable questions, searching all documents with the top 5 chunks. Precision and recall are calculated on pages.

**Chunking strategies** (distance threshold 1.65):

| Strategy | Precision@5 | Recall@5 | MRR |
|---|---|---|---|
| Fixed token | 0.391 | **0.804** | **0.881** |
| Sentence | 0.348 | **0.804** | 0.774 |
| Sentence, 200-word limit | **0.397** | 0.781 | 0.854 |

Fixed token chunking was chosen for its ranking and recall. The differences from the 200-word variant are small for a set of this size.

**Diversification:** picking 5 chunks out of 10 raised fixed token recall to 0.847 but lowered precision to 0.344. The app does not use it.

**Distance threshold:** at 1.65, no unanswerable question was rejected. The closest distances were 0.63 to 1.07 for answerable questions and 1.49 to 1.61 for unanswerable ones.

| Threshold | Precision@5 | Recall@5 | Unanswerable rejected |
|---|---|---|---|
| 1.65 | 0.391 | 0.804 | 0 of 8 |
| 1.25 | 0.398 | 0.804 | 8 of 8 |

The threshold was chosen using these same questions, so 8 of 8 is likely optimistic. It also depends on the embedding model and chunking strategy.

## Deployment

The app runs on an AWS EC2 instance with `docker-compose.prod.yml` adding Caddy for HTTPS. On the server, `.env` also sets:

```
SITE_ADDRESS=your-domain.example
COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml
```

On every push to `master`, GitHub Actions runs the tests, lint and front-end build. If they pass, it moves the `production` branch to that commit. A scheduled script on the server checks the branch every two minutes, then pulls and rebuilds.

## Design decisions

- **Separate ingestion and Q&A services:** each has one job and can be changed on its own.
- **ChromaDB as its own service:** both APIs share one database over HTTP.
- **A single server first:** the same Compose setup runs locally and in production, and the database stays on a normal disk.
- **Pull-based deployment:** the AWS account type did not allow the identity provider needed for GitHub OIDC. Pulling also avoids storing cloud credentials in GitHub or opening SSH to it.

## Limitations and next steps

- One shared login, with no user accounts or per-user documents
- Rate limits slow abuse but do not cap total API usage
- Answer quality is not yet measured, only retrieval
- Planned: excerpt-level evaluation, harder unanswerable questions, reranking and streaming answers
