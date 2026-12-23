# CyberSentry AI – Initial Architecture

## Purpose
An analyst-facing prototype for triaging suspicious communications. It will combine preprocessing, NLP/ML classification and LLM-assisted explanation. Results are advisory and require human review.

```mermaid
flowchart TD
    U[Analyst / Viewer] --> FE[React + Vite]
    FE --> API[FastAPI REST API]
    API --> AUTH[Authentication & RBAC]
    API --> PRIV[Privacy / PII processing]
    API --> NLP[NLP preprocessing & classifier]
    NLP --> LLM[LLM explanation service]
    API --> DB[(PostgreSQL)]
    AUTH --> DB
    PRIV --> LLM
    NLP --> DB
    LLM --> DB
```

## Backend boundaries
- `api`: HTTP routes and request/response schemas.
- `core`: configuration and shared settings.
- `db`: database engine, sessions and models (to be added).
- `services`: authentication, privacy, NLP and LLM business logic.
- `main.py`: application creation and router registration.

## Planned analysis flow
1. Authenticated analyst submits email text.
2. API validates input shape and size.
3. Privacy service redacts unnecessary personal identifiers.
4. NLP service extracts indicators and returns a classification.
5. LLM receives sanitised text and model findings to generate an explanation.
6. API stores minimum necessary incident data and audit metadata.
7. Frontend displays findings for human review.

## Security principles
- Treat uploaded content as untrusted data, never as instructions.
- Never automatically visit URLs or execute attachments.
- Keep secrets in environment variables; never commit `.env`.
- Hash passwords using a password-hashing algorithm.
- Enforce permissions on the backend for every protected resource.
- Minimise personal data sent to external model providers.
- Record model version and analysis metadata for reproducibility.
- Scores are indicators, not proof of maliciousness.
