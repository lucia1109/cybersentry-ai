# CyberSentry AI

AI-assisted cybersecurity incident triage prototype.

## Requirements
- Python 3.11+
- Node.js 20+
- npm
- Docker Desktop (recommended for PostgreSQL)
- VS Code

## Backend setup (PowerShell)
```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload
```
If activation is blocked:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```
API: http://127.0.0.1:8000  
Swagger: http://127.0.0.1:8000/docs  
Health: http://127.0.0.1:8000/api/v1/health

## PostgreSQL
From the project root:
```powershell
docker compose up -d db
```
Stop: `docker compose down`  
Stop and delete local database volume: `docker compose down -v` (deletes local data).

## Frontend (second terminal)
```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```
Frontend: http://localhost:5173

## Tests
From `backend` with its virtual environment active:
```powershell
pytest
```

## Current scope
Implemented: FastAPI app, health endpoint, React/Vite starter, environment settings, PostgreSQL dev service, one API test.
Not yet implemented: authentication, database models/migrations, NLP, ML, LLM, PII redaction, audit logging or production security.
See `docs/architecture.md`.
