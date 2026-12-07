# SolarShield Web Application

Full-stack web interface for SolarShield PV diagnostics (**React + TypeScript + Tailwind CSS + FastAPI + PostgreSQL + Docker**).

## Local Development (Fastest for Live Demo)

1. Start the FastAPI backend (port `8000`):
```powershell
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

2. Start the React/Vite frontend (port `5173`, auto-proxies `/api` and `/health` to `:8000`):
```powershell
cd frontend
npm run dev
```

3. Open `http://localhost:5173` (and Swagger API docs at `http://127.0.0.1:8000/docs`).

## Full Docker Deployment (PostgreSQL 16 + FastAPI + Nginx/React)
```powershell
docker compose up --build
```
Then open `http://localhost:3000`.
