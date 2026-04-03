# DhanPulse Deployment Guide

## Deployment Options

DhanPulse can be deployed as a single Docker container connecting to a remote
PostgreSQL database (Supabase). The app is stateless — all state lives in the
database and ML artifact storage.

---

## Option 1: Docker (Recommended)

### Build

```bash
docker build -t dhanpulse:latest .
```

### Run

```bash
docker run -d \
  --name dhanpulse \
  -p 8000:8000 \
  -e DATABASE_URL="postgresql+asyncpg://user:pass@host:5432/db" \
  -e DHAN_ACCESS_TOKEN="your-token" \
  -e DHAN_CLIENT_ID="your-client-id" \
  -e SUPABASE_JWT_SECRET="your-jwt-secret" \
  -e ENVIRONMENT="production" \
  -e ENABLE_PIPELINE="true" \
  -e EXECUTION_MODE="paper" \
  dhanpulse:latest
```

### Health Check

```bash
curl http://localhost:8000/api/v1/health
# {"status":"ok","version":"0.1.0","environment":"production"}
```

---

## Option 2: Docker Compose (Local Development)

```bash
# Start everything (PostgreSQL + API + pgAdmin)
docker compose up -d

# View logs
docker compose logs -f api

# Stop
docker compose down
```

Services:
- **API:** http://localhost:8000
- **pgAdmin:** http://localhost:5050 (admin@dhanpulse.dev / admin)
- **PostgreSQL:** localhost:5433

---

## Option 3: Direct (VPS / Bare Metal)

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) installed
- PostgreSQL accessible (Supabase or self-hosted)

### Setup

```bash
# Install dependencies
uv sync

# Copy and configure environment
cp .env.example .env
# Edit .env with production values

# Run migrations
uv run alembic upgrade head

# Start with uvicorn
uv run uvicorn app.main:app \
  --host 0.0.0.0 \
  --port 8000 \
  --workers 2 \
  --log-level warning
```

### Process Management (systemd)

Create `/etc/systemd/system/dhanpulse.service`:

```ini
[Unit]
Description=DhanPulse Trading Platform
After=network.target

[Service]
Type=simple
User=dhanpulse
WorkingDirectory=/opt/dhanpulse
EnvironmentFile=/opt/dhanpulse/.env
ExecStart=/opt/dhanpulse/.venv/bin/uvicorn app.main:app \
  --host 0.0.0.0 \
  --port 8000 \
  --workers 2 \
  --log-level warning
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable dhanpulse
sudo systemctl start dhanpulse
sudo systemctl status dhanpulse
```

---

## Option 4: Cloud Platforms

### Railway / Render / Fly.io

These platforms detect the `Dockerfile` automatically.

**Environment variables** to set in the platform dashboard:
- `DATABASE_URL` (your Supabase connection string)
- `DHAN_ACCESS_TOKEN`
- `DHAN_CLIENT_ID`
- `SUPABASE_JWT_SECRET`
- `ENVIRONMENT=production`
- `ENABLE_PIPELINE=true`
- `EXECUTION_MODE=paper`

### Railway

```bash
# Install Railway CLI
npm install -g @railway/cli

# Login and deploy
railway login
railway init
railway up
```

### Fly.io

```bash
# Install flyctl
curl -L https://fly.io/install.sh | sh

# Launch
fly launch
fly secrets set DATABASE_URL="postgresql+asyncpg://..."
fly secrets set DHAN_ACCESS_TOKEN="..."
fly deploy
```

---

## Database Setup

### Using Supabase (Recommended)

The app connects directly to Supabase PostgreSQL via `asyncpg`. The existing
database already has tables and data from the TypeScript backend.

Connection string format:
```
postgresql+asyncpg://postgres.[project-ref]:[password]@aws-0-[region].pooler.supabase.com:6543/postgres
```

Use the **Session mode** pooler URL (port 5432) or **Transaction mode** (port
6543). For async SQLAlchemy, session mode is preferred.

### Using Local PostgreSQL

```bash
# Start via Docker Compose
docker compose up -d db

# Run migrations
make migrate
```

### Running Migrations

```bash
# Apply all pending migrations
make migrate

# Create a new migration after model changes
make migrate-new MSG="add dhan_security_id to stocks"

# Check current migration state
uv run alembic current

# Rollback one migration
uv run alembic downgrade -1
```

---

## Production Configuration

### Environment Variables

| Variable | Production Value | Notes |
|----------|-----------------|-------|
| `ENVIRONMENT` | `production` | Disables Swagger docs, enables JSON logging |
| `DEBUG` | `false` | Never `true` in production |
| `LOG_LEVEL` | `INFO` | Use `WARNING` to reduce noise |
| `ALLOWED_ORIGINS` | `["https://your-frontend.com"]` | Restrict CORS |
| `RATE_LIMIT` | `100/minute` | Adjust based on expected traffic |
| `ENABLE_PIPELINE` | `true` | Enable data ingestion + predictions |
| `ENABLE_EXECUTION` | `false` | Only enable after paper trading validation |
| `EXECUTION_MODE` | `paper` | Never set to `live` without extensive testing |

### Security Checklist

- [ ] `DEBUG=false` in production
- [ ] `SUPABASE_JWT_SECRET` is set and matches your Supabase project
- [ ] `ALLOWED_ORIGINS` restricts to your frontend domain only
- [ ] `DHAN_ACCESS_TOKEN` is not committed to git
- [ ] Database URL uses SSL (`?sslmode=require`)
- [ ] Rate limiting is configured
- [ ] No `.env` file in the Docker image

### Performance

- Use `--workers 2` for uvicorn (1 worker per CPU core, capped at 2 for
  trading apps to avoid state issues)
- Connection pool: 10 connections + 20 overflow (configured in `db/session.py`)
- Enable `pool_pre_ping=True` for Supabase (handles connection timeouts)

---

## Monitoring

### Logs

In production (`ENVIRONMENT=production`), all logs are JSON-formatted with
correlation IDs:

```json
{
  "event": "prediction_generated",
  "correlation_id": "abc-123",
  "stock": "RELIANCE",
  "direction": "LONG",
  "conviction": 7.5,
  "timestamp": "2026-04-03T10:30:00+05:30"
}
```

### Health Check

```bash
# Basic health
curl http://localhost:8000/api/v1/health

# Use in Docker/K8s health checks
HEALTHCHECK CMD curl -f http://localhost:8000/api/v1/health || exit 1
```

### Uptime Monitoring

Point any uptime monitor (UptimeRobot, Betterstack, etc.) at:
```
GET https://your-domain.com/api/v1/health
Expected: 200 OK
```

---

## Backup and Recovery

### Database

Supabase handles backups automatically (daily backups, point-in-time recovery
on Pro plan).

For self-hosted PostgreSQL:
```bash
# Backup
pg_dump -Fc dhanpulse > backup_$(date +%Y%m%d).dump

# Restore
pg_restore -d dhanpulse backup_20260403.dump
```

### ML Artifacts

ML models are stored in `ml_artifacts/` and tracked by MLflow in `mlruns/`.
Back up these directories or configure MLflow to use a remote tracking server.

---

## Rollback

```bash
# Docker: roll back to previous image
docker stop dhanpulse
docker run -d --name dhanpulse dhanpulse:previous-tag

# Database: roll back one migration
uv run alembic downgrade -1
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `DATABASE_URL not configured` | Set `DATABASE_URL` in `.env` or environment |
| Connection refused to DB | Check DB host/port, ensure PostgreSQL is running |
| `asyncpg` SSL errors | Add `?sslmode=require` to `DATABASE_URL` |
| Dhan API 401 | Regenerate access token at https://dhanhq.co |
| JWT verification fails | Ensure `SUPABASE_JWT_SECRET` matches your project |
| High memory usage | Reduce `pool_size` in `db/session.py` |
| Slow startup | Normal on first request (lazy DB init). Use `pool_pre_ping=True` |
