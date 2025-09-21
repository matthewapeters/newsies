# Newsies Microservices Guide

This guide provides instructions for managing the Newsies microservices environment.

## Table of Contents
1. [Prerequisites](#prerequisites)
2. [Starting Services](#starting-services)
3. [Stopping Services](#stopping-services)
4. [Accessing the Dashboard](#accessing-the-dashboard)
5. [Downloading News Stories](#downloading-news-stories)
6. [Troubleshooting](#troubleshooting)

## Prerequisites

- Docker and Docker Compose installed
- Sufficient system resources (recommended: 8GB+ RAM, 4+ CPU cores)
- Required ports available: 8000 (API), 5433 (PostgreSQL), 6380 (Redis), 8002 (ChromaDB)

## Starting Services

### Using Docker Compose (Development)

1. Navigate to the project root:
   ```bash
   cd /path/to/newsies
   ```

2. Start all services in detached mode:
   ```bash
   docker compose up -d
   ```

3. Verify all containers are running:
   ```bash
   docker ps
   ```
   You should see three containers: `newsies-postgres`, `newsies-redis`, and `newsies-chromadb`.

### Using Kubernetes (Production)

1. Deploy the API service:
   ```bash
   ./scripts/deploy-newsies-api.sh
   ```

2. Monitor the deployment:
   ```bash
   kubectl get pods -n newsies-api
   ```

## Stopping Services

### Docker Compose

1. Stop all services and remove containers:
   ```bash
   docker compose down
   ```

2. To also remove volumes (deletes all data):
   ```bash
   docker compose down -v
   ```

### Kubernetes

1. Delete the deployment:
   ```bash
   helm uninstall newsies-api -n newsies-api
   ```

2. Delete the namespace (optional):
   ```bash
   kubectl delete namespace newsies-api
   ```

## Accessing the Dashboard

1. The API documentation is available at:
   ```
   http://localhost:8000/docs
   ```

2. ChromaDB dashboard (if enabled):
   ```
   http://localhost:8002
   ```
   - Username: admin
   - Password: admin

## Downloading News Stories

1. Trigger the get-articles pipeline:
   ```bash
   # Using the API
   curl -X POST "http://localhost:8000/v1/run/get-news"
   
   # Or using the CLI
   python -m newsies.main get-news
   ```

2. Monitor the task status:
   ```bash
   # List all tasks
   curl "http://localhost:8000/v1/tasks"
   
   # Get specific task status
   curl "http://localhost:8000/v1/tasks/{task_id}"
   ```

## Common Operations

### View Logs

```bash
# View all container logs
docker compose logs -f

# View specific service logs
docker compose logs -f postgres
```

### Access Database

```bash
# Connect to PostgreSQL
PGPASSWORD=newsies psql -h localhost -p 5433 -U newsies -d newsies

# Connect to Redis
redis-cli -p 6380
```

### Environment Variables

Create a `.env` file in the project root to override default configurations:

```env
# Database
POSTGRES_HOST=localhost
POSTGRES_PORT=5433
POSTGRES_USER=newsies
POSTGRES_PASSWORD=newsies
POSTGRES_DB=newsies

# Redis
REDIS_HOST=localhost
REDIS_PORT=6380

# ChromaDB
CHROMADB_HOST=localhost
CHROMADB_PORT=8002
CHROMADB_USER=admin
CHROMADB_PASSWORD=admin
```

## Troubleshooting

### Common Issues

1. **Port conflicts**:
   - Check if ports are already in use: `lsof -i :<PORT>`
   - Update `docker-compose.yml` with available ports

2. **Container not starting**:
   - Check logs: `docker compose logs <service_name>`
   - Verify resource availability: `docker stats`

3. **Database connection issues**:
   - Check if the database is running: `docker ps | grep postgres`
   - Verify credentials in `.env` file

### Getting Help

For additional support, please check:
- Project documentation in `/docs`
- GitHub issues
- API documentation at `/docs` when services are running
