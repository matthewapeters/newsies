#!/bin/bash
set -e

# Set the full path to the project directory
PROJECT_DIR="/home/mpeters/Projects/newsies"
COMPOSE_FILE="$PROJECT_DIR/docker-compose.test.yml"

echo "Project directory: $PROJECT_DIR"
echo "Compose file: $COMPOSE_FILE"

# Verify the compose file exists
if [ ! -f "$COMPOSE_FILE" ]; then
    echo "Error: Compose file not found at $COMPOSE_FILE"
    exit 1
fi

echo "Starting services..."
cd "$PROJECT_DIR"
docker-compose -f "$COMPOSE_FILE" up -d

echo -e "\nServices started. You can access:"
echo "- API Docs: http://localhost:8000/docs"
echo "- ChromaDB: http://localhost:8001"
echo "\nTo stop the services, run:"
echo "cd $PROJECT_DIR && docker-compose -f $COMPOSE_FILE down"
