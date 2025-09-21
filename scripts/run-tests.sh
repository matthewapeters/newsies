#!/bin/bash
set -e

echo "Setting up test environment..."

# Create a temporary directory for testing
TEST_DIR="/tmp/newsies-test-$(date +%s)"
mkdir -p "$TEST_DIR"

# Copy the compose file to the test directory
cp "$(pwd)/docker-compose.test.yml" "$TEST_DIR/"

# Change to the test directory
cd "$TEST_DIR"

# Start the services
echo "Starting services..."
docker-compose -f docker-compose.test.yml up -d

# Wait for services to be ready
echo "Waiting for services to be ready..."
sleep 10

# Check if services are running
echo "Checking service status..."
docker-compose -f docker-compose.test.yml ps

echo -e "\nTest environment is ready!"
echo "API Docs: http://localhost:8000/docs"
echo "ChromaDB: http://localhost:8001"
echo "\nTo stop the test environment, run:"
echo "cd $TEST_DIR && docker-compose -f docker-compose.test.yml down"
