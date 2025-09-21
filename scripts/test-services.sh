#!/bin/bash

# Exit on error
set -e

# Colors for output
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Function to check if a service is healthy
check_service_health() {
    local service_name=$1
    local max_attempts=30
    local attempt=0
    local health_status=0

    echo -n "Waiting for $service_name to be healthy..."
    
    while [ $attempt -lt $max_attempts ]; do
        container_id=$(docker ps -q -f name=$service_name)
        if [ -z "$container_id" ]; then
            echo -e "\n${RED}Error: Container $service_name is not running${NC}"
            return 1
        fi
        
        health_status=$(docker inspect --format='{{.State.Health.Status}}' $container_id 2>/dev/null || echo "starting")
        
        if [ "$health_status" = "healthy" ]; then
            echo -e " ${GREEN}✓${NC}"
            return 0
        fi
        
        echo -n "."
        sleep 2
        attempt=$((attempt + 1))
    done
    
    echo -e "\n${RED}Error: $service_name did not become healthy after $max_attempts attempts${NC}"
    return 1
}

# Function to test API endpoints
test_api_endpoints() {
    echo -e "\n${GREEN}Testing API endpoints...${NC}"
    
    # Test health endpoint
    echo -n "Testing /health endpoint..."
    health_status=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/health)
    if [ "$health_status" -eq 200 ]; then
        echo -e " ${GREEN}✓${NC}"
    else
        echo -e " ${RED}✗ (Status: $health_status)${NC}"
        return 1
    fi
    
    # Test API docs endpoint
    echo -n "Testing /docs endpoint..."
    docs_status=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/docs)
    if [ "$docs_status" -eq 200 ]; then
        echo -e " ${GREEN}✓${NC}"
    else
        echo -e " ${RED}✗ (Status: $docs_status)${NC}"
        return 1
    fi
    
    # Test login endpoint
    echo -n "Testing login endpoint..."
    login_response=$(curl -s -o /dev/null -w "%{http_code}" -X POST "http://localhost:8000/v1/login?username=testuser")
    if [ "$login_response" -eq 200 ] || [ "$login_response" -eq 307 ]; then
        echo -e " ${GREEN}✓${NC}"
    else
        echo -e " ${RED}✗ (Status: $login_response)${NC}"
        return 1
    fi
}

# Main execution
echo -e "${GREEN}Starting Newsies Services Test${NC}"
echo "================================"

# Set the full path to the test compose file
COMPOSE_FILE="$(pwd)/docker-compose.test.yml"

# Check if docker-compose is running
if ! docker-compose -f "$COMPOSE_FILE" ps | grep -q "Up"; then
    echo "Starting test environment..."
    docker-compose -f "$COMPOSE_FILE" up -d
fi

# Check services health
check_service_health "newsies-redis-test"
check_service_health "newsies-postgres-test"
check_service_health "newsies-chromadb-test"
check_service_health "newsies-api-test"

# Test API endpoints
test_api_endpoints

# Check analyzer service logs
echo -e "\n${GREEN}Checking analyzer service logs...${NC}"
docker logs newsies-analyzer-test --tail 20

echo -e "\n${GREEN}Test completed successfully!${NC}"
echo -e "\nYou can access the following services:"
echo "- API Docs: http://localhost:8000/docs"
echo "- ChromaDB: http://localhost:8001"

exit 0
