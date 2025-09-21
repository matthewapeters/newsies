#!/bin/bash

# Exit on error
set -e

# Set default values
NAMESPACE="newsies-api"
RELEASE_NAME="newsies-api"
CHART_PATH="./helm-charts/newsies-api"

# Create namespace if it doesn't exist
echo "Creating namespace ${NAMESPACE} if it doesn't exist..."
kubectl create namespace ${NAMESPACE} --dry-run=client -o yaml | kubectl apply -f -

# Add Bitnami Helm repository if not already added
echo "Adding and updating Helm repositories..."
helm repo add bitnami https://charts.bitnami.com/bitnami || true
helm repo update

# Install PostgreSQL
echo "Installing PostgreSQL..."
helm upgrade --install ${RELEASE_NAME}-postgresql bitnami/postgresql \
  --namespace ${NAMESPACE} \
  --set auth.postgresPassword=newsies \
  --set auth.username=newsies \
  --set auth.password=newsies \
  --set auth.database=newsies \
  --set primary.service.port=5432 \
  --set primary.persistence.enabled=true \
  --set primary.persistence.size=8Gi \
  --wait

# Wait for PostgreSQL to be ready
echo "Waiting for PostgreSQL to be ready..."
kubectl wait --namespace ${NAMESPACE} \
  --for=condition=ready pod \
  --selector=app.kubernetes.io/name=postgresql \
  --timeout=300s

# Install the Newsies API
echo "Installing Newsies API..."
helm upgrade --install ${RELEASE_NAME} ${CHART_PATH} \
  --namespace ${NAMESPACE} \
  --set image.repository=newsies-api \
  --set image.tag=latest \
  --set image.pullPolicy=IfNotPresent \
  --set postgresql.enabled=false \
  --set postgresqlHost=${RELEASE_NAME}-postgresql.${NAMESPACE}.svc.cluster.local \
  --set postgresqlPort=5432 \
  --set postgresqlDatabase=newsies \
  --set postgresqlUsername=newsies \
  --set postgresqlPassword=newsies \
  --set redis.host=newsies-redis-master.newsies.svc.cluster.local \
  --set redis.port=6379 \
  --set chromadb.host=newsies-chromadb.newsies.svc.cluster.local \
  --set chromadb.port=8000 \
  --wait

# Wait for the API to be ready
echo "Waiting for Newsies API to be ready..."
kubectl wait --namespace ${NAMESPACE} \
  --for=condition=ready pod \
  --selector=app.kubernetes.io/name=${RELEASE_NAME} \
  --timeout=300s

echo "Newsies API deployment completed successfully!"
echo "To access the API, run:"
echo "kubectl port-forward svc/${RELEASE_NAME} 8000:8000 -n ${NAMESPACE}"
