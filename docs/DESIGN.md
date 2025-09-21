# Newsies System Design

## Document Version
* **Version**: 1.0.0
* **Last Updated**: 2025-09-21
* **Status**: Draft

## Table of Contents
1. [Architecture Overview](#architecture-overview)
2. [Component Design](#component-design)
3. [Data Models](#data-models)
4. [API Specifications](#api-specifications)
5. [Sequence Flows](#sequence-flows)
6. [State Management](#state-management)
7. [Error Handling](#error-handling)
8. [Performance Considerations](#performance-considerations)
9. [Security](#security)
10. [Deployment](#deployment)
11. [Version History](#version-history)

## Architecture Overview

### System Context

```mermaid
graph TD
    A[User] -->|Interacts with| B[Newsies Frontend]
    B -->|API Calls| C[Newsies API]
    C -->|Read/Write| D[(ChromaDB)]
    C -->|Cache| E[(Redis)]
    C -->|Persist| F[(PostgreSQL)]
    C -->|Process| G[LLM Services]
```

### Core Components

1. **API Gateway**
   - Entry point for all client requests
   - Request routing and composition
   - Authentication & Authorization

2. **News Scraper Service**
   - Fetch and parse news articles
   - Extract entities and metadata
   - Store raw and processed content

3. **Analysis Service**
   - Generate summaries
   - Extract key topics and entities
   - Sentiment analysis

4. **LLM Integration**
   - Fine-tuned models
   - Prompt engineering
   - Response generation

## Component Design

### API Gateway

**Responsibilities**:
- Request validation
- Rate limiting
- Authentication/Authorization
- Request/Response transformation

**Interfaces**:
```python
class APIGateway:
    async def authenticate(self, token: str) -> User:
        """Validate JWT token and return user context"""
        
    async def route_request(self, request: Request) -> Response:
        """Route request to appropriate service"""
```

### News Scraper Service

**Responsibilities**:
- Fetch articles from sources
- Parse and normalize content
- Extract metadata and entities

**Data Flow**:
1. Receive URL or search query
2. Fetch content
3. Parse and extract
4. Store in ChromaDB
5. Return processed content

## Data Models

### Article
```typescript
interface Article {
  id: string;
  title: string;
  content: string;
  source: string;
  published_at: DateTime;
  entities: Entity[];
  summary: string;
  embeddings: number[];
  metadata: {
    language: string;
    word_count: number;
    categories: string[];
  };
}
```

## API Specifications

### Endpoints

#### GET /v1/articles
- **Description**: List articles with filtering
- **Query Params**:
  - `q`: Search query
  - `limit`: Pagination limit
  - `offset`: Pagination offset
  - `sources`: Comma-separated source names

## Sequence Flows

### Article Processing Flow
```mermaid
sequenceDiagram
    participant C as Client
    participant A as API Gateway
    participant S as Scraper Service
    participant D as Database
    
    C->>A: POST /v1/articles
    A->>S: Process URL
    S->>D: Store article
    D-->>S: Confirmation
    S-->>A: Article processed
    A-->>C: 201 Created
```

## State Management

### Session State
- JWT-based authentication
- Redis-backed session store
- 24-hour expiration

## Error Handling

### Error Response Format
```json
{
  "error": {
    "code": "INVALID_INPUT",
    "message": "Invalid input parameters",
    "details": {
      "field": "title",
      "issue": "required field missing"
    },
    "request_id": "req_12345"
  }
}
```

## Performance Considerations

### Caching Strategy
- Redis cache with 5-minute TTL for article lists
- 1-hour TTL for individual articles
- Stale-while-revalidate pattern

## Security

### Authentication
- JWT with HS256
- Short-lived access tokens (15m)
- Refresh tokens (7d)

## Deployment

### Infrastructure
- Kubernetes cluster
- Auto-scaling based on CPU/memory
- Multi-AZ for high availability

## Version History

### 1.0.0 (2025-09-21)
- Initial version
- Basic architecture and component design
- Core API specifications
