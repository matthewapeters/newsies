"""
newsies.redis_client.main
"""

import os
import redis

# Handle missing environment variables gracefully
try:
    redis_creds = os.environ.get("REDIS_CREDS", "default:password")
    if ":" in redis_creds:
        user, passwd = redis_creds.split(":", 1)
    else:
        user, passwd = "default", redis_creds
except KeyError:
    # Default values for development/testing
    user, passwd = "default", "password"

REDIS = redis.Redis(host="localhost", db=0, port=6379, password=passwd, username=user)
