"""
newsies_trainer.pipelines.task_status

A wrapper around the common Redis task status system for the trainer package.
"""

from newsies_common.redis_task_status import get_task_status

# Use the common Redis task status system
TASK_STATUS = get_task_status()
