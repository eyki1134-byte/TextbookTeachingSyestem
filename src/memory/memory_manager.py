"""
Redis-based memory management for short-term and long-term memory.

Short-term memory (Session):
- Key pattern: session:{session_id}:messages
- Stores current conversation messages with TTL (default 30 min)
- Auto-expires to free resources

Long-term memory (User Profile):
- Key pattern: user:{user_id}:profile
- Stores user learning records, mastery levels, error logs
- Persistent (no TTL), accumulates over time
"""

import logging
import json
from typing import List, Dict, Any, Optional
from datetime import datetime

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage,
)

from src.config import (
    REDIS_HOST,
    REDIS_PORT,
    REDIS_PASSWORD,
    REDIS_DB,
    SESSION_TTL,
)

logger = logging.getLogger(__name__)


class MemoryManager:
    """
    Manages short-term and long-term memory via Redis.

    Short-term: session conversation history (TTL)
    Long-term: user learning profile (persistent)
    """

    def __init__(
        self,
        host: str = REDIS_HOST,
        port: int = REDIS_PORT,
        password: Optional[str] = REDIS_PASSWORD,
        db: int = REDIS_DB,
        session_ttl: int = SESSION_TTL,
    ):
        self.host = host
        self.port = port
        self.password = password
        self.db = db
        self.session_ttl = session_ttl
        self._redis = None

    @property
    def redis(self):
        """Lazy Redis connection."""
        if self._redis is None:
            try:
                import redis
                self._redis = redis.Redis(
                    host=self.host,
                    port=self.port,
                    password=self.password or None,
                    db=self.db,
                    decode_responses=True,
                    socket_connect_timeout=5,
                )
                self._redis.ping()
                logger.info(f"Connected to Redis at {self.host}:{self.port}")
            except ImportError:
                raise ImportError("redis-py is required. Install: pip install redis")
            except Exception as e:
                logger.error(f"Redis connection failed: {e}")
                self._redis = None
        return self._redis

    @property
    def is_available(self) -> bool:
        """Check if Redis is connected."""
        return self.redis is not None

    # ============================================================
    # Short-term Memory (Session)
    # ============================================================

    def save_session_history(self, session_id: str, messages: List[BaseMessage]) -> bool:
        """
        Save conversation messages to session memory.

        Args:
            session_id: Unique session identifier.
            messages: List of LangChain message objects.

        Returns:
            True if saved successfully.
        """
        if not self.is_available:
            return False

        key = f"session:{session_id}:messages"
        try:
            serialized = [self._serialize_message(msg) for msg in messages]
            self.redis.setex(key, self.session_ttl, json.dumps(serialized, ensure_ascii=False))
            logger.debug(f"Saved {len(serialized)} messages to {key} (TTL={self.session_ttl}s)")
            return True
        except Exception as e:
            logger.error(f"Failed to save session history: {e}")
            return False

    def get_session_history(self, session_id: str) -> List[BaseMessage]:
        """
        Load conversation messages from session memory.

        Args:
            session_id: Unique session identifier.

        Returns:
            List of LangChain message objects, or empty list if not found.
        """
        if not self.is_available:
            return []

        key = f"session:{session_id}:messages"
        try:
            data = self.redis.get(key)
            if data:
                messages_data = json.loads(data)
                return [self._deserialize_message(m) for m in messages_data]
        except Exception as e:
            logger.error(f"Failed to load session history: {e}")
        return []

    def extend_session_ttl(self, session_id: str) -> bool:
        """Extend the TTL for a session (activity heartbeat)."""
        if not self.is_available:
            return False
        key = f"session:{session_id}:messages"
        try:
            self.redis.expire(key, self.session_ttl)
            return True
        except Exception:
            return False

    def clear_session(self, session_id: str) -> bool:
        """Delete a session's short-term memory."""
        if not self.is_available:
            return False
        key = f"session:{session_id}:messages"
        try:
            self.redis.delete(key)
            return True
        except Exception:
            return False

    # ============================================================
    # Long-term Memory (User Profile)
    # ============================================================

    def save_user_profile(self, user_id: str, profile: Dict[str, Any]) -> bool:
        """
        Save user learning profile to long-term memory.

        Profile structure:
        {
            "user_id": "...",
            "learning_topics": {"topic_name": "mastery_level"},
            "completed_exercises": [{...}],
            "error_log": [{...}],
            "total_sessions": 10,
            "last_active": "2026-01-01T00:00:00",
            "preferences": {},
        }
        """
        if not self.is_available:
            return False

        key = f"user:{user_id}:profile"
        try:
            profile["updated_at"] = datetime.now().isoformat()
            self.redis.set(key, json.dumps(profile, ensure_ascii=False))
            logger.debug(f"Saved profile for user:{user_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to save user profile: {e}")
            return False

    def get_user_profile(self, user_id: str) -> Dict[str, Any]:
        """Load user learning profile from long-term memory."""
        if not self.is_available:
            return self._default_profile(user_id)

        key = f"user:{user_id}:profile"
        try:
            data = self.redis.get(key)
            if data:
                return json.loads(data)
        except Exception as e:
            logger.error(f"Failed to load user profile: {e}")
        return self._default_profile(user_id)

    def update_learning_topic(self, user_id: str, topic: str, mastery_level: float) -> bool:
        """
        Update the mastery level for a specific topic.

        Args:
            user_id: User identifier.
            topic: Topic name (e.g., "Python", "Machine Learning").
            mastery_level: Mastery score 0.0-1.0.
        """
        profile = self.get_user_profile(user_id)
        profile.setdefault("learning_topics", {})[topic] = round(mastery_level, 2)
        return self.save_user_profile(user_id, profile)

    def log_exercise_result(
        self,
        user_id: str,
        topic: str,
        score: float,
        max_score: float,
        exercise_data: Dict[str, Any],
    ) -> bool:
        """Record an exercise result in the user's profile."""
        profile = self.get_user_profile(user_id)

        record = {
            "topic": topic,
            "score": score,
            "max_score": max_score,
            "percentage": round(score / max_score * 100, 1) if max_score > 0 else 0,
            "timestamp": datetime.now().isoformat(),
            "exercise_data": exercise_data,
        }

        profile.setdefault("completed_exercises", []).append(record)
        # Keep only last 100 exercises
        if len(profile["completed_exercises"]) > 100:
            profile["completed_exercises"] = profile["completed_exercises"][-100:]

        # Update topic mastery (simple moving average)
        current = profile.get("learning_topics", {}).get(topic, 0.0)
        new_mastery = current * 0.7 + (score / max_score) * 0.3 if max_score > 0 else current
        profile.setdefault("learning_topics", {})[topic] = round(new_mastery, 2)

        return self.save_user_profile(user_id, profile)

    def log_error(
        self,
        user_id: str,
        topic: str,
        error_type: str,
        description: str,
    ) -> bool:
        """Log a learning error for future review."""
        profile = self.get_user_profile(user_id)

        error_record = {
            "topic": topic,
            "error_type": error_type,
            "description": description,
            "timestamp": datetime.now().isoformat(),
        }

        profile.setdefault("error_log", []).append(error_record)
        if len(profile["error_log"]) > 200:
            profile["error_log"] = profile["error_log"][-200:]

        return self.save_user_profile(user_id, profile)

    # ============================================================
    # Helpers
    # ============================================================

    @staticmethod
    def _default_profile(user_id: str) -> Dict[str, Any]:
        """Create a default user profile."""
        return {
            "user_id": user_id,
            "learning_topics": {},
            "completed_exercises": [],
            "error_log": [],
            "total_sessions": 0,
            "preferences": {},
            "created_at": datetime.now().isoformat(),
        }

    @staticmethod
    def _serialize_message(msg: BaseMessage) -> dict:
        """Serialize a LangChain message to JSON."""
        msg_type = type(msg).__name__
        data = {
            "type": msg_type,
            "content": msg.content if hasattr(msg, "content") else str(msg),
        }

        # Handle additional kwargs
        if hasattr(msg, "additional_kwargs") and msg.additional_kwargs:
            data["additional_kwargs"] = msg.additional_kwargs

        # Handle tool calls
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            data["tool_calls"] = msg.tool_calls

        # Handle tool call ID
        if hasattr(msg, "tool_call_id") and msg.tool_call_id:
            data["tool_call_id"] = msg.tool_call_id

        return data

    @staticmethod
    def _deserialize_message(data: dict) -> BaseMessage:
        """Deserialize JSON data back to a LangChain message."""
        msg_type = data.get("type", "AIMessage")
        content = data.get("content", "")

        type_map = {
            "HumanMessage": HumanMessage,
            "AIMessage": AIMessage,
            "SystemMessage": SystemMessage,
            "ToolMessage": ToolMessage,
        }

        msg_class = type_map.get(msg_type, AIMessage)

        if msg_type == "ToolMessage":
            return ToolMessage(
                content=content,
                tool_call_id=data.get("tool_call_id", ""),
            )

        return msg_class(content=content)
