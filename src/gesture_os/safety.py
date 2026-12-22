"""Safety guardrails, permission tiers, rate limiting, and emergency stop."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, Optional, Set

from src.gesture_os.drag_controller import DragController
from src.gesture_os.os_core import GestureOSDispatcher

logger = logging.getLogger(__name__)


class PermissionTier(str, Enum):
    """Risk classification for Gesture OS operations."""

    SAFE = "safe"              # Cursor, scroll, media
    ELEVATED = "elevated"      # Keyboard, window management
    RESTRICTED = "restricted"  # App launch, destructive/system actions


class SafetyViolationError(Exception):
    """Raised when an action is blocked by safety or permission policy."""


@dataclass(frozen=True)
class SafetyConfig:
    """Global safety limits for Gesture OS."""

    max_actions_per_second: int = 15
    min_gesture_confidence: float = 0.65
    require_confirmation_for_restricted: bool = True


class SafetyGuard:
    """Enforces permissions, rate limits, confirmations, and emergency stop."""

    def __init__(
        self,
        dispatcher: GestureOSDispatcher,
        config: Optional[SafetyConfig] = None,
        drag_controller: Optional[DragController] = None,
    ) -> None:
        self.dispatcher = dispatcher
        self.config = config or SafetyConfig()
        self.drag_controller = drag_controller

        self._permitted_tiers: Set[PermissionTier] = {
            PermissionTier.SAFE,
            PermissionTier.ELEVATED,
        }
        self._action_tiers: Dict[str, PermissionTier] = {}
        self._pending_confirmations: Set[str] = set()
        self._confirmed_actions: Set[str] = set()
        self._recent_timestamps: Deque[float] = deque()

        if drag_controller is not None:
            self.dispatcher.register_emergency_listener(drag_controller.force_release)

    def master_enable(self) -> None:
        """Enable Gesture OS via master switch."""
        self.dispatcher.enable()

    def master_disable(self) -> None:
        """Disable Gesture OS and release any active drag."""
        if self.drag_controller is not None:
            self.drag_controller.force_release("master_disable")
        self.dispatcher.disable()

    def trigger_emergency_stop(self, reason: str = "User emergency stop") -> None:
        """Immediately halt Gesture OS and release any held inputs."""
        self.dispatcher.emergency_stop(reason)

    def set_action_tier(self, action_name: str, tier: PermissionTier) -> None:
        """Assign a permission tier to a registered action."""
        self._action_tiers[action_name] = tier

    def grant_tier(self, tier: PermissionTier) -> None:
        self._permitted_tiers.add(tier)

    def revoke_tier(self, tier: PermissionTier) -> None:
        self._permitted_tiers.discard(tier)

    def confirm_action(self, action_name: str) -> None:
        """Explicitly authorize a one-off restricted action."""
        self._confirmed_actions.add(action_name)
        self._pending_confirmations.discard(action_name)

    def authorize_and_record(
        self,
        action_name: str,
        confidence: float,
        timestamp: float,
    ) -> Tuple_bool_str if False else tuple[bool, str]:
        """Validate permissions, confidence, confirmation, and rate limit."""
        if confidence < self.config.min_gesture_confidence:
            return False, f"Confidence {confidence:.2f} below safety minimum."

        tier = self._action_tiers.get(action_name, PermissionTier.SAFE)
        if tier not in self._permitted_tiers:
            return False, f"Permission tier '{tier.value}' is not granted."

        if (
            tier == PermissionTier.RESTRICTED
            and self.config.require_confirmation_for_restricted
        ):
            if action_name not in self._confirmed_actions:
                self._pending_confirmations.add(action_name)
                return False, f"Action '{action_name}' requires explicit confirmation."
            self._confirmed_actions.discard(action_name)

        # Sliding 1-second rate limiter
        while (
            self._recent_timestamps
            and (timestamp - self._recent_timestamps[0]) > 1.0
        ):
            self._recent_timestamps.popleft()

        if len(self._recent_timestamps) >= self.config.max_actions_per_second:
            return False, "Rate limit exceeded."

        self._recent_timestamps.append(timestamp)
        return True, "authorized"

    @staticmethod
    def validate_no_code_execution(label: str) -> None:
        """Ensure gesture labels never contain shell or code-execution payloads."""
        forbidden = (";", "&&", "||", "$(", "`", "eval(", "exec(", "__import__")
        if any(tok in label for tok in forbidden):
            raise SafetyViolationError(
                f"Rejected unsafe gesture label containing forbidden tokens: '{label}'"
            )
