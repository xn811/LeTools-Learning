from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Outcome:
    kind: str
    reason: str = ""

    @property
    def terminated(self) -> bool:
        return self.kind in ("success", "failure")

    @property
    def truncated(self) -> bool:
        return self.kind == "timeout"


class TaskBackend:
    """Translate backend-specific signals into episode-scoped events."""

    def __init__(self, timeout: int):
        import rospy
        from std_msgs.msg import Bool

        self.ros = rospy
        self.timeout = timeout
        self.condition = threading.Condition()
        self.ready = False
        self.paused = False
        self.started = False
        self.episode_id = None
        self.result = None
        self.stopped = False
        self.subscribers = [
            rospy.Subscriber("/kuavo/pause_state", Bool, self._pause, queue_size=1),
            rospy.Subscriber("/kuavo/stop_state", Bool, self._stop, queue_size=1),
        ]

    def _pause(self, message):
        with self.condition:
            self.paused = bool(message.data)
            self.condition.notify_all()

    def _stop(self, message):
        if message.data:
            with self.condition:
                self.stopped = True
                self.condition.notify_all()

    def prepare(self, episode_id: str) -> Outcome | None:
        with self.condition:
            self.episode_id = episode_id
            self.ready = False
            self.started = False
            self.result = None
        self.request_ready(episode_id)
        deadline = time.monotonic() + self.timeout
        with self.condition:
            while not self.ready or self.paused:
                if outcome := self._outcome():
                    return outcome
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return Outcome("abort", "episode ready timeout")
                self.condition.wait(min(remaining, 0.1))
            return self._outcome()

    def start(self) -> None:
        with self.condition:
            self.started = True

    def finish(self) -> None:
        with self.condition:
            self.started = False
            self.episode_id = None

    def _outcome(self) -> Outcome | None:
        if self.stopped or self.ros.is_shutdown():
            return Outcome("abort", "stop or ROS shutdown")
        return self.result

    def poll(self, deadline: float | None = None) -> Outcome | None:
        with self.condition:
            while True:
                if outcome := self._outcome():
                    return outcome
                wait = 0.1
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return Outcome("timeout", "episode time limit")
                    wait = min(wait, remaining)
                if not self.paused:
                    return None
                self.condition.wait(wait)

    def close(self) -> None:
        for subscriber in self.subscribers:
            subscriber.unregister()


class SimBackend(TaskBackend):
    def __init__(self, timeout: int):
        from std_msgs.msg import Bool
        from std_srvs.srv import Trigger

        super().__init__(timeout)
        self.service_type = Trigger
        self.init_service = self.ros.Service("/simulator/init", Trigger, self._ready)
        self.subscribers.append(
            self.ros.Subscriber("/simulator/success", Bool, self._success, queue_size=1)
        )

    def _ready(self, _request):
        from std_srvs.srv import TriggerResponse

        with self.condition:
            if self.episode_id is not None and not self.started:
                self.ready = True
                self.condition.notify_all()
        return TriggerResponse(success=True)

    def _success(self, message):
        with self.condition:
            if self.started and message.data and self.result is None:
                self.result = Outcome("success", "/simulator/success")
                self.condition.notify_all()

    def _call(self, name: str) -> None:
        self.ros.wait_for_service(name, timeout=self.timeout)
        reply = self.ros.ServiceProxy(name, self.service_type)()
        if not reply.success:
            raise RuntimeError(f"{name} rejected the request: {reply.message}")

    def request_ready(self, _episode_id: str) -> None:
        self._call("/simulator/reset")

    def start(self) -> None:
        super().start()
        self._call("/simulator/start")

    def close(self) -> None:
        self.init_service.shutdown()
        super().close()


class RealBackend(TaskBackend):
    """Request an episode and accept tagged events from an operator or task node."""

    def __init__(self, timeout: int, episode_topic: str, event_topic: str):
        from std_msgs.msg import String

        super().__init__(timeout)
        self.request = self.ros.Publisher(
            episode_topic, String, queue_size=1, latch=True
        )
        self.subscribers.append(
            self.ros.Subscriber(event_topic, String, self._event, queue_size=10)
        )

    def _event(self, message):
        try:
            event = json.loads(message.data)
            episode_id, kind = event["episode_id"], event["event"]
        except (ValueError, KeyError, TypeError):
            self.ros.logwarn("Invalid post_train task event")
            return
        with self.condition:
            if self.episode_id is None or episode_id != self.episode_id:
                return
            if kind == "ready" and not self.started:
                self.ready = True
            elif kind == "abort" or (
                self.started and self.result is None and kind in ("success", "failure")
            ):
                self.result = Outcome(kind, str(event.get("reason", "task signal")))
            self.condition.notify_all()

    def request_ready(self, episode_id: str) -> None:
        self.request.publish(
            json.dumps({"episode_id": episode_id, "event": "reset_requested"})
        )

    def start(self) -> None:
        super().start()
        self.request.publish(
            json.dumps({"episode_id": self.episode_id, "event": "started"})
        )

    def finish(self) -> None:
        self.request.publish(
            json.dumps({"episode_id": self.episode_id, "event": "finished"})
        )
        super().finish()

    def close(self) -> None:
        self.request.unregister()
        super().close()
