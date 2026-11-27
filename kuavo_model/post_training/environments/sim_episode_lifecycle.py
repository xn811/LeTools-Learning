"""New task1 simulator-generation handshake, adapted from the flywheel collector."""

from __future__ import annotations

from contextlib import contextmanager
import signal
import threading
import time

from .sim_faults import SimulationFault
from ..tasks.registry import require_simulation


@contextmanager
def bounded_operation(seconds):
    """Reject overruns even when logging/SDK code catches the alarm exception.

    SIGALRM is a Python-level interruption, not a hard deadline for arbitrary
    native code. The monotonic check rejects late returns from such calls too.
    """
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("ROS training lifecycle operations must run in the main thread")
    if signal.getitimer(signal.ITIMER_REAL)[0] > 0:
        raise RuntimeError("Cannot replace an existing process alarm")
    previous = signal.getsignal(signal.SIGALRM)
    deadline = time.monotonic() + seconds
    expired = False

    def timeout(_signum, _frame):
        nonlocal expired
        expired = True
        raise TimeoutError(f"ROS operation exceeded {seconds:g}s")

    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    # logging.StreamHandler.emit catches Exception, including TimeoutError.
    # A swallowed alarm must not turn an invalid ROS transition into normal
    # training data. An unrelated operation exception still propagates above.
    if expired or time.monotonic() >= deadline:
        raise TimeoutError(f"ROS operation exceeded {seconds:g}s (operation returned after its deadline)")


class EpisodeLifecycle:
    """Simulation-only generation/start/reset handshake; no hardware lifecycle."""

    def __init__(self, settings):
        require_simulation(settings, "EpisodeLifecycle")
        import rospy
        import rosservice
        from std_msgs.msg import Bool
        from std_srvs.srv import Trigger

        self.rospy, self.rosservice = rospy, rosservice
        self.Trigger = Trigger
        self.settings = settings
        self.lock = threading.Lock()
        self.previous_uri = None
        self.accepted_uri = None
        self.generation_uri = None
        self.pending_reset = False
        self.running = False
        self.success_event = threading.Event()
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.success_subscriber = None
        if self.service_uri(settings["init_service"]):
            raise RuntimeError(f"{settings['init_service']} is already owned by another evaluator/collector")
        self.init_service = rospy.Service(settings["init_service"], Trigger, self._on_init)
        self.subscribers = [
            rospy.Subscriber(settings["stop_topic"], Bool,
                             lambda msg: self.stop_event.set() if msg.data else None),
            rospy.Subscriber(settings["pause_topic"], Bool, self._on_pause),
        ]

    def service_uri(self, name):
        try:
            return self.rosservice.get_service_uri(name)
        except Exception:
            return None

    def _on_pause(self, message):
        if message.data:
            self.pause_event.set()
        else:
            self.pause_event.clear()

    def check_stop(self):
        if self.rospy.is_shutdown() or self.stop_event.is_set():
            raise InterruptedError(f"ROS shutdown or {self.settings['stop_topic']}")
        if self.pause_event.is_set():
            # Waiting would add wall time to a still-running task. Abort and
            # discard the active rollout instead of inventing a task failure.
            raise InterruptedError("Paused episode is invalid for on-policy training")

    def _on_init(self, request):
        from std_srvs.srv import TriggerResponse

        caller = (getattr(request, "_connection_header", None) or {}).get("callerid")
        uri = self.service_uri(self.settings["reset_service"])
        with self.lock:
            valid = (self.pending_reset and caller == self.settings["expected_simulator_node"]
                     and uri is not None and uri != self.previous_uri)
            if valid:
                self.accepted_uri = uri
        return TriggerResponse(success=bool(valid),
                               message="new generation accepted" if valid else "stale/unexpected simulator init")

    def request_reset(self, respect_stop=True):
        if respect_stop:
            self.check_stop()
        self.detach_success()
        timeout = self.settings["operation_timeout_seconds"]
        self.rospy.wait_for_service(self.settings["reset_service"], timeout=timeout)
        uri = self.service_uri(self.settings["reset_service"])
        if not uri:
            raise RuntimeError("Cannot identify the task1 reset service")
        if self.generation_uri is not None and uri != self.generation_uri:
            raise RuntimeError("Simulator generation changed unexpectedly; refusing to reset another owner")
        with self.lock:
            self.previous_uri, self.accepted_uri = uri, None
            self.pending_reset = True
        with bounded_operation(timeout):
            response = self.rospy.ServiceProxy(self.settings["reset_service"], self.Trigger)()
        if not response.success:
            raise RuntimeError(f"Simulator reset failed: {response.message}")
        self.generation_uri = None

    def await_generation(self):
        if not self.pending_reset:
            self.request_reset()
        deadline = time.monotonic() + self.settings["init_timeout_seconds"]
        while time.monotonic() < deadline:
            self.check_stop()
            with self.lock:
                accepted = self.accepted_uri
            if accepted and self.service_uri(self.settings["reset_service"]) == accepted:
                with self.lock:
                    self.pending_reset = False
                self.generation_uri = accepted
                return accepted
            time.sleep(0.05)
        raise TimeoutError("No fresh task1 init after reset; keep the external task1 launcher running")

    def assert_generation(self):
        self.check_stop()
        if not self.generation_uri or self.service_uri(self.settings["reset_service"]) != self.generation_uri:
            raise SimulationFault("Task1 simulator service generation disappeared or changed", "generation_changed")

    def attach_success(self):
        from std_msgs.msg import Bool

        self.success_event.clear()
        self.success_subscriber = self.rospy.Subscriber(
            self.settings["success_topic"], Bool, self._on_success, queue_size=10
        )

    def _on_success(self, message):
        if (message.data and self.running and self.generation_uri
                and self.service_uri(self.settings["reset_service"]) == self.generation_uri):
            self.success_event.set()

    def start(self):
        self.assert_generation()
        self.attach_success()
        self.rospy.wait_for_service(self.settings["start_service"], timeout=self.settings["operation_timeout_seconds"])
        self.running = True
        try:
            with bounded_operation(self.settings["operation_timeout_seconds"]):
                response = self.rospy.ServiceProxy(self.settings["start_service"], self.Trigger)()
            if not response.success:
                raise RuntimeError(f"Simulator start failed: {response.message}")
        except BaseException:
            self.detach_success()
            raise

    def detach_success(self):
        self.running = False
        if self.success_subscriber is not None:
            self.success_subscriber.unregister()
            self.success_subscriber = None

    def close(self):
        self.detach_success()
        for subscriber in self.subscribers:
            subscriber.unregister()
        self.init_service.shutdown()
