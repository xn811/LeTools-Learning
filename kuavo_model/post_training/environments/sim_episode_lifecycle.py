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
        self.reset_acknowledged = False
        self.retry_reset_uri = None
        self.last_init_uri = None
        self.last_init_caller = None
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
            self.last_init_uri, self.last_init_caller = uri, caller
            expected = caller == self.settings["expected_simulator_node"] and uri is not None
            valid = self.pending_reset and expected and uri != self.previous_uri
            if valid:
                self.accepted_uri = uri
            elif self.pending_reset and expected and uri == self.previous_uri:
                # Native task startup clears reset_evt before announcing init.
                # An early acknowledged reset can therefore be lost. Re-arm
                # from the main thread only after this exact generation is
                # known to have passed that startup clear; never accept it.
                self.retry_reset_uri = uri
        return TriggerResponse(success=bool(valid),
                               message="new generation accepted" if valid else "stale/unexpected simulator init")

    def _invoke_reset(self, uri, timeout=None):
        with self.lock:
            self.reset_acknowledged = False
        try:
            with bounded_operation(self.settings["operation_timeout_seconds"] if timeout is None else timeout):
                if self.service_uri(self.settings["reset_service"]) != uri:
                    raise SimulationFault("Task1 reset generation changed before reset RPC",
                                          "generation_changed", operation="reset")
                response = self.rospy.ServiceProxy(self.settings["reset_service"], self.Trigger)()
        except TimeoutError as error:
            self.check_stop()
            raise SimulationFault(f"Task1 reset RPC exceeded its deadline: {error}",
                                  "reset_service_unavailable", operation="reset") from error
        # Remote handler errors and negative replies are not assumed transient.
        if not response.success:
            raise RuntimeError(f"Simulator reset failed: {response.message}")
        with self.lock:
            self.reset_acknowledged = True

    def request_reset(self, respect_stop=True):
        if respect_stop:
            self.check_stop()
        self.detach_success()
        timeout = self.settings["operation_timeout_seconds"]
        try:
            self.rospy.wait_for_service(self.settings["reset_service"], timeout=timeout)
        except self.rospy.ROSException as error:
            self.check_stop()
            raise SimulationFault(f"Task1 reset service did not become available: {error}",
                                  "reset_service_unavailable", operation="reset") from error
        uri = self.service_uri(self.settings["reset_service"])
        if not uri:
            raise SimulationFault("Cannot identify the task1 reset service after readiness wait",
                                  "reset_service_unavailable", operation="reset")
        if self.generation_uri is not None and uri != self.generation_uri:
            raise RuntimeError("Simulator generation changed unexpectedly; refusing to reset another owner")
        with self.lock:
            self.previous_uri, self.accepted_uri = uri, None
            self.pending_reset = True
            self.reset_acknowledged = False
            self.retry_reset_uri = None
        self._invoke_reset(uri)
        self.generation_uri = None

    def await_generation(self):
        if not self.pending_reset:
            self.request_reset()
        deadline = time.monotonic() + self.settings["init_timeout_seconds"]
        retried = set()
        retry_error = None
        while time.monotonic() < deadline:
            self.check_stop()
            with self.lock:
                accepted = self.accepted_uri
                retry = self.retry_reset_uri
                acknowledged = self.reset_acknowledged
            current = self.service_uri(self.settings["reset_service"])
            if accepted and current == accepted:
                with self.lock:
                    self.pending_reset = False
                    self.retry_reset_uri = None
                self.generation_uri = accepted
                return accepted
            if acknowledged and retry and retry == current and retry == self.previous_uri and retry not in retried:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                retried.add(retry)
                with self.lock:
                    self.retry_reset_uri = None
                try:
                    self._invoke_reset(retry, timeout=min(self.settings["operation_timeout_seconds"], remaining))
                except SimulationFault as error:
                    if error.code != "generation_changed":
                        raise
                    # The original acknowledged reset is already replacing
                    # this endpoint. Wait for init; never reset its successor.
                except self.rospy.ServiceException as error:
                    # A duplicate reset can lose its reply as the old process
                    # exits. Only a verified fresh init resolves that ambiguity;
                    # otherwise preserve this exact remote error at the deadline.
                    retry_error = error
            time.sleep(0.05)
        if retry_error is not None:
            raise retry_error
        with self.lock:
            progress = {"previous_reset_uri": self.previous_uri, "accepted_reset_uri": self.accepted_uri,
                        "last_init_uri": self.last_init_uri, "last_init_caller": self.last_init_caller,
                        "reset_acknowledged": self.reset_acknowledged, "retried_reset_uris": sorted(retried)}
        progress["current_reset_uri"] = self.service_uri(self.settings["reset_service"])
        raise SimulationFault(f"No fresh task1 init after reset; handshake={progress}",
                              "reset_init_timeout", operation="reset")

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
        with self.lock:
            self.pending_reset = False
            self.reset_acknowledged = False
        for subscriber in self.subscribers:
            subscriber.unregister()
        self.init_service.shutdown()
