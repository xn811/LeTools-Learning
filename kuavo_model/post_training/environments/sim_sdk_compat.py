"""Process-local workaround for the simulation SDK 1.2.2 tuple fallback bug.

No installed SDK files are edited. Only the registered simulation bridge calls
this installer. Inspect the installed implementation before replacing a method.
"""

from __future__ import annotations

from functools import wraps
from importlib import import_module, metadata
import inspect
import logging


KNOWN_TUPLE_FALLBACK = "self._gait_time_names[0].name"


def gait_at_time(entries, current_time):
    # SDK ROS callbacks may append to the deque while another callback reads it.
    entries = tuple(entries)
    if not entries:
        return "No_Gait"
    for start_time, name in reversed(entries):
        if current_time >= start_time:
            return name
    # SDK add() stores (start_time, name), not objects exposing a .name field.
    return entries[0][1]


def patch_known_gait_manager(manager_type, original_source):
    original = manager_type.get_gait
    if getattr(original, "_post_training_tuple_fallback_fix", False):
        return False
    if KNOWN_TUPLE_FALLBACK not in original_source:
        return False

    @wraps(original)
    def get_gait(self, current_time):
        return gait_at_time(self._gait_time_names, current_time)

    get_gait._post_training_tuple_fallback_fix = True
    manager_type.get_gait = get_gait
    return True


def install_simulation_sdk_compatibility():
    version = metadata.version("kuavo_humanoid_sdk")
    info = {"sdk_version": version, "applied": False}
    if version != "1.2.2":
        return {**info, "reason": "workaround is restricted to simulation SDK 1.2.2"}
    module = import_module("kuavo_humanoid_sdk.kuavo.core.ros.state")
    manager_type = getattr(module, "GaitManager", None)
    if manager_type is None:
        raise RuntimeError("SDK 1.2.2 GaitManager was not found; inspect the installed SDK before adapting it")
    if getattr(manager_type.get_gait, "_post_training_tuple_fallback_fix", False):
        return {**info, "active": True, "reason": "already patched in this process"}
    source = inspect.getsource(manager_type.get_gait)
    info["source"] = inspect.getsourcefile(manager_type)
    info["applied"] = patch_known_gait_manager(manager_type, source)
    info["active"] = info["applied"]
    info["reason"] = "known tuple fallback corrected" if info["applied"] else "known faulty expression absent"
    if info["applied"]:
        logging.getLogger("post_training").warning("Simulation SDK compatibility: %s", info)
    return info
