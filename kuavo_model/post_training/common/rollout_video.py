"""Bounded, nonblocking RGB capture; CPU encoding never runs in the control loop."""

from __future__ import annotations

import json
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time

import numpy as np


def ffmpeg_executable():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        raise RuntimeError("Rollout videos need ffmpeg or the existing imageio-ffmpeg backend") from error


class FFmpegSink:
    def __init__(self, path, shape, fps, executable):
        self.path = Path(path)
        self.pending = self.path.with_suffix(".partial.mp4")
        self.frames = 0
        self.shape = shape
        self.log = self.path.with_suffix(".ffmpeg.log").open("wb")
        height, width, _ = shape
        command = [executable, "-v", "error", "-nostdin", "-y", "-f", "rawvideo",
                   "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
                   "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                   "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p",
                   "-threads", "1", "-movflags", "+faststart", str(self.pending)]
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                            stdout=subprocess.DEVNULL, stderr=self.log)
        except BaseException:
            self.log.close()
            raise

    def append(self, frame):
        if frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError("Video frame shape/dtype changed during an episode")
        self.process.stdin.write(frame.tobytes())
        self.frames += 1

    def abort(self):
        if self.process.poll() is None:
            try:
                self.process.kill()
            except ProcessLookupError:
                pass

    def close(self):
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                code = self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.abort()
                self.process.wait(timeout=2)
                raise RuntimeError("ffmpeg did not finish within its deadline") from None
            if code != 0 or self.frames == 0 or not self.pending.is_file() or self.pending.stat().st_size == 0:
                raise RuntimeError(f"ffmpeg failed ({code}); inspect {self.log.name}")
            self.pending.replace(self.path)
        finally:
            try:
                if self.process.poll() is None:
                    self.abort()
                    self.process.wait(timeout=2)
            finally:
                self.log.close()


class EpisodeVideoRecorder:
    def __init__(self, directory, image_keys, fps, *, sink_factory=None, capacity=16):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.keys = tuple(image_keys)
        names = [key.rsplit(".", 1)[-1] for key in self.keys]
        if not self.keys or len(set(names)) != len(names) or any(
                not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for c in name)
                for name in names):
            raise ValueError("Video camera keys must have unique simple suffixes")
        self.paths = {key: self.directory / f"{name}.mp4" for key, name in zip(self.keys, names)}
        self.fps = fps
        if sink_factory is None:
            executable = ffmpeg_executable()
            def sink_factory(path, shape, rate):
                return FFmpegSink(path, shape, rate, executable)
        self.sink_factory = sink_factory
        self.queue = queue.Queue(maxsize=capacity)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.sinks = {}
        self.aborting = False
        self.errors = []
        self.captured = self.dropped = self.written = 0
        self.last_step = -1
        self.started = time.monotonic()
        self.closed = False
        self.report = None
        self.thread = threading.Thread(target=self._encode, name="rollout-video", daemon=True)
        self.thread.start()

    def capture(self, observation, physical_step):
        if self.closed:
            return
        self.captured += 1
        self.last_step = physical_step
        if self.errors or self.queue.full():
            self.dropped += 1
            return
        try:
            frames = {}
            for key in self.keys:
                value = np.asarray(observation[key])
                if value.dtype != np.uint8 or value.ndim != 3 or value.shape[0] != 3:
                    raise ValueError(f"Expected unnormalized uint8 CHW RGB: {key}")
                frames[key] = np.array(value.transpose(1, 2, 0), copy=True, order="C")
            self.queue.put_nowait((physical_step, time.monotonic() - self.started, frames))
        except queue.Full:
            self.dropped += 1
        except Exception as error:
            self.errors.append(repr(error))
            self.dropped += 1

    def _encode(self):
        try:
            with (self.directory / "frames.jsonl").open("w", encoding="utf-8") as timing:
                while not self.stop.is_set() or not self.queue.empty():
                    if self.aborting:
                        break
                    try:
                        step, elapsed, frames = self.queue.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    for key in self.keys:
                        with self.lock:
                            if self.aborting:
                                return
                            if key not in self.sinks:
                                self.sinks[key] = self.sink_factory(self.paths[key], frames[key].shape, self.fps)
                            sink = self.sinks[key]
                        sink.append(frames[key])
                    self.written += 1
                    timing.write(json.dumps({"physical_step": step, "elapsed_seconds": elapsed}) + "\n")
        except Exception as error:
            self.errors.append(repr(error))
        finally:
            for sink in self.sinks.values():
                try:
                    sink.close()
                except Exception as error:
                    self.errors.append(repr(error))

    def close(self, *, timeout=15.0, **metadata):
        if self.report is not None:
            return self.report
        self.closed = True
        self.stop.set()
        self.thread.join(timeout)
        if self.thread.is_alive():
            self.errors.append("Video encoder exceeded close deadline; recording is incomplete")
            with self.lock:
                self.aborting = True
                for sink in self.sinks.values():
                    sink.abort()
            self.thread.join(7)
        complete = (not self.errors and self.captured > 0 and not self.dropped
                    and self.written == self.captured and not self.thread.is_alive()
                    and all(path.is_file() for path in self.paths.values()))
        self.report = {
            **metadata, "complete": complete, "directory": str(self.directory),
            "fps": self.fps, "captured_frames": self.captured, "encoded_frames": self.written,
            "dropped_frames": self.dropped, "physical_steps_observed": max(0, self.last_step),
            "errors": list(self.errors), "cameras": {key: str(path) for key, path in self.paths.items()},
            "timing": "initial frame plus one observation per completed control step; CFR mp4, actual times in frames.jsonl",
        }
        (self.directory / "video.json").write_text(json.dumps(self.report, indent=2) + "\n", encoding="utf-8")
        return self.report
