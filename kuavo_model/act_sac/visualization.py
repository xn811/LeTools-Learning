"""Render three recorded real cameras and synchronized warmup Critic curves."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (1120, 656)
BACKGROUND = "#121922"
TEXT, MUTED = "#eef1f5", "#a4afbd"
COLORS = ("#7092a6", "#987fa6", "#ffd160", "#63dec0")
LABELS = ("Q1", "Q2", "min(Q1, Q2)")
CAMERA_ORIGIN = (16, 105)
LEGEND_Y = 65
CAMERAS = (
    ("head_cam_h", (496, 281), (0, 0)),
    ("wrist_cam_l", (240, 136), (0, 295)),
    ("wrist_cam_r", (240, 136), (256, 295)),
)


def font(size):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def camera_panel(observation):
    panel = Image.new("RGB", (496, 431), BACKGROUND)
    for name, size, (x, y) in CAMERAS:
        rgb = observation["observation.images." + name].transpose(1, 2, 0)
        if rgb.dtype != np.uint8:
            rgb = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        camera = Image.fromarray(rgb)
        camera.thumbnail(size, Image.Resampling.BILINEAR)
        panel.paste(camera, (x + (size[0] - camera.width) // 2, y))
    return panel


class Canvas:
    def __init__(self, trace):
        self.trace = trace
        self.count = len(trace["reward"])
        self.static = Image.new("RGB", SIZE, BACKGROUND)
        self.title, self.small, self.tick = font(22), font(16), font(13)
        draw = ImageDraw.Draw(self.static)
        draw.text((CAMERA_ORIGIN[0], LEGEND_Y), "Head camera", font=self.small, fill=MUTED, anchor="lm")
        for text, pos in (("Left wrist", (16, 542)), ("Right wrist", (272, 542))):
            draw.text(pos, text, font=self.small, fill=MUTED)

        groups = list(trace["critics"].items())

        if self.count < 1:
            raise ValueError("A Critic video needs at least one frame")
        low, high = 0.0, 1.0
        for _, group in groups:
            values = np.asarray(list(group.values()))
            low, high = min(low, float(values.min())), max(high, float(values.max()))
        pad = (high - low) * 0.05
        low, high = low - pad, high + pad
        left, right = 588, 1092

        def x_pos(frame):
            return round(left + frame / self.count * (right - left))

        self.x = [x_pos(i) for i in range(1, self.count + 1)]
        ticks = sorted({round(self.count * i / 5) for i in range(6)})
        labels = 3
        for x, label, color in zip(
            (588, 671, 754, 920)[:labels], LABELS[:labels], COLORS[:labels], strict=True
        ):
            draw.line((x, LEGEND_Y, x + 24, LEGEND_Y), fill=color, width=3)
            draw.text((x + 29, LEGEND_Y), label, font=self.small, fill=TEXT, anchor="lm")
        self.panels = []
        top = CAMERA_ORIGIN[1]
        bounds = [(top, top + 292)] if len(groups) == 1 else [(top, top + 163), (top + 243, top + 406)]
        for (name, group), (top, bottom) in zip(groups, bounds, strict=True):
            draw.text((left, top - 28), name, font=self.small, fill=TEXT)
            draw.rectangle((left, top, right, bottom), fill="#18212d", outline="#495467")

            def y_pos(value):
                return round(bottom - (value - low) / (high - low) * (bottom - top))

            for tick in range(5):
                value = low + (high - low) * tick / 4
                y = y_pos(value)
                draw.line((left, y, right, y), fill="#343f4e")
                draw.text((left - 7, y), f"{value:.3g}", font=self.tick, fill=MUTED, anchor="rm")
            for tick in ticks:
                x = x_pos(tick)
                draw.line((x, top, x, bottom), fill="#343f4e")
                draw.text((x, bottom + 7), str(tick), font=self.tick, fill=MUTED, anchor="mt")
            series = [group["q1"], group["q2"], group["q_min"]]
            lines = []
            for values, color, width in zip(series, COLORS[:labels], (2, 2, 3, 3)[:labels], strict=True):
                points = list(zip(self.x, map(y_pos, values), strict=True))
                if len(points) > 1:
                    draw.line(points, fill=color, width=width)
                lines.append(points)
            self.panels.append((top, bottom, series, lines))

    def frame(self, cameras, i):
        image = self.static.copy()
        image.paste(cameras, CAMERA_ORIGIN)
        draw = ImageDraw.Draw(image)
        reward = self.trace["reward"][i]
        reward_text = "n/a" if reward is None else f"{reward:g}"
        header = (
            f"Frame {i + 1:03d}/{self.count:03d}     "
            f"Elapsed {self.trace['elapsed_s'][i]:.2f}s     Reward {reward_text}     "
            f"{self.trace['outcome'].upper()}"
        )
        draw.text((SIZE[0] // 2, 29), header, font=self.title, fill=TEXT, anchor="mm")
        for top, bottom, series, lines in self.panels:
            x = self.x[i]
            draw.line((x, top, x, bottom), fill=TEXT)
            count = len(series)
            for k, (label, values, line, color) in enumerate(
                zip(LABELS[:count], series, lines, COLORS[:count], strict=True)
            ):
                _, y = line[i]
                r = 4 if k >= 2 else 2
                draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=BACKGROUND)
                positions = (588, 695, 802, 989)
                draw.text((positions[k], bottom + 29), f"{label} {values[i]:.4f}", font=self.tick, fill=color)
        return image


def find_ffmpeg():
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
        except ModuleNotFoundError as exc:
            raise RuntimeError("Video encoding needs ffmpeg or imageio-ffmpeg") from exc
        ffmpeg = get_ffmpeg_exe()
    return ffmpeg


def encode_video(path, panels, trace, ffmpeg):
    canvas = Canvas(trace)
    temporary = path.with_suffix(".partial.mp4")
    with subprocess.Popen(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{SIZE[0]}x{SIZE[1]}",
            "-r",
            str(trace["fps"]),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "2",
            "-movflags",
            "+faststart",
            str(temporary),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as encoder:
        try:
            for index, panel in enumerate(panels):
                encoder.stdin.write(canvas.frame(panel, index).tobytes())
        except BrokenPipeError:
            pass
        _, errors = encoder.communicate()
        if encoder.returncode:
            raise RuntimeError(f"ffmpeg failed for {path.name}: {errors.decode(errors='replace')}")
    temporary.replace(path)
