"""Interactive real deployment. Only menu item 2 can create an episode."""

import fcntl
import os
import select
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from uuid import uuid4

import yaml

from kuavo_data.posttrain.recording import finalize, read_json
from kuavo_deploy.config_posttrain import buffer_directory, prepare

TASKS = (
    ("go", "插值并回放 startbag 至工作位置"),
    ("run", "从当前位置运行 ACT"),
    ("back_to_gobag_last_frame", "松手，双臂 J1 抬高 10°，插值回到工作位置"),
    ("back_to_gobag_first_frame", "双臂 J1 抬高 10°，回到工作位置，倒放 startbag 并回零"),
)
LABELS = {"1": "success", "2": "failure", "3": "invalid"}


def signal_process(process, sig):
    try:
        process.send_signal(sig)
    except ProcessLookupError:
        pass


def control(process, logfile, episode):
    print("运行中，可输入 p 暂停或恢复，s 停止，l 查看日志，h 查看帮助。")
    stopping = None
    sent = False
    interrupted = False
    end = False

    def request_stop():
        if episode is not None:
            (episode / "stop.request").touch()
        return time.monotonic()

    while process.poll() is None:
        if stopping is not None:
            waited = time.monotonic() - stopping
            if episode is None or (episode / "signals.ready").exists():
                if not sent:
                    signal_process(process, signal.SIGUSR2)
                    sent = True
            if waited >= (40 if episode else 3):
                process.kill()
                process.wait()
                return process.returncode, end
            if waited >= 30 and not interrupted:
                signal_process(process, signal.SIGINT)
                interrupted = True

        try:
            if end:
                time.sleep(0.1)
                continue
            if not select.select([sys.stdin], [], [], 0.1)[0]:
                continue
            line = sys.stdin.readline()
        except KeyboardInterrupt:
            line = "s"
        if not line:
            end = True
            line = "s"
        command = line.strip().lower()
        if command in {"s", "stop"} and stopping is None:
            stopping = request_stop()
            print("已请求停止，等待当前控制步和记录收尾。")
        elif command in {"p", "pause"} and stopping is None:
            if episode is None or (episode / "signals.ready").exists():
                signal_process(process, signal.SIGUSR1)
            else:
                print("部署仍在初始化。")
        elif command in {"l", "log"}:
            with logfile.open(errors="replace") as stream:
                print("".join(deque(stream, maxlen=20)), end="")
        elif command in {"h", "help"}:
            print("p 暂停或恢复，s 停止，l 查看日志，h 查看帮助。")
        elif command and stopping is None:
            print("未知命令。")
    return process.returncode, end


def label_episode(episode, status, input_closed):
    capture = episode / "capture.json"
    if capture.is_file():
        record = read_json(capture)
        print(f"采集停止 {record['stop_reason']}，完成 {record['completed_steps']} 步。")
        if record.get("error"):
            print(record["error"])
    else:
        print("采集进程退出，未正常完成记录。")
    while not input_closed:
        try:
            label = input("人工标注 [1 成功 / 2 失败 / 3 无效，直接回车为无效] > ").strip()
        except (KeyboardInterrupt, EOFError):
            input_closed = True
            break
        if not label or label in LABELS:
            break
        print("请输入 1、2 或 3。")
    outcome = "invalid" if input_closed else LABELS.get(label, "invalid")
    destination = finalize(episode, outcome, status)
    saved = read_json(destination / "episode.json")
    print(f"已保存 {destination}")
    if not saved["trainable"]:
        print("这条记录仅供排查，离线读取器会跳过。")
    return input_closed


def run_child(command, repo, logfile, lock, episode):
    stop_reader = stop_writer = None
    pass_fds = (lock.fileno(),)
    if episode is not None:
        stop_reader, stop_writer = os.pipe()
        command.extend(["--parent-fd", str(stop_reader)])
        pass_fds += (stop_reader,)
    try:
        with logfile.open("w") as stream:
            process = subprocess.Popen(
                command,
                cwd=repo,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=pass_fds,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
        return control(process, logfile, episode)
    finally:
        if stop_reader is not None:
            os.close(stop_reader)
            os.close(stop_writer)


def run(cfg, dry_run=False):
    config = prepare(cfg)
    post = cfg["post_train"]
    root = buffer_directory(post)
    cfg["inference"]["safety"] = config.inference.safety
    print(
        "ACT",
        config.inference.pretrained_path,
        "零噪声",
        post["zero_noise"],
        "记录",
        root if post["record"] else "关闭",
    )
    if dry_run:
        return
    with (Path.home() / ".kuavo_posttrain.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            for index, (_, description) in enumerate(TASKS, 1):
                print(f"{index}. {description}")
            choice = input("5. 退出\n请选择 > ").strip()
            if choice == "5":
                return
            if choice not in {"1", "2", "3", "4"}:
                continue
            task = TASKS[int(choice) - 1][0]
            recording = task == "run" and post["record"]
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                if recording:
                    folder = root / (".pending_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:12])
                    folder.mkdir(parents=True)
                (folder / "post_train.yaml").write_text(
                    yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)
                )
                log = folder / "deployment.log"
                command = [
                    sys.executable,
                    "-B",
                    "-u",
                    "-m",
                    "kuavo_deploy.src.scripts.script_posttrain",
                    "--task",
                    task,
                    "--episode",
                    str(folder.resolve()),
                ]
                print("运行日志", log)
                status, end = run_child(command, Path.cwd(), log, lock, folder)
                if status:
                    with log.open(errors="replace") as stream:
                        print("".join(deque(stream, maxlen=15)))
                if recording:
                    end = label_episode(folder, status, end)
                if end:
                    return
