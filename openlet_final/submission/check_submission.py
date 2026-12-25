#!/usr/bin/env python3
"""Check an OpenLET submission on a Linux machine with Docker and NVIDIA GPU."""
import argparse
import os
import pty
import re
import select
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path


def run(*args, **kwargs):
    return subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kwargs)


def check_zip(archive, destination):
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        names = [item.filename for item in entries]
        if (len(entries) != 2 or any(item.is_dir() or '/' in item.filename or '\\' in item.filename for item in entries)
                or len(set(names)) != 2 or 'run_with_gpu.sh' not in names):
            raise ValueError('ZIP 根目录必须只有一个 .tar 文件和 run_with_gpu.sh')
        tar = next((name for name in names if name.endswith('.tar')), None)
        if not tar:
            raise ValueError('未找到 .tar 镜像文件')
        z.extractall(destination)  # Reading all bytes verifies the ZIP CRC.
        return tar


def docker(*args, **kwargs):
    result = run('docker', *args, **kwargs)
    if result.returncode:
        raise RuntimeError(result.stdout.strip() or 'docker 命令失败')
    return result.stdout


def container_ids():
    return set(docker('ps', '-aq', '--no-trunc').split())


def eval_check(container):
    # Keep stdin open while eval.py runs its interactive controller.
    # Bash loads the image's BASH_ENV (ROS and Python environment).
    proc = subprocess.Popen(['docker', 'exec', '-i', container,
                             'bash', '-c', 'python kuavo_deploy/eval.py'],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True)
    output = bytearray()
    try:
        proc.stdin.write(b'3\n')
        proc.stdin.flush()
        deadline = time.monotonic() + 20
        launched_at = None
        while time.monotonic() < deadline:
            ready, _, _ = select.select([proc.stdout], [], [], 0.2)
            if ready:
                chunk = os.read(proc.stdout.fileno(), 65536)
                if chunk:
                    output.extend(chunk)
            text = output.decode('utf-8', errors='replace')
            if re.search(r'Traceback \(most recent call last\)|\b\w*(?:Error|Exception)\b|\b(?:FATAL|failed)\b|报错|错误|异常|失败', text, re.I):
                raise RuntimeError('评测入口输出错误：\n' + text[-4000:])
            if '任务已启动' in text and launched_at is None:
                launched_at = time.monotonic()
            if proc.poll() is not None:
                raise RuntimeError('评测入口提前退出：\n' + text[-4000:])
            if launched_at is not None and time.monotonic() - launched_at >= 5:
                break
        else:
            raise RuntimeError('未在 20 秒内看到自动评测任务启动：\n' + output.decode('utf-8', errors='replace')[-4000:])
        print('通过：评测入口选择 3 后启动，观察 5 秒未输出错误')
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description='检查 OpenLET 提交 ZIP（需 Linux、Docker 和 NVIDIA GPU）')
    parser.add_argument('zip', type=Path, help='选手提交的 ZIP 文件')
    args = parser.parse_args()
    before = set()
    started = None
    events = None
    created = set()
    try:
        with tempfile.TemporaryDirectory(prefix='openlet-check-') as tmp:
            tar = check_zip(args.zip.resolve(), tmp)
            print('通过：ZIP 完整，根目录包含两个要求的文件', flush=True)
            script = Path(tmp, 'run_with_gpu.sh')
            syntax = run('bash', '-n', str(script))
            if syntax.returncode:
                raise RuntimeError('启动脚本语法错误：\n' + syntax.stdout)
            print('通过：启动脚本 Bash 语法', flush=True)
            before = container_ids()
            loaded = docker('load', '-i', str(Path(tmp, tar)))
            refs = re.findall(r'^Loaded image(?: ID)?:\s*(.+)$', loaded, re.M)
            if not refs:
                raise RuntimeError('镜像已加载但无法识别镜像名称或 ID：\n' + loaded)
            image_ids = {docker('image', 'inspect', '--format', '{{.Id}}', ref.strip()).strip() for ref in refs}
            print('通过：TAR 镜像可以加载', flush=True)
            # The submitted launcher may remain attached to an interactive container.
            with tempfile.TemporaryFile() as launcher_log, tempfile.TemporaryFile(mode='w+') as event_log:
                events = subprocess.Popen(['docker', 'events', '--filter', 'type=image', '--filter', 'event=load', '--format', '{{.Actor.ID}}'], stdout=event_log, stderr=subprocess.DEVNULL, start_new_session=True)
                time.sleep(0.5)
                master, slave = pty.openpty()
                try:
                    started = subprocess.Popen(['bash', str(script)], cwd=tmp, stdin=slave,
                                               stdout=slave, stderr=slave, start_new_session=True)
                finally:
                    os.close(slave)
                deadline = time.monotonic() + 600
                candidates = []
                loaded_by_script = set()
                while time.monotonic() < deadline:
                    if select.select([master], [], [], 0)[0]:
                        try:
                            launcher_log.write(os.read(master, 65536))
                        except OSError:
                            pass
                    new_ids = container_ids() - before
                    candidates = []
                    for cid in new_ids:
                        info = docker('inspect', '--format', '{{.State.Running}} {{.Image}}', cid).split()
                        if len(info) == 2 and info[0] == 'true' and info[1] in image_ids:
                            candidates.append(cid)
                    if candidates:
                        created.update(candidates)
                        event_log.flush()
                        event_log.seek(0)
                        loaded_by_script = set(event_log.read().splitlines())
                        if loaded_by_script & image_ids:
                            break
                    if started.poll() is not None and started.returncode != 0:
                        break
                    time.sleep(0.5)
                if len(candidates) != 1 or not loaded_by_script.intersection(image_ids):
                    launcher_log.seek(0)
                    log = launcher_log.read().decode('utf-8', errors='replace')
                    raise RuntimeError('启动脚本未启动唯一的提交镜像容器：\n' + log[-4000:])
                container = candidates[0]
                env = docker('inspect', '--format', '{{range .Config.Env}}{{println .}}{{end}}', container).splitlines()
                if 'ROS_MASTER_URI=http://127.0.0.1:11311' not in env or 'ROS_IP=127.0.0.1' not in env:
                    raise RuntimeError('容器的 ROS_MASTER_URI 或 ROS_IP 不符合要求')
                print('通过：启动脚本启动了提交镜像，容器 ROS 环境变量正确', flush=True)
                try:
                    eval_check(container)
                finally:
                    os.close(master)
        return 0
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, subprocess.SubprocessError) as exc:
        print(f'未通过：{exc}', file=sys.stderr)
        return 1
    finally:
        if started and started.poll() is None:
            os.killpg(started.pid, signal.SIGTERM)
            try:
                started.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(started.pid, signal.SIGKILL)
                started.wait()
        if events and events.poll() is None:
            events.terminate()
            events.wait(timeout=3)
        if created:
            result = run('docker', 'rm', '-f', *created)
            if result.returncode:
                print('提示：无法自动清理检测容器，请手动检查。', file=sys.stderr)


if __name__ == '__main__':
    sys.exit(main())
