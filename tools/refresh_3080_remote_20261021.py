"""Deploy and monitor independent FAD CPU stages on the user-supplied 3080 host.

The password is entered interactively and never written to disk. This tool only
creates or reads C:\\Users\\zh\\project\\FAD_REFRESH_20261021_3080.
"""

from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import json
import posixpath
import stat
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
import paramiko  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
HOST = "172.18.138.131"
USER = "ZH"
REMOTE_SFTP = "/C:/Users/zh/project/FAD_REFRESH_20261021_3080"
REMOTE_WIN = r"C:\Users\zh\project\FAD_REFRESH_20261021_3080"
PYTHON = r"D:\anaconda\envs\fad\python.exe"
EXTRA = "configs/experiments/refresh_3080_20261021/selection_serial.json"
STAGES = {
    "selection": ("refresh20261021_selection", "configs/experiments/refresh_20261021/selection.json"),
    "dock": ("refresh20261021_dock", "configs/experiments/refresh_20261021/dock.json"),
    "selection_serial": ("refresh20261021_selection_3080_serial", EXTRA),
}
FILES = [
    "scripts/run_experiment.py",
    "scripts/reproduction/refresh_benchmark_20261021.py",
    "scripts/reproduction/refresh_features_20261021.py",
    "scripts/reproduction/refresh_dock_20261021.py",
    "configs/experiments/refresh_20261021/selection.json",
    "configs/experiments/refresh_20261021/dock.json",
    "data/registry.csv",
    "data/active_dataset.json",
    "data/latest_20261021/dataset.csv",
    "data/features/refresh_20261021/nupack.csv",
    "tools/refresh_3080_stage_20261021.py",
]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def connect() -> paramiko.SSHClient:
    client = paramiko.SSHClient()
    client.load_host_keys(str(Path.home() / ".ssh" / "known_hosts"))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password = getpass.getpass("3080 SSH password: ")
    client.connect(HOST, port=22, username=USER, password=password,
                   look_for_keys=False, allow_agent=False, timeout=15,
                   auth_timeout=15)
    return client


def exists(sftp: paramiko.SFTPClient, path: str) -> bool:
    try:
        sftp.stat(path)
    except OSError:
        return False
    return True


def mkdirs(sftp: paramiko.SFTPClient, path: str) -> None:
    current = ""
    for component in path.strip("/").split("/"):
        current += "/" + component
        if not exists(sftp, current):
            sftp.mkdir(current)


def deploy(client: paramiko.SSHClient) -> dict:
    old = json.loads((ROOT / "reports/dataset_refresh_20261021/deployed_source_manifest.json").read_text())
    manifest = {}
    sources = {}
    for relative in FILES:
        # The registry gained archival metadata after the 5090 deployment.
        # Transfer its verified frozen snapshot; the active dataset row is identical.
        path = (ROOT / "evidence/refresh_20261021/3080/frozen_inputs/registry.csv"
                if relative == "data/registry.csv" else ROOT / relative)
        if not path.is_file():
            raise FileNotFoundError(path)
        hash_value = digest(path)
        if relative in old and old[relative] != hash_value:
            raise ValueError(f"Frozen 5090 source differs locally: {relative}")
        manifest[relative] = hash_value
        sources[relative] = path
    if manifest["data/features/refresh_20261021/nupack.csv"] != "effdf15add053b1731cd7033a88bde1e4d03c37f3fdcf4fc236850a02a42f3f5":
        raise ValueError("5090 NUPACK feature hash differs")
    sftp = client.open_sftp()
    try:
        if exists(sftp, REMOTE_SFTP):
            raise FileExistsError(f"Isolated 3080 root already exists: {REMOTE_WIN}")
        mkdirs(sftp, REMOTE_SFTP)
        for relative in FILES:
            remote = posixpath.join(REMOTE_SFTP, relative)
            mkdirs(sftp, posixpath.dirname(remote))
            sftp.put(str(sources[relative]), remote + ".part")
            sftp.rename(remote + ".part", remote)
        record = {"host": HOST, "root": REMOTE_WIN, "origin": "5090 frozen refresh inputs",
                  "files": manifest}
        payload = json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8")
        with sftp.open(REMOTE_SFTP + "/deployed_input_manifest.json", "wb") as stream:
            stream.write(payload)
    finally:
        sftp.close()
    result = invoke(client, "verify")
    return {"deployed_files": len(manifest), "verification": result}


def invoke(client: paramiko.SSHClient, *args: str) -> str:
    script = REMOTE_WIN + r"\tools\refresh_3080_stage_20261021.py"
    ps = "& '" + PYTHON + "' '" + script + "' " + " ".join("'" + a + "'" for a in args)
    encoded = base64.b64encode(ps.encode("utf-16le")).decode("ascii")
    _, out, err = client.exec_command("powershell -NoProfile -EncodedCommand " + encoded, timeout=30)
    stdout = out.read().decode("utf-8", errors="replace").strip()
    stderr = err.read().decode("utf-8", errors="replace").strip()
    code = out.channel.recv_exit_status()
    if code != 0:
        raise RuntimeError(f"3080 {args[0]} failed (code {code}): {stderr or stdout[-1200:]}")
    return stdout


def launch_powershell(client: paramiko.SSHClient, stage: str) -> str:
    run_id = {"selection": "refresh20261021_selection", "dock": "refresh20261021_dock"}[stage]
    config = f"configs/experiments/refresh_20261021/{stage}.json"
    run_dir = REMOTE_WIN + "\\runs\\" + run_id
    log_base = REMOTE_WIN + "\\runs\\" + run_id + "_pslauncher"
    ps = (
        f"if (Test-Path '{run_dir}') {{ throw 'Run already exists' }}; "
        "$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; "
        "$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'; "
        f"$p = Start-Process -FilePath '{PYTHON}' "
        f"-ArgumentList @('scripts/run_experiment.py','{config}','--run-id','{run_id}') "
        f"-WorkingDirectory '{REMOTE_WIN}' -WindowStyle Hidden "
        f"-RedirectStandardOutput '{log_base}.out' -RedirectStandardError '{log_base}.err' "
        "-PassThru; $p.Id"
    )
    encoded = base64.b64encode(ps.encode("utf-16le")).decode("ascii")
    _, out, err = client.exec_command("powershell -NoProfile -EncodedCommand " + encoded, timeout=30)
    stdout = out.read().decode("utf-8", errors="replace").strip()
    stderr = err.read().decode("utf-8", errors="replace").strip()
    code = out.channel.recv_exit_status()
    if code != 0:
        raise RuntimeError(f"PowerShell launch failed ({code}): {stderr or stdout[-1000:]}")
    return stdout


def schedule(client: paramiko.SSHClient, stage: str) -> str:
    run_id, config_rel = STAGES[stage]
    task = "FAD_refresh_" + stage + "_20261021"
    config = REMOTE_WIN + "\\" + config_rel.replace("/", "\\")
    runner = REMOTE_WIN + "\\scripts\\run_experiment.py"
    run_dir = REMOTE_WIN + "\\runs\\" + run_id
    arguments = f'"{runner}" "{config}" --run-id {run_id}'
    ps = (
        f"if (Test-Path '{run_dir}') {{ throw 'Run already exists' }}; "
        f"if (Get-ScheduledTask -TaskName '{task}' -ErrorAction SilentlyContinue) "
        "{ throw 'Scheduled task already exists' }; "
        f"$action = New-ScheduledTaskAction -Execute '{PYTHON[:-10]}pythonw.exe' "
        f"-Argument '{arguments}' -WorkingDirectory '{REMOTE_WIN}'; "
        "$principal = New-ScheduledTaskPrincipal "
        "-UserId ([Security.Principal.WindowsIdentity]::GetCurrent().User.Value) "
        "-LogonType S4U -RunLevel Limited; "
        "$trigger = New-ScheduledTaskTrigger -Once -At ((Get-Date).AddMinutes(10)); "
        "$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 7) "
        "-AllowStartIfOnBatteries -DontStopIfGoingOnBatteries; "
        f"Register-ScheduledTask -TaskName '{task}' -Action $action -Principal $principal "
        "-Trigger $trigger -Settings $settings -ErrorAction Stop | Out-Null; "
        f"Start-ScheduledTask -TaskName '{task}' -ErrorAction Stop; "
        f"Get-ScheduledTask -TaskName '{task}' | Select-Object TaskName,State | ConvertTo-Json -Compress"
    )
    encoded = base64.b64encode(ps.encode("utf-16le")).decode("ascii")
    _, out, err = client.exec_command("powershell -NoProfile -EncodedCommand " + encoded, timeout=40)
    stdout = out.read().decode("utf-8", errors="replace").strip()
    stderr = err.read().decode("utf-8", errors="replace").strip()
    code = out.channel.recv_exit_status()
    if code != 0:
        raise RuntimeError(f"Task launch failed ({code}): {stderr or stdout[-1200:]}")
    return stdout


def pull(client: paramiko.SSHClient, stage: str) -> dict:
    run_id = STAGES[stage][0]
    source = REMOTE_SFTP + "/runs/" + run_id
    target = ROOT / "evidence/refresh_20261021/3080/runs" / run_id
    sftp = client.open_sftp()
    count = 0
    try:
        if not (exists(sftp, source + "/DONE") or exists(sftp, source + "/FAILED")):
            raise RuntimeError(f"3080 run has no terminal marker: {run_id}")

        def copy(remote: str, local: Path) -> None:
            nonlocal count
            local.mkdir(parents=True, exist_ok=True)
            for item in sftp.listdir_attr(remote):
                src = remote + "/" + item.filename
                dst = local / item.filename
                if stat.S_ISDIR(item.st_mode):
                    copy(src, dst)
                else:
                    sftp.get(src, str(dst))
                    count += 1

        copy(source, target)
    finally:
        sftp.close()
    return {"run_id": run_id, "files": count, "local": str(target)}


def upload_extra(client: paramiko.SSHClient) -> dict:
    local = ROOT / EXTRA
    remote = REMOTE_SFTP + "/" + EXTRA
    sftp = client.open_sftp()
    try:
        if not exists(sftp, REMOTE_SFTP):
            raise FileNotFoundError(REMOTE_WIN)
        if exists(sftp, remote):
            raise FileExistsError(remote)
        mkdirs(sftp, posixpath.dirname(remote))
        sftp.put(str(local), remote + ".part")
        sftp.rename(remote + ".part", remote)
        with sftp.open(remote, "rb") as stream:
            h = hashlib.sha256(stream.read()).hexdigest()
        if h != digest(local):
            raise ValueError("Uploaded extra config hash mismatch")
    finally:
        sftp.close()
    return {"path": EXTRA, "sha256": h}


def status(client: paramiko.SSHClient) -> list[dict]:
    rows = json.loads(invoke(client, "status"))
    run_id = STAGES["selection_serial"][0]
    folder = REMOTE_SFTP + "/runs/" + run_id
    sftp = client.open_sftp()
    try:
        marker = next((name for name in ("DONE", "FAILED", "PARKED")
                       if exists(sftp, folder + "/" + name)),
                      "RUNNING" if exists(sftp, folder) else "NOT_STARTED")
        metrics = folder + "/metrics.csv"
        if exists(sftp, metrics):
            with sftp.open(metrics, "rb") as stream:
                metric_rows = max(0, sum(1 for _ in stream) - 1)
        else:
            metric_rows = None
        cells = folder + "/checkpoints/cells"
        checkpoint_jsons = (sum(name.endswith(".json") for name in sftp.listdir(cells))
                            if exists(sftp, cells) else 0)
    finally:
        sftp.close()
    rows.append({"stage": "selection_serial", "run_id": run_id,
                 "marker": marker, "metric_rows": metric_rows,
                 "checkpoint_jsons": checkpoint_jsons})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("deploy", "verify", "upload-extra", "launch", "launch-ps", "schedule", "status", "pull"))
    parser.add_argument("stage", nargs="?", choices=tuple(STAGES))
    args = parser.parse_args()
    client = connect()
    try:
        if args.mode == "deploy":
            result = deploy(client)
        elif args.mode == "upload-extra":
            result = upload_extra(client)
        elif args.mode == "pull":
            result = pull(client, args.stage)
        elif args.mode == "launch-ps":
            result = launch_powershell(client, args.stage)
        elif args.mode == "schedule":
            result = schedule(client, args.stage)
        elif args.mode == "status":
            result = status(client)
        else:
            result = invoke(client, args.mode, *([args.stage] if args.stage else []))
        print(json.dumps(result, ensure_ascii=False) if isinstance(result, (dict, list)) else result)
    finally:
        client.close()


if __name__ == "__main__":
    main()
