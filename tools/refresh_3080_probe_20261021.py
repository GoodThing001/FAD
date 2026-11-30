"""Read-only resource probe for the separately supplied Windows GPU server.

The password is entered interactively with terminal echo disabled and is never
stored in this project. The host key must already exist in OpenSSH known_hosts.
"""

from __future__ import annotations

import getpass
import json
import argparse
from pathlib import Path

import paramiko


HOST = "172.18.138.131"
USER = "ZH"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--command", help="Run one read-only command instead of the standard resource probe")
    ap.add_argument("--sftp-path", help="List one remote SFTP directory")
    args = ap.parse_args()
    client = paramiko.SSHClient()
    client.load_host_keys(str(Path.home() / ".ssh" / "known_hosts"))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password = getpass.getpass("3080 SSH password: ")
    client.connect(
        HOST,
        port=22,
        username=USER,
        password=password,
        look_for_keys=False,
        allow_agent=False,
        timeout=10,
        auth_timeout=15,
    )
    if args.sftp_path:
        sftp = client.open_sftp()
        try:
            print(json.dumps({"path": args.sftp_path, "entries": sftp.listdir(args.sftp_path)}, ensure_ascii=False))
        finally:
            sftp.close()
            client.close()
        return
    commands = {"custom": args.command} if args.command else {
        "identity": "whoami",
        "hostname": "hostname",
        "os": "powershell -NoProfile -Command \"[Environment]::OSVersion.VersionString\"",
        "gpu": "nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader",
        "cpu": "powershell -NoProfile -Command \"Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress\"",
        "memory": "powershell -NoProfile -Command \"Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory | ConvertTo-Json -Compress\"",
        "load": "powershell -NoProfile -Command \"Get-CimInstance Win32_Processor | Select-Object LoadPercentage | ConvertTo-Json -Compress\"",
        "disk": "powershell -NoProfile -Command \"Get-PSDrive C | Select-Object Used,Free | ConvertTo-Json -Compress\"",
        "python": "python --version",
        "python_exe": "python -c \"import sys; print(sys.executable)\"",
        "packages": "python -c \"import importlib; names=['numpy','pandas','scipy','sklearn','xgboost','lightgbm','catboost','joblib']; print({n: (importlib.import_module(n).__version__ if n!='joblib' else importlib.import_module(n).__version__) for n in names})\"",
        "processes": "powershell -NoProfile -Command \"Get-CimInstance Win32_Process -Filter 'Name = ''python.exe''' | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress\"",
    }
    results = {}
    try:
        for label, command in commands.items():
            _, stdout, stderr = client.exec_command(command, timeout=20)
            results[label] = {
                "exit_code": stdout.channel.recv_exit_status(),
                "stdout": stdout.read().decode("utf-8", errors="replace").strip(),
                "stderr": stderr.read().decode("utf-8", errors="replace").strip(),
            }
    finally:
        client.close()
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
