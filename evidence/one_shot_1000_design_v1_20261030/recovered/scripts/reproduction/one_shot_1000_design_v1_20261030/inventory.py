"""Read-only inventories of configured execution hosts."""
import base64
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TAG = 'one_shot_1000_design_v1_20261030'
sys.path.insert(0, str(ROOT / 'tools'))

def main():
    out = ROOT / 'evidence' / TAG
    out.mkdir(parents=True, exist_ok=True)
    report = {'observed_unix': time.time(), 'scope': 'read-only; no model imports or launches', 'hosts': {}}
    for host in ['linux', '3080']:
        client = None
        try:
            if host == 'linux':
                from sync_remote import connect
                client = connect()
                code = """
import json,subprocess,psutil,importlib.metadata as m,socket
from pathlib import Path
r=Path('/home/hzeng/project/FAD_REFRESH_20261021');tag='one_shot_1000_design_v1_20261030'
print(json.dumps({'hostname':socket.gethostname(),'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True),'available_RAM_GiB':psutil.virtual_memory().available/2**30,'free_disk_GiB':psutil.disk_usage(r).free/2**30,'packages':{n:m.version(n) for n in ['torch','numpy','pandas','scipy','scikit-learn','einops','psutil']},'prior_task_paths':[str(p) for group in ['runs','reports','configs/experiments','scripts/reproduction'] for p in (r/group).glob('*one_shot*')],'python_processes':[{'pid':p.pid,'cmd':p.info['cmdline']} for p in psutil.process_iter(['name','cmdline']) if 'python' in (p.info['name'] or '').lower()]}))
"""
                encoded = base64.b64encode(code.encode()).decode()
                command = "/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python -B -c \"import base64;exec(base64.b64decode('" + encoded + "'))\""
                _, o, e = client.exec_command(command, timeout=45)
                stdout = o.read().decode(); stderr = e.read().decode(); rc = o.channel.recv_exit_status()
                report['hosts'][host] = {'exit_code': rc, 'stdout': stdout, 'stderr': stderr}
            else:
                from rna_round16_3080_remote_20261027 import connect, powershell, REMOTE
                client = connect()
                code = "nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu --format=csv,noheader,nounits; Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress; Get-ChildItem -LiteralPath '"+REMOTE+"\\reports' -Directory -Filter '*one_shot*' | Select-Object FullName | ConvertTo-Json -Compress"
                report['hosts'][host] = powershell(client, code)
        except Exception as exc:
            report['hosts'][host] = {'connection_error': repr(exc)}
        finally:
            if client: client.close()
    path = out / ('inventory_' + str(int(time.time())) + '.json')
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))

if __name__ == '__main__':
    main()
