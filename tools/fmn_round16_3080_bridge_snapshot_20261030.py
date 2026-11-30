"""Read the existing 3080 snapshot through the configured project SSH server."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json
import sys
from contextlib import contextmanager

import paramiko
import fmn_round16_3080_recovery1_snapshot_20261028 as snapshot
from sync_remote import connect as connect_bridge


@contextmanager
def connection(status=None):
    bridge = None
    client = None
    status = {} if status is None else status
    status['phase'] = 'connect_existing_project_server'
    try:
        bridge = connect_bridge()
        config = json.loads((snapshot.ROOT / '.vscode/sftp.3080.json').read_text(encoding='utf-8-sig'))
        status['phase'] = 'open_3080_TCP_channel'
        channel = bridge.get_transport().open_channel(
            'direct-tcpip', (config['host'], int(config.get('port', 22))),
            ('127.0.0.1', 0), window_size=64 * 2**20, timeout=15,
        )
        status['phase'] = 'authenticate_existing_3080_identity'
        client = paramiko.SSHClient()
        client.load_host_keys(str(Path.home() / '.ssh/known_hosts'))
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        kwargs = dict(hostname=config['host'], port=int(config.get('port', 22)),
                      username=config['username'], sock=channel,
                      timeout=15, auth_timeout=15, banner_timeout=15)
        if config.get('password'):
            kwargs.update(password=config['password'], look_for_keys=False, allow_agent=False)
        elif config.get('privateKeyPath'):
            kwargs['key_filename'] = str(Path(config['privateKeyPath']).expanduser())
        client.connect(**kwargs)
        status['phase'] = 'connected'
        yield client
    finally:
        if client is not None:
            client.close()
        if bridge is not None:
            bridge.close()


def main():
    status = {}
    try:
        with connection(status) as client:
            status['phase'] = 'read_existing_snapshot'
            snapshot.connect = lambda: client
            snapshot.main()
        return 0
    except Exception as exc:
        now = datetime.now(timezone(timedelta(hours=8)))
        record = dict(beijing_time=now.isoformat(), transport='existing_project_SSH_bridge',
                      failed_phase=status['phase'], error_type=type(exc).__name__,
                      current_completion='UNKNOWN', new_model_calls=0, remote_mutations=0)
        folder = snapshot.ROOT / 'reports/fmn_round16_recovery1_monitor_20261028'
        folder.mkdir(exist_ok=True)
        path = folder / ('bridge_check_' + now.strftime('%Y%m%d_%H%M%S_%f') + '.json')
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(record, ensure_ascii=True))
        return 1


if __name__ == '__main__':
    sys.exit(main())
