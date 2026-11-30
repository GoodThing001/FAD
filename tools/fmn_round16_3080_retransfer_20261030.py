"""Recover the frozen file inventory and publish the completed 3080 subset."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import os
import shutil
import tarfile
import time
import traceback

import paramiko

import fmn_round16_3080_delivery_20261030 as delivery
import finalize_fmn_round16_delivery_20261030 as finalizer


ATTEMPT = delivery.DELIVERY / 'retransfer1_interface1'
ARCHIVE = delivery.ARCHIVE.with_name(delivery.TAG + '_delivery_20261030_retransfer1_interface1.tar.gz')
PROGRESS = ATTEMPT / 'progress.json'


def beijing():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def record(value):
    value.update(beijing_time=beijing(), pid=os.getpid(), new_model_calls=0)
    temporary = PROGRESS.with_suffix('.tmp')
    delivery.write(temporary, value)
    temporary.replace(PROGRESS)


def main():
    ATTEMPT.mkdir(exist_ok=True)
    started = time.perf_counter()
    cpu = time.process_time()
    inventory = json.loads((delivery.DELIVERY / 'remote_inventory.json').read_text(encoding='utf-8'))
    files = inventory['files']
    assert len(files) == 369 and sum(x['bytes'] for x in files) == 4149384262
    state = dict(status='RUNNING', phase='CONNECT', source_files=len(files),
                 source_bytes=inventory['total_bytes'], completed_files=0,
                 completed_source_bytes=0, transferred_bytes=0, archive=str(ARCHIVE))
    record(state)
    try:
        remaining = sum(x['bytes'] for x in files if not (delivery.SAVED / x['path']).exists())
        assert shutil.disk_usage(delivery.ROOT).free > remaining + 512 * 2**20
        assert shutil.disk_usage(ARCHIVE.parent).free > inventory['total_bytes'] + 512 * 2**20
        with delivery.connection() as client:
            sftp = paramiko.SFTPClient.from_transport(client.get_transport(), window_size=64 * 2**20)
            sftp.get_channel().settimeout(180)
            try:
                for item in files:
                    target = delivery.SAVED / item['path']
                    state.update(phase='TRANSFER', current_file=item['path'], current_file_received=0)
                    record(state)
                    if target.exists():
                        assert target.stat().st_size == item['bytes'], str(target)
                    else:
                        remote = delivery.SFTP_ROOT + '/' + item['path']
                        assert sftp.stat(remote).st_size == item['bytes'], item['path']
                        target.parent.mkdir(parents=True, exist_ok=True)
                        partial = target.with_name(target.name + '.retransfer1_interface1.part')
                        last = time.monotonic()

                        def progress(received, total):
                            nonlocal last
                            state['current_file_received'] = received
                            if time.monotonic() - last >= 5:
                                last = time.monotonic()
                                record(state)

                        received = 0
                        with sftp.open(remote, 'rb') as inp, partial.open('xb') as out:
                            for offset in range(0, item['bytes'], 64 * 32768):
                                chunks = [(position, min(32768, item['bytes']-position))
                                          for position in range(offset, min(offset+64*32768, item['bytes']), 32768)]
                                for (_, expected_size), block in zip(chunks, inp.readv(chunks)):
                                    assert len(block) == expected_size, item['path']
                                    out.write(block)
                                    received += len(block)
                                    progress(received, item['bytes'])
                        assert partial.stat().st_size == item['bytes'] == sftp.stat(remote).st_size
                        partial.replace(target)
                        state['transferred_bytes'] += item['bytes']
                    state['completed_files'] += 1
                    state['completed_source_bytes'] += item['bytes']
                    record(state)
            finally:
                sftp.close()
        state.update(phase='CREATE_LOCAL_ARCHIVE', current_file=None)
        record(state)
        assert not ARCHIVE.exists()
        partial_archive = ARCHIVE.with_name(ARCHIVE.name + '.part')
        with partial_archive.open('xb') as raw:
            with tarfile.open(fileobj=raw, mode='w|gz', compresslevel=1) as package:
                for item in files:
                    target = delivery.SAVED / item['path']
                    assert target.stat().st_size == item['bytes']
                    package.add(target, arcname=item['path'], recursive=False)
                    state['archive_source_file'] = item['path']
                    record(state)
        partial_archive.replace(ARCHIVE)
        delivery.write(delivery.DELIVERY / 'archive_recovery.json', dict(
            status='ARCHIVE_RECOVERED_FROM_INVENTORY_FILES', archive=str(ARCHIVE),
            compressed_bytes=ARCHIVE.stat().st_size, source_bytes=inventory['total_bytes'],
            source_files=len(files), local_wall_seconds=time.perf_counter()-started,
            local_CPU_seconds=time.process_time()-cpu, archive_remote_CPU_seconds=None,
            archive_and_transfer_overlap=False, new_model_calls=0,
            original_partial_preserved=str(delivery.ARCHIVE)+'.part', transport='SSH_bridge_SFTP_prefetch'))
        state['phase'] = 'VERIFY_ARCHIVE_INVENTORY'
        record(state)
        delivery.ARCHIVE = ARCHIVE
        delivery.extract()
        state['phase'] = 'FINALIZE_DELIVERY'
        record(state)
        finalizer.main()
        state.update(status='COMPLETE', phase='COMPLETE', wall_seconds=time.perf_counter()-started,
                     CPU_seconds=time.process_time()-cpu)
        record(state)
    except Exception as exc:
        state.update(status='FAILED', error_type=type(exc).__name__, error=str(exc),
                     wall_seconds=time.perf_counter()-started)
        record(state)
        delivery.write(ATTEMPT / 'failure.json', state)
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
