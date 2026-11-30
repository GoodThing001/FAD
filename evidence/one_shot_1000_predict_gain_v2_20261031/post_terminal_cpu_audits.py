"""Run the three saved-array CPU audits after the registered process tree ends."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.reproduction.one_shot_1000_predict_gain_v2_20261031.remote import connect, python, REMOTE, PY, TAG

CODE = '''from pathlib import Path
import json,os,resource,subprocess,time
root=Path(REMOTE);out=root/'reports'/TAG
assert (out/'complete_process_tree_costs.json').exists()
assert not (out/'post_terminal_CPU_process_costs.json').exists()
started=time.time();cpu=time.process_time();initial=resource.getrusage(resource.RUSAGE_CHILDREN);records=[]
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
for name in ['auxiliary_saved_array_analysis','candidate_domain_audit','prediction_provenance_audit']:
    command=[PYTHON,'-B',str(root/'evidence'/TAG/(name+'.py'))]
    begin=time.time()
    with (out/(name+'_console.log')).open('x') as log:
        result=subprocess.run(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
    records.append({'script':name,'return_code':result.returncode,'wall_seconds':time.time()-begin,'command':command})
    current=resource.getrusage(resource.RUSAGE_CHILDREN)
    status=('COMPLETE_POST_TERMINAL_CPU_AUDITS' if len(records)==3 else 'RUNNING_POST_TERMINAL_CPU_AUDITS') if result.returncode==0 else 'STOPPED_CPU_AUDIT_FAILURE'
    value={'status':status,'scripts':records,
           'wall_seconds':time.time()-started,'CPU_seconds':time.process_time()-cpu+current.ru_utime+current.ru_stime-initial.ru_utime-initial.ru_stime,
           'scope':'additional full audit process tree after supervised stages, including interpreter imports; individual audit receipts are nested components',
           'new_model_calls':0}
    (out/'post_terminal_CPU_process_costs.json').write_text(json.dumps(value,indent=2))
    print(json.dumps(records[-1]),flush=True)
    assert result.returncode==0,'saved_array_CPU_audit_failed'
print(json.dumps(value),flush=True)
'''.replace('REMOTE', repr(REMOTE)).replace('TAG', repr(TAG)).replace('PYTHON', repr(PY))


def main():
    start = time.time()
    cpu = time.process_time()
    client = connect()
    try:
        output = python(client, CODE, 1800)
        path = Path(__file__).with_name('post_terminal_CPU_transcript.txt')
        with path.open('x', encoding='utf-8') as stream:
            stream.write(output)
        print(output, flush=True)
    finally:
        client.close()
        cost = {'wall_seconds': time.time() - start, 'local_CPU_seconds': time.process_time() - cpu,
                'scope': 'local SSH controller; remote audit CPU is separately metered', 'new_model_calls': 0}
        Path(__file__).with_name('post_terminal_CPU_controller_costs.json').write_text(json.dumps(cost, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
