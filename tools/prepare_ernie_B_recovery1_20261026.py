"""Create the separately authorized continuation without altering frozen originals."""
from pathlib import Path
import ast,json,shutil
ROOT=Path(__file__).resolve().parents[1]
OLD='ernie_round13_B_20261026';NEW='ernie_round13_B_recovery1_20261026'
def main():
    for parent in ['scripts/reproduction','configs/experiments']:
        source=ROOT/parent/OLD;target=ROOT/parent/NEW
        assert not (ROOT/'reports'/NEW/'call_ledger.json').exists()
        target.mkdir(exist_ok=True)
        for p in source.iterdir():
            if p.is_file():
                text=p.read_text(encoding='utf-8').replace(OLD,NEW)
                (target/p.name).write_text(text,encoding='utf-8')
    source=ROOT/'scripts/reproduction'/NEW
    p=source/'common.py';s=p.read_text(encoding='utf-8')
    start=s.index('        if not self.path.exists():write(');end=s.index('\n    def check',start)
    s=s[:start]+"        if not self.path.exists():raise RuntimeError('inherited_cumulative_ledger_required')"+s[end:]
    s=s.replace("def out(stage):return run(stage)/'checkpoints'","def out(stage):\n    if stage=='prepare':return ROOT/'runs/ernie_round13_B_20261026_prepare/checkpoints'\n    return run(stage)/'checkpoints'")
    p.write_text(s,encoding='utf-8')
    p=source/'encoder.py';s=p.read_text(encoding='utf-8')
    settings="    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')\n    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False\n"
    assert s.count(settings)==1;s=s.replace(settings,'')
    s=s.replace("        import numpy as np,pandas as pd","        import torch\n"+''.join('    '+line+'\n' for line in settings.rstrip().splitlines())+"        import numpy as np,pandas as pd")
    s=s.replace("write(folder/'common_setup.json',{'wall_seconds':time.perf_counter()-started,'labels_accessed':False})","write(folder/'continuation_setup.json',{'wall_seconds':time.perf_counter()-started,'labels_accessed':False})")
    s=s.replace("for state in ['PT','RND']:encode(frame.Sequence.tolist()","for state in ['RND']:encode(frame.Sequence.tolist()")
    s=s.replace('count=4008','count=2004');p.write_text(s,encoding='utf-8')
    p=source/'driver.py';s=p.read_text(encoding='utf-8').replace("[('prepare',False,False),('extract',True,True)","[('extract',True,True)")
    p.write_text(s,encoding='utf-8')
    p=source/'analysis.py';s=p.read_text(encoding='utf-8').replace("read(REPORT/'process_costs/extract.json')","read(REPORT/'inherited_extract_process_cost.json')");p.write_text(s,encoding='utf-8')
    p=source/'report.py';s=p.read_text(encoding='utf-8').replace('实验报告_20261026.md','实验报告_20261026_续跑1.md');p.write_text(s,encoding='utf-8')
    frozen=ROOT/'configs/experiments'/NEW/'frozen_plan.json';plan=json.loads(frozen.read_text(encoding='utf-8'))
    original=json.loads((ROOT/'configs/experiments'/OLD/'frozen_plan.json').read_text(encoding='utf-8'));assert plan==original
    plan['continuation']={'source_batch':OLD,'authorization':'minimal process-level thread initialization placement; reuse verified PT cache and shared splits','original_deadline_unchanged':True,'budget_cumulative_not_reset':True}
    frozen.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    helper=(ROOT/'tools'/f'{OLD.replace("_20261026", "")}_remote_20261026.py')
    helper=ROOT/'tools/ernie_round13_B_remote_20261026.py'
    (ROOT/'tools/ernie_round13_B_recovery1_remote_20261026.py').write_text(helper.read_text(encoding='utf-8').replace(OLD,NEW),encoding='utf-8')
    for p in source.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    tree=ast.parse((source/'encoder.py').read_text(encoding='utf-8'));calls={n.name:sum(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='set_num_interop_threads' for x in ast.walk(n)) for n in tree.body if isinstance(n,ast.FunctionDef)}
    assert calls['main']==1 and calls['setup']==0
    print(json.dumps({'source':str(source),'thread_initialization_calls_by_function':calls,'scientific_plan_unchanged':True,'original_deadline':plan['batch_deadline_unix']}))
if __name__=='__main__':main()
