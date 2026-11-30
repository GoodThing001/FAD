"""Fixed route B definitions and serial, attempt-first scientific call ledger."""
from pathlib import Path
import contextlib,json,os,signal,time,traceback
ROOT=Path(__file__).resolve().parents[3]
CFG=ROOT/'configs/experiments/ernie_round13_B_20261026'
REPORT=ROOT/'reports/ernie_round13_B_20261026'
RUN_PREFIX='ernie_round13_B_20261026_'
ARMS=('T','B','M_B_RND','M_B_PRIOR','B_XGB','B_CAT','B_RF','B_FUSION')
TAB_ARMS=ARMS[:4]
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(path)
def plan():return read(CFG/'frozen_plan.json')
def run(stage):return ROOT/'runs'/(RUN_PREFIX+stage)
def out(stage):return run(stage)/'checkpoints'

class Budget:
    def __init__(self):
        self.path=REPORT/'call_ledger.json'
        if not self.path.exists():write(self.path,{'attempts':{'encoder_inputs':0,'contexts':0,'predicts':0,'logical_views':0,'tree_fits':0},'completed':{'encoder_inputs':0,'contexts':0,'predicts':0,'logical_views':0,'tree_fits':0},'events':[],'encoder_wall_seconds':0.0,'model_wall_seconds':0.0})
    def check(self):
        d=read(self.path);p=plan();limits=p['budget']
        if time.time()>=p['batch_deadline_unix']:raise TimeoutError('whole_batch_wall_limit')
        for k,v in d['attempts'].items():
            if v>limits[k]:raise RuntimeError('call_budget_'+k)
        if d['encoder_wall_seconds']>600 or d['model_wall_seconds']>3600:raise TimeoutError('cumulative_model_stage_wall_limit')
        return d
    def reserve(self,kind,unit,n=1):
        d=self.check()
        additions={kind:n}
        if kind=='predicts':additions['logical_views']=8*n
        for k,v in additions.items():
            if d['attempts'][k]+v>plan()['budget'][k]:raise RuntimeError('call_budget_before_'+k)
        for k,v in additions.items():d['attempts'][k]+=v
        write(self.path,d)
        with (REPORT/'attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'unit':unit,'kind':kind,'n':n,'status':'ATTEMPTED','time_unix':time.time()})+'\n')
    def complete(self,kind,unit,n=1):
        d=read(self.path);d['completed'][kind]+=n
        if kind=='predicts':d['completed']['logical_views']+=8*n
        write(self.path,d)
        with (REPORT/'attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'unit':unit,'kind':kind,'n':n,'status':'COMPLETED','time_unix':time.time()})+'\n')

@contextlib.contextmanager
def stage_clock(stage,encoder=False,model=False):
    import resource
    b=Budget();d=b.check();start=time.perf_counter();cpu=time.process_time()
    remaining=plan()['batch_deadline_unix']-time.time()
    if model:remaining=min(remaining,3600-d['model_wall_seconds'])
    if encoder:remaining=min(remaining,600-d['encoder_wall_seconds'])
    def alarm(*_):raise TimeoutError('stage_cumulative_hard_limit')
    signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,max(.001,remaining))
    status='FAILED';error=None
    try:yield start;status='COMPLETE'
    except BaseException:error=traceback.format_exc();raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);elapsed=time.perf_counter()-start
        d=read(b.path)
        if model:d['model_wall_seconds']+=elapsed
        if encoder:d['encoder_wall_seconds']+=elapsed
        write(b.path,d)
        write(REPORT/'stages'/(stage+'.json'),{'status':status,'wall_seconds':elapsed,'cpu_seconds':time.process_time()-cpu,'encoder':encoder,'model':model,'error':error,'peak_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20})
        if status=='FAILED':write(REPORT/'FAILED.json',{'stage':stage,'reason':error,'time_unix':time.time()})

def memory(torch=None):
    import resource
    value={'host_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20}
    if torch is not None:
        value.update(cuda_allocated_gib=torch.cuda.max_memory_allocated()/2**30,cuda_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        if max(value['cuda_allocated_gib'],value['cuda_reserved_gib'])>8:raise RuntimeError('8GiB_GPU_cap')
    if value['host_rss_gib']>16:raise RuntimeError('16GiB_RSS_cap')
    return value

def timed(fn,torch=None):
    start=time.perf_counter();cpu=time.process_time();a=b=None
    if torch is not None:
        torch.cuda.synchronize();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
    value=fn()
    if torch is not None:b.record();torch.cuda.synchronize()
    return value,{'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,'cuda_ms':a.elapsed_time(b) if a else None}
