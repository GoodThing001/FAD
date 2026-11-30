"""Synchronous per-action OS rusage and NVML PID memory accounting."""
import ctypes,os,signal,subprocess,time
import psutil


class ProcessInfo(ctypes.Structure):
    _fields_=[('pid',ctypes.c_uint),('usedGpuMemory',ctypes.c_ulonglong),
              ('gpuInstanceId',ctypes.c_uint),('computeInstanceId',ctypes.c_uint)]


class NVML:
    def __init__(self):
        self.lib=ctypes.CDLL('libnvidia-ml.so.1')
        assert self.lib.nvmlInit_v2()==0
        self.handle=ctypes.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(1,ctypes.byref(self.handle))==0
    def processes(self):
        count=ctypes.c_uint(256);array=(ProcessInfo*256)()
        result=self.lib.nvmlDeviceGetComputeRunningProcesses_v3(self.handle,ctypes.byref(count),array)
        if result!=0:raise RuntimeError('NVML_compute_processes_'+str(result))
        return {int(array[i].pid):int(array[i].usedGpuMemory) for i in range(count.value)}


def execute(command,log,cwd,timeout,gpu,nvml):
    started=time.perf_counter();gpu_peak=None;samples=0;max_gap=0.;previous=started;peak_rss=0;failure=None
    with open(log,'x') as stream:
        process=subprocess.Popen(command,cwd=cwd,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while True:
                now=time.perf_counter();max_gap=max(max_gap,now-previous);previous=now
                if now-started>=timeout:raise TimeoutError('cumulative_wall_cap')
                if gpu:
                    memory=nvml.processes().get(process.pid)
                    if memory is not None:
                        if memory==2**64-1:raise RuntimeError('NVML_process_memory_unavailable')
                        gpu_peak=max(gpu_peak or 0,memory);samples+=1
                        if memory>28*2**30:raise MemoryError('full_GPU_process_memory_cap')
                rss=0
                for pid in [os.getpid(),os.getppid(),process.pid]:
                    try:rss+=psutil.Process(pid).memory_info().rss
                    except psutil.NoSuchProcess:pass
                peak_rss=max(peak_rss,rss)
                if rss>48*2**30:raise MemoryError('host_RSS_cap')
                waited,status,usage=os.wait4(process.pid,os.WNOHANG)
                if waited:
                    process.returncode=os.waitstatus_to_exitcode(status);break
                time.sleep(.02)
        except BaseException as exc:
            failure=repr(exc)
            os.killpg(process.pid,signal.SIGKILL)
            _,status,usage=os.wait4(process.pid,0)
            process.returncode=os.waitstatus_to_exitcode(status)
        finally:
            elapsed=time.perf_counter()-started
    return {'returncode':process.returncode,'failure':failure,'wall_seconds':elapsed,
            'full_child_CPU_user_seconds':usage.ru_utime,'full_child_CPU_system_seconds':usage.ru_stime,
            'full_child_CPU_seconds':usage.ru_utime+usage.ru_stime,
            'child_peak_RSS_GiB':usage.ru_maxrss/2**20,'process_tree_peak_RSS_GiB':peak_rss/2**30,
            'full_GPU_process_peak_GiB':gpu_peak/2**30 if gpu_peak is not None else None,
            'GPU_memory_samples':samples,'GPU_memory_sampling_interval_seconds':.02,
            'maximum_sample_gap_seconds':max_gap,'includes_interpreter_startup_CPU':True,
            'GPU_memory_includes_CUDA_context':bool(gpu),'gpu_action':bool(gpu)}
