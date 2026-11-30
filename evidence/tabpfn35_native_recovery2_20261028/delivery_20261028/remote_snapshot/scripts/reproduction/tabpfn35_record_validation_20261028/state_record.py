"""Independent immutable state snapshots, exact differences and provenance."""
import dataclasses,enum,math,inspect
from pathlib import Path
import numpy as np
from scripts.reproduction.tabpfn35_native_recovery1_20261028.common import write


def freeze(value,path='$',active=None):
    active={} if active is None else active
    if isinstance(value,np.ndarray):return value.copy()
    if hasattr(value,'detach') and hasattr(value,'cpu'):return value.detach().cpu().numpy().copy()
    if isinstance(value,np.generic):return freeze(value.item(),path,active)
    if isinstance(value,enum.Enum):return {'enum':type(value).__name__,'value':freeze(value.value,path+'.enum_value',active)}
    if value is None or isinstance(value,(str,bool,int,float)):return value
    if inspect.isroutine(value):return {'callable':{'module':getattr(value,'__module__',None),'qualname':getattr(value,'__qualname__',None),'name':getattr(value,'__name__',None)}}
    if id(value) in active:return {'cycle_reference':active[id(value)]}
    active[id(value)]=path
    try:
        if isinstance(value,dict):return {str(k):freeze(v,path+'.'+str(k),active) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [freeze(v,path+f'[{i}]',active) for i,v in enumerate(value)]
        if isinstance(value,(set,frozenset)):return sorted([str(v) for v in value])
        if dataclasses.is_dataclass(value):return {field.name:freeze(getattr(value,field.name),path+'.'+field.name,active) for field in dataclasses.fields(value)}
        if isinstance(value,np.random.Generator):return {'generator_state':freeze(value.bit_generator.state,path+'.generator_state',active)}
        if isinstance(value,np.random.RandomState):return {'random_state':freeze(value.get_state(),path+'.random_state',active)}
        if hasattr(value,'__dict__'):return {'object_class':type(value).__module__+'.'+type(value).__name__,'fields':{k:freeze(v,path+'.fields.'+k,active) for k,v in vars(value).items()}}
        return {'type':type(value).__module__+'.'+type(value).__name__,'value':str(value)}
    finally:del active[id(value)]


def save_snapshot(folder,name,value):
    arrays={}
    def encode(v):
        if isinstance(v,np.ndarray):
            key=f'a{len(arrays):05d}';arrays[key]=v
            return {'array_key':key,'dtype':str(v.dtype),'shape':list(v.shape)}
        if isinstance(v,float) and not np.isfinite(v):return {'nonfinite_scalar':str(v)}
        if isinstance(v,dict):return {k:encode(x) for k,x in v.items()}
        if isinstance(v,list):return [encode(x) for x in v]
        return v
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);write(folder/(name+'.json'),encode(value));np.savez_compressed(folder/(name+'.npz'),**arrays)


def differences(a,b,path='$'):
    if isinstance(a,np.ndarray) and isinstance(b,np.ndarray):
        same=a.shape==b.shape and a.dtype==b.dtype
        if same:
            if a.dtype.kind in 'fc':same=np.array_equal(a,b,equal_nan=True)
            else:same=np.array_equal(a,b)
        if same:return []
        result={'path':path,'kind':'array_changed','before_shape':list(a.shape),'after_shape':list(b.shape),'before_dtype':str(a.dtype),'after_dtype':str(b.dtype)}
        if a.shape==b.shape and a.dtype.kind in 'fciub' and b.dtype.kind in 'fciub':
            mask=~((a==b)|(np.isnan(a)&np.isnan(b)));result['changed_elements']=int(mask.sum());result['first_changed_indices']=np.argwhere(mask)[:8].tolist()
        return [result]
    if isinstance(a,dict) and isinstance(b,dict):
        rows=[]
        for key in sorted(set(a)|set(b)):
            if key not in a:rows.append({'path':path+'.'+key,'kind':'added','after':b[key]})
            elif key not in b:rows.append({'path':path+'.'+key,'kind':'removed','before':a[key]})
            else:rows.extend(differences(a[key],b[key],path+'.'+key))
        return rows
    if isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b):return [{'path':path,'kind':'list_length','before':len(a),'after':len(b)}]
        return [row for i,(x,y) in enumerate(zip(a,b)) for row in differences(x,y,path+f'[{i}]')]
    if isinstance(a,float) and isinstance(b,float) and math.isnan(a) and math.isnan(b):return []
    if type(a)==type(b) and a==b:return []
    return [{'path':path,'kind':'value_changed','before':a,'after':b}]


def capture_pfn(model):
    encoder=model.ordinal_encoder_.named_transformers_.get('encoder')
    state={'target_mean':model.y_train_mean_,'target_scale':model.y_train_std_,'ordinal_categories':getattr(encoder,'categories_',None),'ordinal_encoder':model.ordinal_encoder_,'schema':model.inferred_feature_schema_,'members':[]}
    for member in model.executor_.ensemble_members:
        state['members'].append({'X_train':member.X_train,'y_train':member.y_train,'schema':member.feature_schema,'CPU_preprocessor':member.cpu_preprocessor,'GPU_preprocessor':member.gpu_preprocessor})
    return freeze(state)


def attach_validation_aliases(model, events):
    """Record the native pipeline's two actual references to each traced step."""
    result=[]
    for source in events:
        event=dict(source)
        member=model.executor_.ensemble_members[event['member']]
        pipeline=member.cpu_preprocessor
        step=pipeline.steps[event['step']][0]
        if type(step).__name__!=event['class']:
            raise AssertionError('Validation event does not identify its actual native step')
        root=f"$.members[{event['member']}].CPU_preprocessor.fields."
        paths=[root+f"steps[{event['step']}][0].fields."]
        for index,entry in enumerate(pipeline._raw_steps):
            if entry is step:
                paths.append(root+f'_raw_steps[{index}].fields.')
            elif isinstance(entry,(list,tuple)) and entry[0] is step:
                paths.append(root+f'_raw_steps[{index}][0].fields.')
        event['snapshot_step_paths']=paths
        event['native_alias_identity_verified']=True
        result.append(event)
    return result


def classify_changes(before,after,changes,validation_events,gpu_dispatch_events=()):
    explained=[];unexplained=[]
    # Only the two deferred validation fields with a runtime None observation are admitted.
    for row in changes:
        path=row['path'];admitted=False
        for event in validation_events:
            prefix=f"$.members[{event['member']}].CPU_preprocessor.fields.steps[{event['step']}][0].fields."
            prefixes=event['snapshot_step_paths'] if event.get('native_alias_identity_verified') else [prefix]
            allowed=[p+field for p in prefixes for field in ['n_added_columns_','modality_added_']]
            if path in allowed and row['kind']=='added' and row.get('after') is None and event['class']=='EncodeCategoricalFeaturesStep' and event['added_columns'] is None and event['modality_added'] is None:
                admitted=True;row=dict(row,category='execution_validation_metadata',evidence=event['event_id'],source='preprocessing/pipeline_interface.py:318-337; steps/encode_categorical_features_step.py:421-427');break
        if not admitted and row['kind']=='added' and row.get('after') is None:
            for event in gpu_dispatch_events:
                prefix=f"$.members[{event['member']}].GPU_preprocessor.fields.step_timings_"
                if path==prefix and event['training_prefix_matches_cached_X'] and before['members'][event['member']]['GPU_preprocessor']['fields']['record_timings'] is False:
                    admitted=True;row=dict(row,category='execution_timing_metadata',source='preprocessing/torch/pipeline_interface.py:194',evidence='GPU_training_prefix_provenance.json');break
        if admitted:explained.append(row)
        else:unexplained.append(row)
    return {'all_field_differences':changes,'explained_execution_metadata':explained,'unexplained_changes':unexplained,'training_state_isolated':not unexplained,'comparison':'exact dtype/shape/value; equal scalar/array NaN; no numeric tolerance expansion'}


def load_snapshot(folder,name):
    from scripts.reproduction.tabpfn35_native_recovery1_20261028.common import read
    archive=np.load(Path(folder)/(name+'.npz'),allow_pickle=True)
    def decode(v):
        if isinstance(v,dict) and 'array_key' in v:return archive[v['array_key']].copy()
        if isinstance(v,dict) and 'nonfinite_scalar' in v:return float(v['nonfinite_scalar'])
        if isinstance(v,dict):return {k:decode(x) for k,x in v.items()}
        if isinstance(v,list):return [decode(x) for x in v]
        return v
    return decode(read(Path(folder)/(name+'.json')))
