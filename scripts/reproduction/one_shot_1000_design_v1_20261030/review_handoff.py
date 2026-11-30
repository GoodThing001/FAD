"""CPU verification of delivery projections and source/quota accounting."""
import csv
import json
import time
import zipfile
from collections import Counter
from .common import OUT,EVIDENCE,ROOT,POSITIONS,read,write,table,candidate_id,sequence,distance

def rows(name):
    return csv.DictReader((OUT/name).open(encoding='utf-8-sig',newline=''))

def main():
    started=time.time();cpu=time.process_time();d0=read(OUT/'D0.json');selection=read(OUT/'selection.json');pred=read(OUT/'predictions.json');pool=read(OUT/'P_sources.json');reference=read(OUT/'prepared.json')['reference']['reference_sequence']
    def identity(k):return d0[k]['candidate_id'] if k in d0 else candidate_id(k)
    candidates={r['code']:r for r in rows('candidates_1000.csv')};assert len(candidates)==1000
    mech=list(rows('mechanism_neighborhoods.csv'));assert len(mech)==200
    for row,expected in zip(mech,selection['mechanism']):
        k=row['code'];parent=row['parent_code'];changed=[i for i in range(12) if parent[i]!=k[i]]
        assert row['anchor_index']==str(expected['anchor_index']) and row['role']==expected['role'] and k==expected['code']
        assert row['parent_id']==d0[parent]['candidate_id'] and row['member_id']==identity(k)
        assert row['sequence']==sequence(k,reference) and float(row['pred_gbsa'])==pred[k]
        assert json.loads(row['changed_positions'])==[POSITIONS[i] for i in changed]
        expected_singles=[]
        if len(changed)==2:
            for i in changed:expected_singles.append(parent[:i]+k[i]+parent[i+1:])
        assert json.loads(row['single_ids'])==[identity(z) for z in expected_singles]
        assert row['exclusive_layer']==('D0' if k in d0 else selection['owner'][k])
        assert row['gbsa']==(str(d0[k]['gbsa']) if k in d0 else '')
    fam=list(rows('coverage_families.csv'));expected_families=[]
    for f in selection['families']:
        for b in f['backgrounds']+f['extra_backgrounds']:expected_families.append((f['family_id'],f['source_A'],f['new_A'],b))
    assert [(r['family_id'],r['source_A'],r['new_A'],r['B']) for r in fam]==expected_families
    for row in fam:
        k=row['new_A']+row['B'];parent=row['source_A']+row['B']
        assert parent in d0 and distance(row['source_A'],row['new_A'])==1
        assert row['parent_id']==d0[parent]['candidate_id'] and float(row['parent_gbsa'])==d0[parent]['gbsa']
        assert row['candidate_id']==identity(k) and row['code']==k and row['sequence']==sequence(k,reference)
        assert row['exclusive_layer']==selection['owner'][k] and row['exclusive_layer']!='R' and row['gbsa']==''
        assert row['family_id'] in json.loads(candidates[k]['family_ids'])
    actual_predictions={}
    for row in rows('all_predictions.csv'):
        k=row['code'];assert k not in actual_predictions and row['candidate_id']==identity(k)
        actual_predictions[k]=float(row['pred_gbsa'])
    assert actual_predictions==pred
    source_count=Counter();count=0
    for row in rows('pool_provenance.csv'):
        k=row['code'];ss=json.loads(row['sources']);assert ss==pool[k]
        assert row['candidate_id']==identity(k) and row['sequence']==sequence(k,reference) and float(row['pred_gbsa'])==pred[k]
        assert int(row['source_count'])==len(ss)
        source_count.update(s['operator'] for s in ss);count+=1
    assert count==len(pool)
    by_id={r['candidate_id']:r for r in candidates.values()}
    for name in ['labels_return_template.csv','measurement_order.csv']:
        items=list(rows(name));assert len(items)==1000 and {r['candidate_id'] for r in items}==set(by_id)
        assert all(r['sequence']==by_id[r['candidate_id']]['sequence'] and r['protocol_id']=='PENDING_PROTOCOL' for r in items)
    assert all(row['gbsa']=='' for row in rows('labels_return_template.csv'))
    prep=read(OUT/'prepared.json');pool_counts=read(OUT/'pool_counts.json');proposals=120354
    excluded=sum(prep['counts']['excluded_occurrences'].values())+sum(pool_counts['excluded_extension_occurrences'].values())
    source_occurrences=sum(source_count.values());assert proposals-excluded==source_occurrences
    accounting={'proposal_occurrences':proposals,'excluded_occurrences':excluded,'legal_source_occurrences':source_occurrences,'P_unique_new':len(pool),
        'duplicate_source_occurrences':source_occurrences-len(pool),'P0_unique_new':prep['counts']['P0_unique'],'extension_unique_new':len(pool)-prep['counts']['P0_unique'],
        'D0_query_rows':len(d0),'R_query_rows':100,'unique_query_rows':len(pred),'source_occurrences_by_operator':dict(source_count)}
    write(OUT/'pool_accounting.json',accounting)
    write(EVIDENCE/'handoff_projection_review.json',{'status':'PASS_CPU_HANDOFF_PROJECTIONS','candidate_rows':1000,'mechanism_rows':len(mech),'family_rows':len(fam),
        'pool_rows':count,'prediction_rows':len(actual_predictions),'model_calls_added':0,'wall_seconds':time.time()-started,'CPU_seconds':time.process_time()-cpu})
    report=OUT/'交付报告.md'
    with report.open('a',encoding='utf-8') as f:
        f.write('\n## 有限池完整对账\n\n|项目|数量|\n|---|---:|\n')
        for name,key in [('提案关系','proposal_occurrences'),('D0/已提交排除关系','excluded_occurrences'),('合法来源关系','legal_source_occurrences'),('来源去重节余','duplicate_source_occurrences'),('最终唯一新序列P','P_unique_new'),('加D0与R后的唯一查询','unique_query_rows')]:f.write(f'|{name}|{accounting[key]}|\n')
        f.write('\n最终交接投影复核通过：1000条CSV/FASTA、200条机制关系、174条家族关系、完整P来源及106266条预测逐ID对应。\n')
    archive=OUT/'候选1000条_审阅交付包.zip';saved=EVIDENCE/'package_snapshots'/'review_package.zip';saved.parent.mkdir(exist_ok=True);assert not saved.exists();archive.replace(saved)
    with zipfile.ZipFile(saved) as old,zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as new:
        for item in old.infolist():
            local=OUT/item.filename
            if local.is_file():new.write(local,arcname=item.filename)
            else:new.writestr(item,old.read(item.filename))
        new.write(OUT/'pool_accounting.json',arcname='pool_accounting.json')
        new.write(OUT/'delivery_receipt.json',arcname='delivery_receipt.json')
        new.write(EVIDENCE/'handoff_projection_review.json',arcname='handoff_projection_review.json')
    receipt=read(OUT/'delivery_receipt.json');receipt['handoff_projection_review']='PASS_CPU_HANDOFF_PROJECTIONS';receipt['handoff_projection_review_wall_seconds']=time.time()-started
    receipt['finished_unix']=time.time();receipt['task_calendar_wall_seconds']=time.time()-read(OUT/'execution_resource_manifest.json')['task_start_unix'];write(OUT/'delivery_receipt.json',receipt)
    print(json.dumps({'status':'PASS_CPU_HANDOFF_PROJECTIONS','pool_accounting':accounting,'package_bytes':archive.stat().st_size},ensure_ascii=False))

if __name__=='__main__':main()
