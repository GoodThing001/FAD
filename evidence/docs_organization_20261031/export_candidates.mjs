import fs from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';
import {Workbook} from '@oai/artifact-tool';

const root = path.resolve('D:/PyCharm_/FAD_clean');
const source = path.join(root, 'reports/one_shot_1000_design_v1_20261030/candidates_1000.csv');
const workbook = await Workbook.fromCSV((await fs.readFile(source, 'utf8')).replace(/^\uFEFF/,''), {sheetName:'Candidates'});
const sheet = workbook.worksheets.getItemAt(0);
const rows = sheet.getUsedRange().values;
assert.equal(rows.length,1001);
const headers = rows[0];
assert.equal(headers[0],'candidate_id');
const column = key => headers.indexOf(key);
const fields = ['candidate_id','Sequence','gbsa','dock','length',...headers.filter(h=>!['candidate_id','sequence','gbsa'].includes(h))];
const output = [fields];
for (const row of rows.slice(1)) {
  assert.ok(row[column('gbsa')] === '' || row[column('gbsa')] == null);
  assert.equal(row[column('protocol_id')],'PENDING_PROTOCOL');
  const sequence = row[column('sequence')];
  assert.equal(sequence.length,149);
  output.push(fields.map(key => key === 'Sequence' ? sequence : key === 'dock' ? '' : key === 'length' ? 149 : row[column(key)] ?? ''));
}
const result = Workbook.create();
const resultSheet = result.worksheets.add('PendingCandidates');
resultSheet.getRange('A1').write(output);
result.recalculate();
const cells = resultSheet.getUsedRange().values;
assert.deepEqual(cells,output);
const encode = value => { const s = String(value ?? ''); return /[",\r\n]/.test(s) ? '"'+s.replaceAll('"','""')+'"' : s; };
const destination = path.join(root,'data/latest_20261021/pending_candidates_1000_20261031.csv');
await fs.writeFile(destination,'\uFEFF'+cells.map(row=>row.map(encode).join(',')).join('\r\n')+'\r\n',{flag:'wx'});
console.log(JSON.stringify({destination,rows:cells.length-1,columns:fields.length,real_gbsa_filled:0}));
