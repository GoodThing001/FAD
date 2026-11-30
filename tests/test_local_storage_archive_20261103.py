"""Checks for archive scope, deletion gates, and interrupted batches."""
from pathlib import Path
import json
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import archive_local_storage_20261103 as archive


class StorageArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=archive.OUT)
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve()
        self.out=self.root/'records';self.out.mkdir()
        for key,value in [('ROOT',self.root),('OUT',self.out)]:
            context=patch.object(archive,key,value);context.start();self.addCleanup(context.stop)

    def row(self,name,data):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        stat=path.stat()
        return {'path':name,'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}

    def copies(self):
        return {host:{'sha256':'f'*64,'bytes':42,'path':host+'/archive.tar.gz'} for host in archive.REMOTE}

    def test_one_remote_copy_cannot_allow_deletion(self):
        row=self.row('evidence/example/data.npz',b'array')
        with self.assertRaises(RuntimeError):archive.delete_batch(0,[row],{'5090':self.copies()['5090']})
        self.assertTrue((self.root/row['path']).exists())

    def test_changed_source_is_not_deleted(self):
        row=self.row('evidence/example/data.npz',b'array')
        (self.root/row['path']).write_bytes(b'changed array')
        with self.assertRaises(RuntimeError):archive.delete_batch(0,[row],self.copies())
        self.assertTrue((self.root/row['path']).exists())

    def test_deletion_resumes_without_double_counting(self):
        rows=[self.row('evidence/example/a.npz',b'abc'),self.row('evidence/example/b.npz',b'defgh')]
        (self.root/rows[0]['path']).unlink()
        (self.out/'batch_000_deleted.jsonl').write_text(json.dumps({'path':rows[0]['path'],'bytes':3})+'\n')
        archive.delete_batch(0,rows,self.copies())
        receipt=json.loads((self.out/'batch_000_receipt.json').read_text())
        self.assertEqual((receipt['files'],receipt['bytes_freed']),(2,8))
        self.assertEqual(len((self.out/'batch_000_deleted.jsonl').read_text().splitlines()),2)

    def test_interrupted_pack_is_preserved_and_repacked(self):
        rows=[self.row('evidence/example/data.npz',b'array data')]
        manifest=self.out/'batch_000_files.json';archive.write(manifest,rows)
        bundle=self.out/'batch_000.tar.gz';bundle.write_bytes(b'incomplete')
        verified=self.out/'batch_000_verified.json'
        def uploaded(host,path,files,sha):
            with tarfile.open(path) as tar:
                self.assertEqual(tar.extractfile(rows[0]['path']).read(),b'array data')
            return {'sha256':sha,'bytes':path.stat().st_size,'path':host+'/'+path.name}
        with patch.object(archive,'upload_retry',side_effect=uploaded):
            archive.archive_batch(0,rows,bundle,manifest,verified)
        self.assertEqual(len(list(self.out.glob('*.incomplete_*'))),1)
        self.assertEqual(set(json.loads(verified.read_text())),set(archive.REMOTE))
        self.assertTrue((self.root/rows[0]['path']).exists())

    def test_empty_batch_only_archives_manifest(self):
        manifest=self.out/'batch_000_files.json';archive.write(manifest,[])
        bundle=self.out/'batch_000.tar.gz';verified=self.out/'batch_000_verified.json'
        def uploaded(host,path,files,sha):
            with tarfile.open(path) as tar:
                self.assertEqual(tar.getnames(),['_archive_index/'+manifest.name])
            return {'sha256':sha,'bytes':path.stat().st_size,'path':host+'/'+path.name}
        with patch.object(archive,'upload_retry',side_effect=uploaded):
            archive.archive_batch(0,[],bundle,manifest,verified)
        archive.delete_batch(0,[],json.loads(verified.read_text()))
        receipt=json.loads((self.out/'batch_000_receipt.json').read_text())
        self.assertEqual((receipt['files'],receipt['bytes_freed']),(0,0))


if __name__=='__main__':unittest.main()
