"""Verify media coverage and reviewed masks. Use --full for SHA-256 of all files."""
import argparse,csv,hashlib,json,os,re,time,concurrent.futures
from pathlib import Path
import numpy as np
meta=Path(__file__).resolve().parent
test=meta.parent
root=test.parent
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ls(p):
    return {f.name for f in p.iterdir()}
def verify(full=False):
    if not __debug__:raise RuntimeError('Run without -O')
    assert ls(root)=={'test','train'}
    assert ls(root/'train')=={'annotations','videos'}
    assert not ls(root/'train/annotations')
    assert all(p.is_dir() for p in test.iterdir())
    rows=[json.loads(s) for s in (meta/'manifest.jsonl').read_text('utf8').splitlines()]
    vids={r['id']:r for r in rows if r['split']=='test'}
    assert len(vids)==107 and len(rows)==437
    for split in ('test','train'):
        rec=[r for r in rows if r['split']==split]
        assert ls(root/split/'videos')=={Path(r['video']).name for r in rec}
        assert all((root/r['video']).is_file() for r in rec)
    assert ls(test/'frames')==set(vids)
    assert {p.stem for p in (test/'annotations').glob('*.json')}==set(vids)
    for k in ('mask','mask_official'):
        assert ls(test/k)=={'test_frame_mask','test_pixel_mask'}
        for sub in ls(test/k):
            assert ls(test/k/sub)=={v+'.npy' for v in vids}
    assert 'loitering' not in (test/'prompts/prompt_v5.txt').read_text(encoding='utf8')
    for f in ('scored_101.txt','unique_100.txt'):
        wanted=[v for v,r in vids.items() if r['scored'] and not (f.startswith('unique') and v=='08_0158')]
        assert sorted(wanted)==(meta/f).read_text().splitlines()
    with (meta/'video_index.csv').open(encoding='utf-8-sig') as fd:
        csvrows=list(csv.DictReader(fd))
    assert len(csvrows)==len(rows)
    for r in csvrows:
        if r['划分']=='test':
            v=r['视频编号']
            assert r['默认帧掩码']==vids[v]['frame_mask'] and r['默认像素掩码']==vids[v]['pixel_mask']
    sums={line[66:]:line[:64] for line in (meta/'files.sha256').read_text().splitlines()}
    assert all(sums[r['video']]==r['sha256'] for r in rows)
    allfiles=set()
    for folder,dirs,files in os.walk(root):
        for d in dirs:
            p=Path(folder)/d
            if p.is_symlink():assert p.resolve(strict=True).is_relative_to(root)
        allfiles.update((Path(folder)/f).relative_to(root).as_posix() for f in files)
    assert allfiles==set(sums)|{'test/metadata/files.sha256'},(len(allfiles),len(sums),sorted(allfiles^set(sums))[:6])
    print('FILES',len(allfiles),'TRAIN',len(rows)-len(vids),'TEST',len(vids),flush=True)
    def validate_clip(v):
        r=vids[v]
        n=r['frames']
        assert ls(root/r['frames_dir'])=={f'{i:03d}.jpg' for i in range(n)}
        obj=read(root/r['annotation'])
        assert obj['视频编号']==v and obj['纳入评分']==r['scored']
        assert obj['异常类别']==r['classes'] and 'loitering' not in (r['classes'] or [])
        assert obj['完整事件标注']==r['detail_annotation'] and (root/r['detail_annotation']).exists()
        assert (root/obj['对象简表']).is_file()
        assert r['mask_version']=='reviewed_11' and obj['默认掩码']=='11类复核'
        flags=[]
        for path,key,prefix in [('mask','11类复核','reviewed'),('mask_official','官方','official')]:
            p=test/path
            fm=p/'test_frame_mask'/(v+'.npy')
            pm=p/'test_pixel_mask'/(v+'.npy')
            for field,file,zh in [('frame_mask',fm,'帧掩码'),('pixel_mask',pm,'像素掩码')]:
                s=str(file.relative_to(root))
                assert obj['掩码'][key][zh]==s==r[prefix+'_'+field]
                if path=='mask':assert r[field]==s
            frame=np.load(fm,allow_pickle=False)
            pix=np.load(pm,mmap_mode='r',allow_pickle=False)
            assert frame.shape==(n,) and pix.shape==(n,480,856) and np.isin(frame,[0,1]).all()
            assert int(np.count_nonzero(frame))==obj['掩码'][key]['阳性帧数']
            flags.append(frame.astype(bool))
            if full:
                for start in range(0,n,64):
                    assert np.array_equal(np.any(pix[start:start+64],axis=(1,2)),frame[start:start+64].astype(bool)),(v,start,path)
        rev,orig=flags
        assert not np.any(rev&~orig)
        return (v,n,int(rev.sum()),int(orig.sum()),int(rev.sum()) if r['scored'] else 0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        clips=list(pool.map(validate_clip,sorted(vids)))
    totals=tuple(map(sum,zip(*(row[1:] for row in clips))))
    assert totals==(40791,16791,17326,16169),totals
    diff={v:(a,b) for v,n,b,a,y in clips if a!=b}
    assert diff=={'03_0036':(216,0),'04_0010':(108,0),'04_0012':(343,132)}
    print('FRAMES reviewed official scored',totals,'CHANGES',diff,flush=True)
    def check(k):
        if full or not k.startswith(('train/videos/','test/videos/','test/frames/','test/mask/test_pixel_mask/','test/mask_official/test_pixel_mask/')):
            assert digest(root/k)==sums[k],k
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(check,sums))
    print('PASS', 'full SHA-256 + masks' if full else 'inventory + metadata + frame masks',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    verify(parser.parse_args().full)
