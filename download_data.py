"""Download the public raw files listed in data_files.csv into the data folder (PARITY_DATA, default data/) and unpack them.
usage: download_data.py [--check] [NAME ...]
Without arguments, all files are downloaded; files that are already present with the expected checksum are skipped. NAME selects the files whose path contains NAME.
--check downloads nothing and only compares the files that are present with the checksums."""
import csv, glob, hashlib, os, shutil, sys, time, urllib.request, zipfile, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.environ.get('PARITY_DATA') or os.path.join(HERE, 'data')
HEAD = 9_000_000                                                          # bytes used of the compressed file of the Ventilation Meter (305 MB in full)

def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()

def fetch(url, path, first=None):
    for k in range(5):
        try:
            q = urllib.request.Request(url, headers={'Range': f'bytes=0-{first}'} if first else {})
            with urllib.request.urlopen(q, timeout=120) as r, open(path + '.part', 'wb') as f:
                if first: f.write(r.read(first + 1))
                else: shutil.copyfileobj(r, f, 1 << 20)
            os.replace(path + '.part', path); return
        except OSError as e:
            if k == 4: raise
            print(f'  {e}; next attempt in {10 * 2 ** k} s', flush=True); time.sleep(10 * 2 ** k)

def head(path):
    """first complete lines of a gzip file that was downloaded in part"""
    t = zlib.decompressobj(31).decompress(open(path, 'rb').read()); open(path, 'wb').write(t[:t.rfind(b'\n') + 1])

def unpack(path, folder):
    if os.path.isdir(folder) and os.listdir(folder): return
    with zipfile.ZipFile(path) as z: z.extractall(folder)
    for q in glob.glob(os.path.join(folder, 'PRSA2017_Data_*.zip')):      # the Beijing file contains a second archive
        with zipfile.ZipFile(q) as z: z.extractall(os.path.join(folder, 'in'))

if __name__ == '__main__':
    check = '--check' in sys.argv; names = [a for a in sys.argv[1:] if a != '--check']; bad = []; n = 0
    for r in csv.DictReader(open(os.path.join(HERE, 'data_files.csv'), newline='', encoding='utf-8')):
        if names and not any(a in r['file'] for a in names): continue
        p = os.path.join(DATA, r['file']); n += 1
        if not (os.path.exists(p) and md5(p) == r['md5']):
            if check: bad.append((r['file'], 'different' if os.path.exists(p) else 'missing')); continue
            print(f"{r['file']} ({int(r['bytes']) / 1e6:.1f} MB)", flush=True); os.makedirs(os.path.dirname(p) or '.', exist_ok=True)
            if r['file'] == 'kipsala_head.csv': fetch(r['url'], p, HEAD); head(p)
            else: fetch(r['url'], p)
            if md5(p) != r['md5']: bad.append((r['file'], 'checksum differs from the file used in the paper'))
        if r['unpack_to'] and not check: unpack(p, os.path.join(DATA, r['unpack_to']))
    print(f'{n} files,', 'all as in the paper' if not bad else f'{len(bad)} to check:'); [print('  ', *b) for b in bad]; sys.exit(bool(bad))
