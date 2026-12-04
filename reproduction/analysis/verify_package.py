"""Verify every deposited SHA-256 before replaying any analysis."""
import hashlib
from pathlib import Path
P=Path(__file__).resolve().parents[1]
def main():
    checked=0
    for line in (P/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        digest,name=line.split('  ',1);path=(P/name).resolve()
        if P not in path.parents:raise ValueError('Invalid manifest path')
        with path.open('rb') as source:
            actual=hashlib.file_digest(source,'sha256').hexdigest()
        if digest!=actual:raise ValueError('Checksum mismatch: '+name)
        checked+=1
    print(f'Verified {checked} files.')
if __name__=='__main__':main()
