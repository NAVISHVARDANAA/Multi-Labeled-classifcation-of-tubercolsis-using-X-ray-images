"""Download the publicly accessible Kaggle TB research archive without credentials.

This does not accept account agreements or establish production-use permission.
"""
import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

URL = 'https://www.kaggle.com/api/v1/datasets/download/tawsifurrahman/tuberculosis-tb-chest-xray-dataset'


def download(destination):
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination/'dataset.zip'
    if not archive.exists():
        partial = destination/'dataset.zip.part'
        with urllib.request.urlopen(URL, timeout=60) as response, partial.open('wb') as f:
            if response.headers.get('Content-Type', '').split(';')[0] not in ['application/zip', 'application/octet-stream']:
                raise ValueError('Endpoint did not return an archive; authentication or access may have changed.')
            while chunk := response.read(1024*1024):
                f.write(chunk)
        partial.rename(archive)
    raw = destination/'raw'
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            target = (raw/name).resolve()
            if not target.is_relative_to(raw.resolve()):
                raise ValueError('Unsafe archive path.')
        if z.testzip():
            raise ValueError('Archive CRC verification failed.')
        z.extractall(raw)
    print(json.dumps({'archive': str(archive), 'dataset': str(raw/'TB_Chest_Radiography_Database')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/tb-kaggle'))
    args = parser.parse_args()
    download(args.output)
