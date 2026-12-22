"""Download the original public Kaggle archive; fail clearly if authentication is needed."""
import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination', default='data/HAM10000')
    args = p.parse_args()
    destination = Path(args.destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / 'ham10000.zip'
    partial = archive.with_suffix('.part')
    url = 'https://www.kaggle.com/api/v1/datasets/download/kmader/skin-cancer-mnist-ham10000'
    if not archive.exists():
        print('Downloading HAM10000 from Kaggle (several GB); no alternate dataset will be used.', flush=True)
        with urllib.request.urlopen(url, timeout=120) as response, partial.open('wb') as output:
            if 'zip' not in response.headers.get('Content-Type', '') and 'octet-stream' not in response.headers.get('Content-Type', ''):
                raise RuntimeError('Kaggle did not return an archive. Download manually using the README.')
            shutil.copyfileobj(response, output, length=1024 * 1024)
        partial.replace(archive)
    if not zipfile.is_zipfile(archive):
        raise RuntimeError('Downloaded file is not a ZIP. Kaggle may require sign-in; see README.')
    with zipfile.ZipFile(archive) as z:
        entries = [i for i in z.infolist() if Path(i.filename).name == 'HAM10000_metadata.csv'
                   or Path(i.filename).suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        for info in entries:
            target = (destination / info.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError('Unsafe archive path')
            z.extract(info, destination)
    print(f'Extracted to {destination}. Run the audit before training.', flush=True)


if __name__ == '__main__':
    main()
