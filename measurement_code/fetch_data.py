"""
Download the data release accompanying the OC-kink paper and unpack it
into data/ next to this code directory (../data).

Usage: python fetch_data.py
"""
import os
import sys
import tarfile
import urllib.request

# TODO: fill in once the Zenodo record is minted
ZENODO_URL = ('https://zenodo.org/records/XXXXXXX/files/'
              'oc_kink_data_v1.tar.gz')

if 'XXXXXXX' in ZENODO_URL:
    sys.exit('fetch_data: the Zenodo DOI has not been filled in yet')
os.chdir(os.path.dirname(os.path.abspath(__file__)))
tarball = os.path.join('..', os.path.basename(ZENODO_URL))
if not os.path.exists(tarball):
    print(f'fetch_data: downloading {ZENODO_URL} ...')
    urllib.request.urlretrieve(ZENODO_URL, tarball)
with tarfile.open(tarball) as tar:
    tar.extractall('..', filter='data')
print('fetch_data: done, now run rrl_map.py and then paper_figs.py')
