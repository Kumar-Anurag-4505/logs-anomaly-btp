import os
import urllib.request

HDFS_URL = "https://raw.githubusercontent.com/logpai/loghub/master/HDFS/HDFS_2k.log"
OPENSTACK_URL = "https://raw.githubusercontent.com/logpai/loghub/master/OpenStack/OpenStack_2k.log"

HDFS_DEST = "data/HDFS/HDFS_2k.log"
OPENSTACK_DEST = "data/OpenStack/OpenStack_2k.log"


def download_file(url: str, dest: str):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        print(f"[*] File already exists at {dest}")
        return

    print(f"[*] Downloading {url} -> {dest} ...")
    urllib.request.urlretrieve(url, dest)
    print(f"[+] Successfully downloaded {dest}")


def main():
    download_file(HDFS_URL, HDFS_DEST)
    download_file(OPENSTACK_URL, OPENSTACK_DEST)


if __name__ == "__main__":
    main()
