import os
import urllib.request

HDFS_URL = "https://raw.githubusercontent.com/logpai/loghub/master/HDFS/HDFS_2k.log"
OPENSTACK_URL = "https://raw.githubusercontent.com/logpai/loghub/master/OpenStack/OpenStack_2k.log"

HDFS_DEST = "data/HDFS/HDFS_2k.log"
OPENSTACK_DEST = "data/OpenStack/OpenStack_2k.log"


def fetch_url(url: str, timeout: int = 15) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def populate_from_step_or_fetch(url: str, step_file: str, dest: str):
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    # First try fetching directly
    try:
        print(f"[*] Fetching {url}...")
        content = fetch_url(url)
        with open(dest, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"[+] Saved {dest} ({len(content.splitlines())} lines)")
        return
    except Exception as e:
        print(f"[!] Direct fetch failed: {e}")

    # Fallback to step content file if available
    if os.path.exists(step_file):
        print(f"[*] Extracting log lines from step file: {step_file}")
        log_lines = []
        with open(step_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
            # Skip header lines until '---'
            content_start = False
            for line in lines:
                if line.strip() == "---":
                    content_start = True
                    continue
                if content_start and line.strip():
                    log_lines.append(line)

        with open(dest, "w", encoding="utf-8") as f:
            f.writelines(log_lines)
        print(f"[+] Saved {dest} ({len(log_lines)} lines)")


def main():
    step_hdfs = "/Users/anurag/.gemini/antigravity-ide/brain/28298b25-5abc-42c0-8514-765dce1b1dd9/.system_generated/steps/9/content.md"
    step_openstack = "/Users/anurag/.gemini/antigravity-ide/brain/28298b25-5abc-42c0-8514-765dce1b1dd9/.system_generated/steps/13/content.md"

    populate_from_step_or_fetch(HDFS_URL, step_hdfs, HDFS_DEST)
    populate_from_step_or_fetch(OPENSTACK_URL, step_openstack, OPENSTACK_DEST)


if __name__ == "__main__":
    main()
