import os

step_hdfs = "/Users/anurag/.gemini/antigravity-ide/brain/28298b25-5abc-42c0-8514-765dce1b1dd9/.system_generated/steps/9/content.md"
step_openstack = "/Users/anurag/.gemini/antigravity-ide/brain/28298b25-5abc-42c0-8514-765dce1b1dd9/.system_generated/steps/13/content.md"

hdfs_dest = "data/HDFS/HDFS_2k.log"
openstack_dest = "data/OpenStack/OpenStack_2k.log"

os.makedirs("data/HDFS", exist_ok=True)
os.makedirs("data/OpenStack", exist_ok=True)


def extract_raw(step_path, dest_path):
    if not os.path.exists(step_path):
        print(f"Step file not found: {step_path}")
        return
    with open(step_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    raw_lines = []
    past_header = False
    for line in lines:
        if line.strip() == "---":
            past_header = True
            continue
        if past_header and line.strip():
            raw_lines.append(line)

    with open(dest_path, "w", encoding="utf-8") as f:
        f.writelines(raw_lines)
    print(f"Extracted {len(raw_lines)} lines to {dest_path}")


extract_raw(step_hdfs, hdfs_dest)
extract_raw(step_openstack, openstack_dest)
