import os, re, glob

def find_last_md_table(text: str):
    # 找最后一段以 | 开头的 markdown table
    blocks = re.findall(r"(\|.*\n\|[-:| ]+\n(?:\|.*\n)+)", text, flags=re.M)
    return blocks[-1] if blocks else None

def parse_table(table: str):
    lines = [l.strip() for l in table.strip().splitlines()]
    header = [x.strip() for x in lines[0].split("|")[1:-1]]
    rows = []
    for l in lines[2:]:
        cols = [x.strip() for x in l.split("|")[1:-1]]
        if len(cols) == len(header):
            rows.append(dict(zip(header, cols)))
    return header, rows

def main(base_dir):
    cls_dirs = sorted([d for d in glob.glob(os.path.join(base_dir, "*")) if os.path.isdir(d)])
    summary = []
    for d in cls_dirs:
        fp = os.path.join(d, "stdout.txt")
        if not os.path.exists(fp):
            continue
        txt = open(fp, "r", errors="ignore").read()
        tab = find_last_md_table(txt)
        if not tab:
            continue
        header, rows = parse_table(tab)
        # 优先找 Avg 行，否则找 Name=该目录名
        pick = None
        for r in rows:
            if r.get("Name") == "Avg":
                pick = r
        if pick is None:
            for r in rows:
                if r.get("Name") == os.path.basename(d):
                    pick = r
        if pick is None and rows:
            pick = rows[-1]
        if pick:
            pick["_class_dir"] = os.path.basename(d)
            summary.append(pick)

    if not summary:
        print("No summary found.")
        return

    # 打印成一个表
    keys = [k for k in summary[0].keys() if k != "_class_dir"]
    keys = ["_class_dir"] + keys
    print(" | ".join(keys))
    print(" | ".join(["---"] * len(keys)))
    for r in summary:
        print(" | ".join(str(r.get(k, "")) for k in keys))

if __name__ == "__main__":
    import sys
    main(sys.argv[1])
