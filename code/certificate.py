"""Write a single certificate log for the whole table.

Runs the same exact checks as code/verify.py, for every (family, class) pair claimed in
results/verified.json, and writes them in one file so that a reader does not have to trust the
numbers in the paper or in README.md: results/certificate.txt records, for each dimension, the
class size, the number of isometries checked, the exact union size and the final count.

usage: python code/certificate.py [--out results/certificate.txt]
"""
import argparse, hashlib, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import liftlib as L
import verify as V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(L.ROOT, "results", "certificate.txt"))
    a = ap.parse_args()

    G = L.load_gram()
    cls = L.load_class(grown=True)
    norms, worst = V.check_class(cls, G)
    def sha(path):
        return hashlib.sha256(open(path, "rb").read()).hexdigest()

    patch = os.path.join(L.ROOT, "data", "class_patch.json")
    verified_path = os.path.join(L.ROOT, "results", "verified.json")
    lines = [f"certificate for kissing49-61",
             f"class: {len(cls)} lines, norms {sorted(norms)}, "
             f"max |<c,c'>| = {worst}, distinct: yes",
             f"formula: N = 52416000 + 2S + 2t",
             f"sha256(data/class_patch.json)   = {sha(patch)}",
             f"sha256(results/verified.json)   = {sha(verified_path)}",
             f"written: {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]

    verified = json.load(open(os.path.join(L.ROOT, "results", "verified.json")))
    ok = True
    for t in sorted((int(k) for k in verified), key=int):
        fam = L.load_family(os.path.join(L.ROOT, verified[str(t)]["family"]))
        isom = fam[:t]
        assert all(L.isometry_ok(m, G) for m in isom), f"t={t}: not an isometry"
        S = L.union_size(isom, cls)
        N = L.count(t, S)
        match = (S == verified[str(t)]["S"] and N == verified[str(t)]["N"])
        ok &= match
        lines.append(f"t={t:4d}  isometries {len(isom):4d} ok  S={S:8d}  N={N:12,d}  "
                     f"{'matches results/verified.json' if match else 'MISMATCH'}")
        print(lines[-1], flush=True)
    lines.append("")
    lines.append("all entries match" if ok else "MISMATCHES PRESENT")
    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"wrote {a.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
