"""Fetch the two external artefacts that are not redistributed here.

1. class_p48_7077.npy -- the 7,077-line class of P48p.  It is part of the
   supplementary data of Yang et al. (arXiv:2609.35051), hosted at
       github.com/Oxelra-AI/Qiushi-Engine-Kissing-Number-Research
   That repository carries no explicit licence, so we download it and do not
   redistribute it here.

2. capdirs_{9,10,11,13,14,15}.npz -- the tail direction systems for dimensions
   57-63, from github.com/alexlegeartis/KissingNumbers (MIT).  A copy is shipped
   in data/tails/ for convenience; this script re-fetches them for checking.

Every download is checked against a SHA-256 recorded below.

usage: python code/fetch_data.py [--tails-to data/tails]
"""
import hashlib, os, sys, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "data", "external")

QIUSHI = ("https://raw.githubusercontent.com/Oxelra-AI/"
          "Qiushi-Engine-Kissing-Number-Research/main/constructions/p48/data/")
ALEX = ("https://raw.githubusercontent.com/alexlegeartis/KissingNumbers/main/"
        "verifications/improved/dim49-63-p48-caps/data/")

CLASS = ("class_p48_7077.npy", QIUSHI + "class_p48_7077.npy",
         "d2a5af9d30cb3cc8db675c0c480ad3e990e4e8b1b846995b31dc7aca303f7fbe")

TAILS = [(f"capdirs_{k}.npz", ALEX + f"capdirs_{k}.npz", h) for k, h in [
    (9,  "c5a711ad2f02482b3af198896dfe74dc2a3ab07bf0bf66e4d80b9758584ef653"),
    (10, "bc4d17399173208c664700e5a97ff6e8b04ffe54b72b5ce20a54c951e9e8015c"),
    (11, "62e21350d0f62718a16a012b8932caf9c5cb16db4f2bd00e99c8f5934e18ba62"),
    (13, "9c6b79689b052545e09c5e0f178be1e653b8002ceb5fc510bb4284d61012ba14"),
    (14, "81f6283a3545098cb55a67a244fff536d67cd8fd2758d23d39787d01c45a5889"),
    (15, "43fcb5b5444f97bc2c8eee6ff17bf3eb4c8c1e83463c50c578a4c0c1f4f6c422"),
]]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get(name, url, digest, dest):
    out = os.path.join(dest, name)
    if os.path.exists(out) and sha256(out) == digest:
        print(f"  {name}: present and verified")
        return True
    print(f"  {name}: downloading")
    urllib.request.urlretrieve(url, out)
    ok = sha256(out) == digest
    print(f"  {name}: {'verified' if ok else 'CHECKSUM MISMATCH'}")
    return ok


def main(tails_to=None):
    os.makedirs(EXT, exist_ok=True)
    ok = True
    print("external artefacts:")
    ok &= get(*CLASS, dest=EXT)
    if tails_to:
        os.makedirs(tails_to, exist_ok=True)
        for name, url, digest in TAILS:
            ok &= get(name, url, digest, tails_to)
    return 0 if ok else 1


if __name__ == "__main__":
    tails = None
    if "--tails-to" in sys.argv:
        tails = sys.argv[sys.argv.index("--tails-to") + 1]
    sys.exit(main(tails))
