"""Compare clocks separately. Require equality of every raw file and non-timing field."""
from pathlib import Path
import sys
import hashlib
import json


def verify(roots):
    a, b = [json.loads((r/"receipt.json").read_bytes()) for r in roots]
    timing = [x.pop("clocks")["exported"] for x in (a,b)]
    if a!=b or len(a["sha256"])!=15:
        raise ValueError("receipt")
    for path,sha in a["sha256"].items():
        for root in roots:
            if hashlib.sha256((root/path).read_bytes()).hexdigest()!=sha:
                raise ValueError(path)
    return dict(status="PASS",execution=a["execution"],original=timing[0],replay=timing[1],
                additional_repeats=0,sha256=a["sha256"])


if __name__=="__main__":
    first,second,dest = map(Path,sys.argv[1:])
    result = verify([first,second])
    with dest.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result["status"],len(result["sha256"]))
