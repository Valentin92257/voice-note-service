"""Check both GigaAM outputs on the positive cases with lost phones."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report import CASES, normalize_phone_words, read_jsonl, tokenize
from recognizer_entry import GigaAMRecognizer


def main(output):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = GigaAMRecognizer(None)
    checks = []
    for row in sorted(read_jsonl(output/"cases.jsonl"), key=lambda row: row["id"]):
        if row["expected_crm"] != "saved":
            continue
        ref = CASES[row["id"]]
        phone = ref["expected_fields"]["lead"]
        delivered = normalize_phone_words(tokenize(row["transcript"]))
        if phone in delivered:
            continue
        results = model.decode(str(Path("/dataset")/ref["audio"]))
        check = {"id": row["id"], **{head: phone in normalize_phone_words(tokenize(text))
                                     for head, text in results.items()}}
        checks.append(check)
        print(json.dumps(check), flush=True)
    (output/"phone-output-diagnostic.json").write_text(json.dumps(checks, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
