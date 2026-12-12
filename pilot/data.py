from pathlib import Path
import json
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
SOURCES = {
    "fleet": "Lucasgitguy-co/fleet-clean-tags/resolve/9640657fd31f3011106977dc1f15f9188dc53724/data",
    "notation": "hasanchadaram/dictation-cleanup/resolve/ff1515c87889395787f6b79153e716a4bc8082ca/notation-v3",
    "kanso": "BuilderHelm/Kanso-Dictation-Bench-v1/resolve/f9aff97553f0db5152a8c2f4b3a07ac6c8f02bd1",
}
COMPETITORS = ["stock-1.7b", "stock-4b", "koi-1.0", "satori-1.0"]


def rows(dataset, name, *, fleet_language="en"):
    path = CACHE / dataset / (name + ".jsonl")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{SOURCES[dataset]}/{name}.jsonl"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        data.decode("utf-8")
        path.write_bytes(data)
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                if dataset != "fleet" or row["lang"] == fleet_language:
                    yield row


def pairs(dataset, split, *, fleet_language="en"):
    for row in rows(dataset, split, fleet_language=fleet_language):
        if dataset == "fleet":
            yield " ".join(row["words"]), row["clean"], row["part"]
        elif dataset == "notation":
            raw, target = row["messages"]
            yield raw["content"], target["content"], "all"
        else:
            yield row["input"], row["reference"], row["category"]


if __name__ == "__main__":
    for dataset in ("fleet", "notation"):
        for split in ("train", "validation", "test"):
            print(dataset, split, sum(1 for _ in rows(dataset, split)))
    for name in ["data/test"] + ["results/" + key for key in COMPETITORS]:
        print(name, sum(1 for _ in rows("kanso", name)))
