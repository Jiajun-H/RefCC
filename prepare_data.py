"""Download and prepare the public inputs for the six fixed-split experiments."""
import torch

from refcc.download import main as download
from refcc.io import PROJECT, read_json, sha
from refcc.preparation import prepare, prepare_heterophily_graphs


def main():
    download()
    torch.set_num_threads(4)
    for dataset in ("cora", "citeseer", "pubmed", "actor"):
        folder = PROJECT / "data/prepared" / dataset
        if (folder / "manifest.json").exists():
            expected = read_json(folder / "manifest.json")["prepared_sha256"]
            if any(sha(folder / name) != digest for name, digest in expected.items()):
                raise ValueError(f"Prepared files differ: {dataset}")
        else:
            prepare(dataset)
    prepare_heterophily_graphs()


if __name__ == "__main__":
    main()
