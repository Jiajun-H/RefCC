# Datasets and fixed partitions

From the repository root, run:

```sh
python prepare_data.py
```

The downloader uses pinned public URLs and validates each SHA-256 checksum. See [the download manifest](sources.json) for every file and revision. Preprocessing creates `graph.pt`, `evaluation.pt` and a local manifest per dataset in `data/prepared/`.

| Dataset | Graph source | Ten fixed splits |
| --- | --- | --- |
| Cora, CiteSeer, PubMed | [Planetoid](https://github.com/kimiyoung/planetoid/tree/af6abf468a772cc055bec88c52e4d6f51b7c37e3/data) | [Geom-GCN published masks](https://github.com/bingzhewei/geom-gcn/tree/1124af17444d7fd09686504ec46caa3f39f4f632/splits) |
| Actor | [Geom-GCN Film graph](https://github.com/bingzhewei/geom-gcn/tree/1124af17444d7fd09686504ec46caa3f39f4f632/new_data/film) | Geom-GCN Film masks from the same revision |
| Roman-empire, Amazon-ratings | [Yandex heterophilous graphs](https://github.com/yandex-research/heterophilous-graphs/tree/a431395582e929d88271309716bea4fe24ce6318/data) | The masks embedded in the original archives |

The preparation code preserves the original node order and constructs a coalesced bidirectional edge list. CiteSeer's unlabeled isolates stay in the graph and are excluded from supervised masks. The published masks determine the partitions, so no random splitting is needed. The training seeds affect optimization and masking, independently of the fixed partitions.
