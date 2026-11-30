"""Prepare the six public datasets using their supplied ten partitions."""
import hashlib
import json

import numpy as np
import torch

from .data import canonical_edges, load_planetoid
from .io import PROJECT, sha


SPECS = {"roman-empire": (22662, 300, 18, 32927), "amazon-ratings": (24492, 300, 5, 93050)}


DATASETS = {
    "roman-empire": (22662, 300, 18), "amazon-ratings": (24492, 300, 5),
    "cora": (2708, 1433, 7), "citeseer": (3327, 3703, 6),
    "pubmed": (19717, 500, 3),
    "actor": (7600, 932, 5),
}
GEOM_COMMIT = "1124af17444d7fd09686504ec46caa3f39f4f632"


def load_geom(name, folder):
    nodes, width, _ = DATASETS[name]
    x = torch.zeros(nodes, width)
    y = torch.full((nodes,), -1, dtype=torch.long)
    with (folder / "out1_node_feature_label.txt").open(encoding="utf-8") as stream:
        next(stream)
        for line in stream:
            node, features, label = line.rstrip("\r\n").split("\t")
            node = int(node)
            if not 0 <= node < nodes or y[node] >= 0:
                raise ValueError(f"Invalid or duplicate node {node}")
            values = np.fromstring(features, sep=",", dtype=np.int64)
            if name == "actor":
                x[node, values] = 1
            else:
                x[node] = torch.from_numpy(values)
            y[node] = int(label)
    edges = np.loadtxt(folder / "out1_graph_edges.txt", skiprows=1, dtype=np.int64)
    return x, y, canonical_edges(edges.T, nodes)


def prepare(name):
    folder = PROJECT / "data/raw" / name
    nodes, width, classes = DATASETS[name]
    if name in ("cora", "citeseer", "pubmed"):
        graph = load_planetoid(name, folder)
        x, y, edges = graph.x, graph.y, graph.edge_index
    else:
        x, y, edges = load_geom(name, folder)
    assert x.shape == (nodes, width) and torch.isfinite(x).all()
    assert torch.equal(y[y >= 0].unique(), torch.arange(classes))
    edges = torch.cat((edges, edges.flip(0)), dim=1)
    # Match the historical public loader's coalesced row-major edge order.
    edges = edges[:, (edges[0] * nodes + edges[1]).argsort()]
    splits, source_counts, excluded_unlabeled = [], [], []
    geom = "film" if name == "actor" else name
    for split in range(10):
        path = folder / f"{geom}_split_0.6_0.2_{split}.npz"
        with np.load(path, allow_pickle=False) as source:
            masks = np.stack([source[f"{part}_mask"] for part in ("train", "val", "test")])
        assert masks.shape == (3, nodes) and np.isin(masks, (0, 1)).all()
        assert (masks.sum(0) <= 1).all() and (masks.sum(1) > 0).all()
        source_counts.append(masks.sum(1).tolist())
        unknown = (y < 0).numpy()
        excluded_unlabeled.append(masks[:, unknown].sum(1).tolist())
        # Planetoid has unlabeled Citeseer isolates. Keep their graph nodes and
        # the source masks on disk, but exclude them from supervised probes.
        if masks[:, unknown].any() and name != "citeseer":
            raise ValueError(f"{name} split {split} contains an unlabeled node")
        masks[:, unknown] = 0
        assert (masks.sum(1) > 0).all()
        splits.append(torch.from_numpy(masks.astype(bool)))
    output = PROJECT / "data/prepared" / name
    output.mkdir(parents=True, exist_ok=True)
    torch.save(dict(x=x, edges=edges), output / "graph.pt")
    torch.save(dict(labels=y, masks=torch.stack(splits)), output / "evaluation.pt")
    metadata = dict(dataset=name, nodes=nodes, features=width, classes=classes,
                    directed_edges=edges.shape[1], split_source=f"Geom-GCN@{GEOM_COMMIT}",
                    graph_source=("Planetoid" if name != "actor" else f"Geom-GCN@{GEOM_COMMIT}"),
                    counts=[m.sum(1).tolist() for m in splits],
                    source_counts=source_counts, excluded_unlabeled=excluded_unlabeled,
                    raw_sha256={p.name: sha(p) for p in sorted(folder.iterdir())},
                    prepared_sha256={f: sha(output / f) for f in ("graph.pt", "evaluation.pt")})
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(name, x.shape, edges.shape[1], metadata["counts"][0], flush=True)




def prepare_heterophily_graphs():
    torch.set_num_threads(2)
    commit = 'a431395582e929d88271309716bea4fe24ce6318'
    for name,(n,d,c,e) in SPECS.items():
        raw=PROJECT/'data/raw'/name/(name.replace('-','_')+'.npz');raw.parent.mkdir(parents=True,exist_ok=True)
        url=f'https://raw.githubusercontent.com/yandex-research/heterophilous-graphs/{commit}/data/{raw.name}'
        with np.load(raw,allow_pickle=False) as f:
            x=f['node_features'].copy();y=f['node_labels'].copy();edges=f['edges'].copy()
            masks=np.stack([f[k].copy() for k in ('train_masks','val_masks','test_masks')],axis=1)
        assert x.shape==(n,d) and y.shape==(n,) and edges.shape==(e,2)
        assert np.isfinite(x).all() and np.array_equal(np.unique(y),np.arange(c))
        assert masks.shape==(10,3,n) and np.isin(masks,[0,1]).all()
        assert (masks.sum(axis=1)==1).all(), 'Masks must be disjoint and cover every node'
        assert edges.min()>=0 and edges.max()<n and not (edges[:,0]==edges[:,1]).any()
        codes=np.unique(np.concatenate([edges[:,0]*n+edges[:,1],edges[:,1]*n+edges[:,0]]))
        assert len(codes)==2*e, 'Unexpected duplicate/reversed raw edges; inspect before proceeding'
        output=PROJECT/'data/prepared'/name;output.mkdir(parents=True,exist_ok=True)
        if (output/'manifest.json').exists():
            old=json.loads((output/'manifest.json').read_text())
            assert old['raw_sha256']=={raw.name:sha(raw)}
            assert all(sha(output/k)==v for k,v in old['prepared_sha256'].items())
            print('VERIFIED EXISTING',name,flush=True);continue
        torch.save(dict(x=torch.from_numpy(x),edges=torch.from_numpy(np.stack([codes//n,codes%n]))),output/'graph.pt')
        torch.save(dict(labels=torch.from_numpy(y).long(),masks=torch.from_numpy(masks.astype(bool))),output/'evaluation.pt')
        split=[]
        for i in range(10):
            counts=masks[i].sum(axis=1).tolist()
            assert all(abs(counts[j]/n-r)<2/n for j,r in enumerate([.5,.25,.25]))
            split.append(dict(split=i,counts=counts,ratios=[v/n for v in counts],
                 mask_sha256=hashlib.sha256(masks[i].astype(np.uint8).tobytes()).hexdigest(),
                 partition_sha256={p:hashlib.sha256(masks[i,j].astype(np.uint8).tobytes()).hexdigest() for j,p in enumerate(['train','val','test'])}))
        meta=dict(dataset=name,nodes=n,features=d,classes=c,raw_undirected_edges=e,directed_edges=len(codes),
            graph_source=url,source_commit=commit,split_source='official embedded masks; NOT Geom-GCN',
            node_order='original npz row order, unchanged',feature_preprocessing='none',
            counts=[s['counts'] for s in split],splits=split,raw_sha256={raw.name:sha(raw)},
            prepared_sha256={k:sha(output/k) for k in ['graph.pt','evaluation.pt']})
        (output/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
        print('PREPARED',name,n,len(codes),split[0]['counts'],sha(raw),flush=True)
