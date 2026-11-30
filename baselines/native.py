"""Thin training orchestration around pinned author model implementations."""
import importlib
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from types import ModuleType

import numpy as np
import torch
from torch.nn import functional as F

VENDOR = Path(__file__).resolve().parent / "vendor"


def file_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Native:
    def __init__(self, method, config, x, edges, device, cache):
        self.method, self.config, self.x, self.edges = method, config, x, edges
        self.device, self.cache = device, cache
        self.scheduler = None
        self.extra = {}
        self.random = np.random.RandomState(config["seed"])
        c = config["parameters"]
        self.args = SimpleNamespace(**c)
        if method == "GRACE":
            from torch_geometric.nn import GCNConv
            module = file_module("baseline_grace", VENDOR / method / "model.py")
            self.author = module
            activation = torch.nn.PReLU() if c["activation"] == "prelu" else F.relu
            self.model = module.Model(module.Encoder(x.shape[1], c["num_hidden"], activation,
                                      base_model=GCNConv, k=c["num_layers"]),
                                      c["num_hidden"], c["num_proj_hidden"], c["tau"])
            self.opt = torch.optim.Adam(self.model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"])
        elif method == "BGRL":
            source = VENDOR / method
            core = file_module("baseline_bgrl", source / "bgrl.py")
            models = file_module("baseline_bgrl_models", source / "models.py")
            predict = file_module("baseline_bgrl_predict", source / "predictors.py")
            schedule = file_module("baseline_bgrl_schedule", source / "scheduler.py")
            self.model = core.BGRL(models.GCN([x.shape[1], *c["layers"]], batchnorm=True),
                                   predict.MLP_Predictor(c["layers"][-1], c["layers"][-1], c["predictor_hidden"]))
            self.opt = torch.optim.AdamW(self.model.trainable_parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
            self.lr_schedule = schedule.CosineDecayScheduler(c["lr"], c["warmup"], config["epochs"])
            self.mm_schedule = schedule.CosineDecayScheduler(1-c["momentum"], 0, config["epochs"])
        elif method == "PolyGCL":
            sys.path.insert(0, str(VENDOR / method))
            # Author modules use generic absolute imports. Bind their own files
            # explicitly when multiple encoders are verified in one process.
            file_module("utils", VENDOR / method / "utils.py")
            file_module("ChebnetII_pro", VENDOR / method / "ChebnetII_pro.py")
            module = file_module("baseline_polygcl", VENDOR / method / "model.py")
            self.model = module.Model(x.shape[1], c["hidden"], c["K"], c["dprate"], c["dropout"], c["is_bns"], c["activation"])
            from baselines.polygcl import install_sparse_backend
            install_sparse_backend(self.model)
            groups = [dict(params=self.model.encoder.lin1.parameters(), lr=c["lr1"], weight_decay=c["wd1"]),
                      dict(params=self.model.disc.parameters(), lr=c["lr1"], weight_decay=c["wd1"]),
                      dict(params=self.model.encoder.prop1.parameters(), lr=c["lr"], weight_decay=c["wd"]),
                      dict(params=[self.model.alpha], lr=c["lr"], weight_decay=c["wd"]),
                      dict(params=[self.model.beta], lr=c["lr"], weight_decay=c["wd"])]
            self.opt = torch.optim.Adam(groups)
        elif method == "CCA-SSG":
            module = file_module("baseline_cca", VENDOR / method / "cca_model.py")
            self.model = module.CCA_SSG(x.shape[1], c["hidden"], c["hidden"], c["num_layers"], c["use_mlp"])
            self.opt = torch.optim.Adam(self.model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        elif method in ("GraphMAE", "GraphMAE2", "DGMAE"):
            sys.path.insert(0, str(VENDOR / method))
            if method == "GraphMAE2":
                utils = file_module("utils", VENDOR.parent / "graphmae2_utils.py")
                module = importlib.import_module("models")
            else:
                module = importlib.import_module("graphmae.models")
                utils = importlib.import_module("graphmae.utils")
            self.args.num_features, self.args.num_nodes = x.shape[1], len(x)
            self.model = module.build_model(self.args)
            self.opt = utils.create_optimizer(c["optimizer"], self.model, c["lr"], c["weight_decay"])
            if c["scheduler"]:
                self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                    self.opt, lr_lambda=lambda epoch: (1 + np.cos(epoch * np.pi / config["epochs"])) * 0.5)
            if method == "DGMAE":
                path = VENDOR / method / "training_step.py"
                if not path.is_file():
                    raise FileNotFoundError("Run python -m baselines.fetch DGMAE first")
                adapter = file_module("baseline_dgmae_step", path)
                self.dg_step = adapter.transductive if config["dataset"] in ("cora", "citeseer", "pubmed") else adapter.heterophily
        elif method == "GraphACL":
            sys.path.insert(0, str(VENDOR / method))
            self.hetero = config["dataset"] in ("actor", "roman-empire", "amazon-ratings")
            module = importlib.import_module("hete.model" if self.hetero else "homo.model")
            if self.hetero:
                self.model = module.Model(x.shape[1], c["hidden"], 2, c["sample_size"], c["tau"],
                                          moving_average_decay=c["momentum"], num_MLP=c["num_MLP"])
            else:
                self.model = module.Model(x.shape[1], c["hidden"], c["hidden"], c["num_layers"], c["tau"],
                                          moving_average_decay=c["momentum"], num_MLP=c["num_MLP"])
            self.opt = torch.optim.Adam(self.model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
            if self.hetero:
                neighbors = {}
                for a, b in edges.cpu().t().tolist():
                    neighbors.setdefault(a, []).append(b)
                self.extra["neighbors"] = neighbors
        elif method == "HLCL":
            self._build_hlcl()
        else:
            raise ValueError(method)
        self.model.to(device)
        if method in ("CCA-SSG", "GraphMAE", "GraphMAE2", "GraphACL", "DGMAE"):
            # GraphACL's heterophilous author loader uses a raw NetworkX graph;
            # unlike its homophilous entry, it does not insert self-loops.
            self.graph = self.dgl_graph(edges, self_loops=not (method == "GraphACL" and self.hetero))
            if method == "DGMAE":
                import dgl.sparse as dsp
                self.dg_identity = dsp.identity((len(x), len(x)), device=device)

    def dgl_graph(self, edges, self_loops=True):
        import dgl
        graph = dgl.graph((edges[0], edges[1]), num_nodes=len(self.x), device=self.device)
        return dgl.add_self_loop(dgl.remove_self_loop(graph)) if self_loops else graph

    def views(self, edge_rate, feature_rate):
        keep = torch.bernoulli(torch.full((self.edges.shape[1],), 1 - edge_rate, device=self.device)).bool()
        features = self.x.clone()
        features[:, torch.rand(self.x.shape[1], device=self.device) < feature_rate] = 0
        return features, self.edges[:, keep]

    def step(self, epoch):
        c, name = self.config["parameters"], self.method
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        if name == "GRACE":
            from torch_geometric.utils import dropout_adj
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(100000 + self.config["seed"] * 10000 + epoch)
                e1 = dropout_adj(self.edges.cpu(), p=c["drop_edge_rate_1"])[0].to(self.device)
                e2 = dropout_adj(self.edges.cpu(), p=c["drop_edge_rate_2"])[0].to(self.device)
                x1 = self.author.drop_feature(self.x.cpu(), c["drop_feature_rate_1"]).to(self.device)
                x2 = self.author.drop_feature(self.x.cpu(), c["drop_feature_rate_2"]).to(self.device)
            loss = self.model.loss(self.model(x1, e1), self.model(x2, e2), batch_size=256)
        elif name == "PolyGCL":
            order = torch.from_numpy(self.random.permutation(len(self.x))).to(self.device)
            targets = torch.cat((torch.ones(2 * len(self.x), device=self.device), torch.zeros(2 * len(self.x), device=self.device)))
            loss = F.binary_cross_entropy_with_logits(self.model(self.edges, self.x, self.x[order]), targets)
        elif name == "CCA-SSG":
            x1, e1 = self.views(c["edge_drop"], c["feature_drop"])
            x2, e2 = self.views(c["edge_drop"], c["feature_drop"])
            z1, z2 = self.model(self.dgl_graph(e1), x1, self.dgl_graph(e2), x2)
            corr, first, second = z1.T @ z2 / len(z1), z1.T @ z1 / len(z1), z2.T @ z2 / len(z1)
            eye = torch.eye(z1.shape[1], device=self.device)
            loss = -corr.diag().sum() + c["decorrelation_weight"] * ((eye-first).square().sum() + (eye-second).square().sum())
        elif name == "BGRL":
            from torch_geometric.data import Data
            lr = self.lr_schedule.get(epoch)
            for group in self.opt.param_groups:
                group["lr"] = lr
            x1, e1 = self.views(c["edge_drop"], c["feature_drop"])
            x2, e2 = self.views(c["edge_drop"], c["feature_drop"])
            a, b = Data(x=x1, edge_index=e1), Data(x=x2, edge_index=e2)
            q1, t2 = self.model(a, b)
            q2, t1 = self.model(b, a)
            loss = 2 - F.cosine_similarity(q1, t2).mean() - F.cosine_similarity(q2, t1).mean()
        elif name == "GraphMAE":
            loss, _ = self.model(self.graph, self.x)
        elif name == "GraphMAE2":
            loss = self.model(self.graph, self.x, targets=torch.arange(len(self.x), device=self.device))
        elif name == "DGMAE":
            loss = self.dg_step(self.model, self.args, self.graph, self.x, self.opt,
                                self.scheduler, self.device, len(self.x), self.dg_identity)
            return float(loss.detach())
        elif name == "GraphACL":
            if self.hetero:
                loss, self.last_embeddings = self.model(self.graph, self.x, self.extra["neighbors"], device=self.device)
            else:
                loss = self.model(self.graph, self.x)
        elif name == "HLCL":
            update = epoch >= c["per_epoch"] and epoch % c["per_epoch"] == 0
            value = self.hlcl_train(self.args, self.subgraphs, self.model, self.contrast, self.opt, self.device, update)
            if update:
                value, self.subgraphs = value
                self.subgraphs = self.hlcl_utils.create_neg_mask(self.args, self.subgraphs, self.device)
            return float(value)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite unlabeled loss")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):
            raise FloatingPointError("Nonfinite gradient")
        self.opt.step()
        if name == "BGRL":
            self.model.update_target_network(float(1 - self.mm_schedule.get(epoch)))
        if name == "GraphACL":
            self.model.update_moving_average()
        if self.scheduler:
            self.scheduler.step()
        return float(loss.detach())

    @torch.no_grad()
    def embeddings(self):
        self.model.eval()
        name = self.method
        if name == "GRACE":
            return self.model.encoder(self.x, self.edges).cpu()
        if name == "PolyGCL":
            return self.model.get_embedding(self.edges, self.x).cpu()
        if name == "BGRL":
            from torch_geometric.data import Data
            return self.model.online_encoder(Data(x=self.x, edge_index=self.edges)).cpu()
        if name == "CCA-SSG":
            return self.model.get_embedding(self.graph, self.x).cpu()
        if name in ("GraphMAE", "GraphMAE2", "DGMAE"):
            return self.model.embed(self.graph, self.x).cpu()
        if name == "GraphACL":
            if self.hetero:
                # The author's heterophilous entry returns the final training forward representation.
                return self.last_embeddings.detach().cpu()
            return self.model.get_embedding(self.graph, self.x).cpu()
        result = torch.empty((len(self.x), self.config["parameters"]["hidden"]))
        for part in self.subgraphs:
            z, *_ = self.model(self.args, part, edges=False)
            result[part.original_id.cpu()] = z.cpu()
        return result

    def _build_hlcl(self):
        sys.path.insert(0, str(VENDOR / "HLCL"))
        package = ModuleType("HLCL")
        package.__path__ = [str(VENDOR / "HLCL/HLCL")]
        sys.modules["HLCL"] = package
        import GCL.augmentors as A
        import GCL.losses as L
        from torch_geometric.data import Data
        from torch_geometric.loader import ClusterData, ClusterLoader
        from HLCL.models import HLCLConv, Encoder, DualBranchContrast
        from HLCL import utils
        c = self.config["parameters"]
        self.hlcl_utils = utils
        aug = lambda: A.Compose([A.EdgeRemoving(pe=c["aug1"]), A.FeatureMasking(pf=c["aug2"])])
        aug3, aug4 = utils.aug_choice(self.args)
        self.model = Encoder(HLCLConv(self.x.shape[1], c["hidden"], activation=torch.nn.ReLU,
                                      num_layers=c["num_layer"]), (aug(), aug(), aug3, aug4), c["hidden"], c["hidden"]).to(self.device)
        self.contrast = DualBranchContrast(loss=L.InfoNCE(tau=0.2), mode="L2L", intraview_negs=c["intraview_negs"])
        self.opt = torch.optim.Adam(self.model.parameters(), lr=c["pre_learning_rate"], weight_decay=5e-5)
        data = Data(x=self.x.cpu(), edge_index=self.edges.cpu(), original_id=torch.arange(len(self.x)))
        if c["num_parts"] == 1:
            # A single partition is the unchanged full graph. Some METIS builds
            # crash on a request for one part; avoid invoking that no-op partition.
            loader = [data]
        else:
            clusters = ClusterData(data, num_parts=c["num_parts"], save_dir=str(self.cache))
            loader = ClusterLoader(clusters, batch_size=c["cluster_batch_size"], shuffle=True, num_workers=0)
        self.subgraphs = [utils.edge_create(self.args, part.to(self.device), self.device) for part in loader]
        self.subgraphs = utils.create_neg_mask(self.args, self.subgraphs, self.device)
        path = VENDOR / "HLCL/training_step.py"
        if not path.is_file():
            raise FileNotFoundError("Run python -m baselines.fetch HLCL first")
        self.hlcl_train = file_module("baseline_hlcl_step", path).train
