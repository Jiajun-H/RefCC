"""Prepare callable adapters from locally fetched and hash-checked author code."""
import ast
from pathlib import Path


def author_function(path, name):
    source = path.read_text(encoding="utf-8")
    return next(node for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == name)


def dgmae_step(path, name):
    fn = author_function(path, "pretrain")
    loop = next(node for node in fn.body if isinstance(node, ast.For))
    operations = []
    for statement in loop.body:
        if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Attribute)
                and statement.value.func.attr == "set_description"):
            break
        operations.append(statement)
    header = f"def {name}(model, args, graph, x, optimizer, scheduler, device, num_nodes, I):\n"
    return header + "\n".join("    " + line for line in ast.unparse(operations).splitlines()) + "\n    return loss\n"


def prepare_adapter(method, folder):
    if method == "HLCL":
        code = ast.unparse(author_function(folder / "HLCL.py", "train")) + "\n"
    elif method == "DGMAE":
        code = ("import torch\nfrom graphmae.models.loss_func import sce_loss\n"
                "from graphmae.utils import drop_edge_weighted, gen_normalized_adjs, heterophily_highfilter_sp\n\n\n")
        code += dgmae_step(folder / "main_transductive.py", "transductive")
        code += "\n\n" + dgmae_step(folder / "main_cl.py", "heterophily")
    else:
        return
    (folder / "training_step.py").write_text(code, encoding="utf-8")
