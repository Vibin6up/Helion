"""Independent historical audit, not a benchmark or a pass gate for future code.

Use clean snapshots of the two revisions and trusted Python dependencies.
Default mode uses the standard library. --cpu adds PyTorch/NumPy checks.
"""
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HELION = "24c941f91cf91fbe943df821bdb7c20e3e05e909"
SOLIS = "fb580899dd1ec847d58b7235bf784e0b571e476a"
FILES = {
    "H/benchmarks/f3_showdown.py": "40990d00ca3a2437b097bcd41805d26e9cda8762e20b84c13429f41c3f3d3789",
    "H/README.md": "734ff41727edc56fca747cbffa8044ffb800900299258bf6b3472442116f43bc",
    "H/RESULTS.md": "176a055eb71febbb9ed74691db08610f8471837a59053cae7c09b746cf649545",
    "H/TRAINING_LOG.md": "807673e6c48d529f082e170fe7e7fb5888ba9143049f92ad8c523dabfd8655ed",
    "H/pyproject.toml": "6c998e5a7370da9db600cc02a7eec177d4b8b099960a061bf25c9d86f18dcc07",
    "H/benchmarks/p4_rsi_closed_loop.py": "8b5da75b5e44e4da2399b78e8458ee796c053921f8ae976fe4a413354798f5be",
    "H/benchmarks/path_b_qwen_sidecar.py": "6f0c2ff8ca472e4ebd77a3dee8b7261f95c10154398db0b93f5ea809eb67311f",
    "H/benchmarks/p1_extrap_and_factorization.py": "aeb6022e40c24f2ac68fddba5cdd350073d4a1e088979221cab0c62ee1d445d3",
    "H/benchmarks/path_b_tier3_collapse_control.py": "c8f2529573eb6dfe36814e8851864cbfaff30f23b48b7f402d90351202378203",
    "H/benchmarks/p3_solis_multich_1000.py": "7a191bd42914d19c6e57e0cd000dd9085e844c8993579ac604369c5f5d4a3295",
    "H/benchmarks/p1_entity_solis_eval.py": "6c9306e573b1eb73c80e51955275a8b0cd714b848075774b227c67de9fa1c3d2",
    "H/benchmarks/g3_live_s2_dryrun.py": "a3c78328c9c840c42efd8bf51a826e7c8c31dff8e559154c79245f59ca978d66",
    "H/helion/qwen_sidecar.py": "b128b96c86e194fcc2cf0a13e9d624e2bf159edf92240e41318aa1904f50a940",
    "H/helion/english_lm.py": "eadfc1e2a0f92f7f7124e68a53022834bc4ce4166b51b587f4d02690054b5ada",
    "H/helion/solis_bank.py": "9248fd675aa62cacf8ea03e083c33ca31ddf6180e62971412f9f548afa6535eb",
    "H/helion/dag.py": "afca04ebc5244a19ba3b647e785450b1103c84f74181b395ca281982bf4d39ed",
    "H/discord_lab.py": "d124a1e0265160666d020e386cfb183ab7a69aa56e50d34642b027e688a21f5c",
    "H/tests/test_n036_suite.py": "3f96367986f8002411726cd57490564593ff42608fb088944a37e48b997a2bcb",
    "H/tests/test_f1_kernels.py": "d98ff4518cbd4cb5a32aa9d482b2f394501dc6f5af82e4c4a12885b606fe4cea",
    "H/experiments/dag.jsonl": "fe26268787d067f7feb13c9af7994996a4473ca1cb7b89cae56a2a978ce4bc34",
    "H/results/path_b/path_b_qwen_sidecar.json": "88ada2819c98c5a0c3f892c590cc6ff07f9004439cbd04dae69f8fb09ea87159",
    "H/results/path_b/path_b_tier3_collapse_control.json": "118b10e30a2b7bb5af3b444077f0d07b42460aca8ebe7f974ce8b4695f472129",
    "H/results/p4/p4_rsi_closed_loop.json": "e1b4bcdad5669e620645abfda958972baad47ffdff8783274b8accf6177dddb2",
    "H/results/f1/residency_bench_v2.json": "65390498137a40c22d2275a9f62eca6da4090789cee8ced0c0f9fb520fe62ebb",
    "H/results/m3/ncu_m3_verified.json": "cba5e8a00c501c6c45109e96bc718350316f82358e9368cee3f3c62294d1ab30",
    "H/results/m3/ncu_m3_s2_64k_K16.csv": "b1d076563b322b70c1bbd3b71bf4a4b851620b43a3cc8ffcd318c1d3d79aa666",
    "H/results/p3/p3_multich_1000ep.json": "e55a99f76d0b99dd7cb61ae05b523f79a96a1b86560e39e9b161d611813af7e5",
    "H/results/p1/p1_s2_3m_solis_entity_qa.json": "2a7122e91920ad5d30ad0280ffe83ce30b2c300253ff06c491a92a7276cb4e28",
    "H/results/g3/g3_live_s2_fix_a2b.json": "43f6ed8741e2b8d78bdf62199337aa78b5dbd981c2947018ae77f193614ffa78",
    "S/README.md": "f2623f840b66ecce9df1e8767c039113c5256de149f00243e854d8a9db628014",
    "S/benchmarks/ablation_matrix_bench.py": "d9ca7e1083b21e34766961addbe28353b116941f8506492bc2ea2a4368f3d491",
    "S/benchmarks/continual_arc_runner.py": "3ed42a0e8f12fd42627526d10def6c26b1483bf29021d5ff991c7d4c152c050f",
    "S/benchmarks/structural_transfer_bench.py": "acca18ddd47aa389ca26b2a32da13c047efbdc4a0eb210545da5f13ed9b64b9b",
    "S/benchmarks/regression_battery.py": "3dff1c82758e1c601fab4a29552acd57b4a3eac09fbce201ad75e40be94677b9",
    "S/examples/sidecar_client/solis_sidecar_client.py": "ce739eab4aac797b873135e9e0faeb65426dbbd1231f9b7cb2e12769cb45ab97",
    "S/localrsi/daemon/solisd.py": "4d80e4a847becad327b6059d1486f70de8f25ada10224859de81a83ad7b56bbc",
    "S/tests/test_v101_sidecar_polish.py": "67accc650eb84879579a213068adb573fbd6cf806255c00c94856caa653ba189",
    "S/tests/test_nullspace_mitosis.py": "9b097dcecb8a56cb8dfb68cf775d4aa96701906b485a061322ef086953007ee6",
    "S/results/experiments/phase12-ablation-matrix.json": "a6411b090baba0600338db66c34125d19f40fc056f5be56de2bead43c102fa1d",
}


def require(cond, message):
    if not cond:
        raise ValueError(message)


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def function(path, name):
    # Only two pure, inspected functions from the hash-checked sources.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name)
    env = {"__builtins__": dict(len=len, range=range, list=list, tuple=tuple,
                               str=str, dict=dict, bool=bool), "Any": object}
    exec(compile(ast.Module([fn], []), str(path), "exec"), env)
    return env[name]


def verify_inputs(h, s):
    for k, sha in FILES.items():
        project, name = k.split("/", 1)
        digest = hashlib.sha256(((h if project == "H" else s) / name).read_bytes()).hexdigest()
        require(digest == sha, f"Different input {k}. Use the pinned snapshot.")
    print(f"Checked {len(FILES)} file hashes at Helion {HELION} and Solis {SOLIS}")


def scores(h):
    train, test = function(h/"benchmarks/p4_rsi_closed_loop.py", "_build_transfer_grammar_sets")()
    print(f"P4 train={len(train)} unique={len(set(train))} test={len(test)} unique={len(set(test))}")
    print("P4 test rows present by cycle 1:", sum(x in train[:20] for x in test),
          "unique unseen:", len(set(test)-set(train)))
    require(set(train) == set(test) and len(set(train)) == 10, "split changed")
    gate = function(h/"helion/qwen_sidecar.py", "check_tier3_collapse_gate")
    doc = read_json(h/"results/path_b/path_b_tier3_collapse_control.json")
    for key in ("naive_collapse_control", "anti_collapse_counterfactual"):
        group = doc[key]
        rows = group["per_seed"]
        require([r["seed"] for r in rows] == [42,43,44], "check seed coverage")
        require(all(r["n_facts"] == 16 for r in rows), "denominators changed")
        require(all(gate(r) == r["gate_passed"] for r in rows + [group["aggregate"]]), "gate mismatch")
        print(key, "gates", [gate(r) for r in rows])
        for field in ("off","on_matched","on_mean","on_shuffled","on_shuffled_follows_swapped_target"):
            counts = [round(r[field]*r["n_facts"]) for r in rows]
            require(all(abs(r[field]-n/16) < 0.00006 for r,n in zip(rows,counts)), "cannot recover count")
            agg = group["aggregate"]["on_off_mean" if field == "off" else field]
            require(abs(sum(counts)/48-agg) < 0.00006, "aggregate mismatch")
            print(" ",field,counts, f"{sum(counts)}/48")
    fixed = doc["anti_collapse_counterfactual"]["aggregate"]
    probe = dict(fixed, on_shuffled_follows_swapped_target=0.0)
    print("Synthetic sensitivity check: current gate with swapped-follow set to 0:", gate(probe))
    # An algebraic positive control, not a rerun of Qwen.
    targets = list(range(16))
    rotated = targets[1:] + targets[:1]
    def hits(ids, expected):
        return sum(targets[index] == y for index,y in zip(ids, expected))
    print("16-way index decoder ignoring the question (matched, cyclic original, cyclic swapped):",
          hits(targets,targets), hits(rotated,targets), hits(rotated,rotated))
    old = read_json(h/"results/path_b/path_b_qwen_sidecar.json")["tier3_latent_hippocampus"]
    print("Legacy six-fact record contains collapse_gate_passed:", "collapse_gate_passed" in old)


def hardware(h):
    records = read_json(h/"results/f1/residency_bench_v2.json")["records"]
    rows = {r["variant"]:r for r in records if r["K"] == 16 and r["tier"] == "64k"}
    for key in ("real","s2","h3"):
        r = rows[key]
        v = r["evals_per_sec_mean"]
        print("F1", key, r["batch"], round(v), "eval/s", round(v/rows["real"]["evals_per_sec_mean"],4),
              "x real,", round(r["uj_per_eval_mean"],3), "uJ/ev")
    with (h/"results/m3/ncu_m3_s2_64k_K16.csv").open(encoding="utf-8") as f:
        data = csv.DictReader(line for line in f if line.startswith('"'))
        dram = {int(r["ID"]):int(r["Metric Value"].replace(",", "")) for r in data
                if "helion_f1_persistent_kernel" in r["Kernel Name"] and r["Metric Name"]=="dram__bytes.sum"}
    report = read_json(h/"results/m3/ncu_m3_verified.json")
    floor = report["B"]*(64*4 + 16*4 + 4 + 4) + 65536
    require(floor == report["theoretical_io_floor"]["total_floor_bytes"], "floor mismatch")
    for launch in report["launches"]:
        n = dram[launch["id"]]
        require(n == launch["metrics"]["dram__bytes.sum"], "trace mismatch")
        print("M3 launch / bytes / stated floor / excess %", launch["id"], n, floor, round(100*(n/floor-1), 4))
    nodes = [json.loads(r) for r in (h/"experiments/dag.jsonl").read_text().splitlines() if r.strip()]
    print("DAG rows",len(nodes),"missing revision", [r["node_id"] for r in nodes if not r.get("git_commit")])
    print("DAG parents absent",sorted({p for n in nodes for p in n["parent_ids"]}-{n["node_id"] for n in nodes}))


def solis(s):
    tree = ast.parse((s/"benchmarks/ablation_matrix_bench.py").read_text(encoding="utf-8"))
    node = next(x for x in tree.body if isinstance(x,ast.AnnAssign)
                and getattr(x.target, "id", None) == "PREREGISTERED_PREDICTIONS")
    payload = json.dumps(ast.literal_eval(node.value),sort_keys=True).encode()
    digest = hashlib.sha256(payload).hexdigest()
    actual = read_json(s/"results/experiments/phase12-ablation-matrix.json")["preregistration_sha256"]
    print("Solis phase12 prediction digest matches checked-in receipt:", digest==actual, digest)


def cpu(h,s):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(42)
    sys.path[:0] = [str(s), str(h)]
    from benchmarks import continual_arc_runner as arc
    from helion import qwen_sidecar as side
    require(Path(arc.__file__).resolve().is_relative_to(s), "wrong Solis source")
    require(Path(side.__file__).resolve().is_relative_to(h), "wrong Helion source")
    print("CPU dependencies",torch.__version__,np.__version__)
    # Reconstruct room/readout indices for the 640-step arm using the published RNG calls.
    for seed in (42,43,44):
        rng = np.random.default_rng(seed)
        rng.choice(24, size=16, replace=False)
        train = {(int(rng.integers(0,16)), t%16) for t in range(640)}
        print("n036 reconstructed training pairs: seed / unique / matched seen / cyclic seen",
              seed, len(train), sum((i,i) in train for i in range(16)),
              sum((i,(i+1)%16) in train for i in range(16)))
    # Keep the public runner intact. Change only a function in this process.
    original = arc._apply_arc_rule
    try:
        for seed in (42,137,2026):
            arc._apply_arc_rule = original
            k1,v1,q1 = arc._make_task_embeddings(seed)
            arc._apply_arc_rule = lambda grid, i: np.zeros_like(grid)
            k2,v2,q2 = arc._make_task_embeddings(seed)
            same = torch.equal(k1,k2) and torch.equal(v1,v2) and torch.equal(torch.stack(q1),torch.stack(q2))
            print("Continual-ARC zero transformation gives identical keys, values and queries",seed,same)
            require(same, "grid results now affect inputs")
    finally:
        arc._apply_arc_rule = original
    rag = side.PlainVectorRAG(sim_threshold=0.0)
    key = np.eye(2)[0]
    rag.add(key,"old",1)
    rag.add(key,"new",2)
    print("RAG tie winner after append with identical key (old=1, new=2):",rag.query(key)[0])
    ad = side.LatentHippocampusAdapter(d_mem=64,d_hidden=256,d_qwen=2048,bias=False)
    with torch.no_grad():
        ad.gate.fill_(1)
        y = ad(torch.zeros(1,64))
    print("Bias-free adapter on zeros with nonzero gate max abs:",float(y.abs().max()))
    print("No model weights loaded, no live endpoint calls.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("helion",type=Path)
    p.add_argument("solis",type=Path)
    p.add_argument("--cpu",action="store_true")
    args = p.parse_args()
    h,s = args.helion.resolve(),args.solis.resolve()
    verify_inputs(h,s)
    scores(h)
    hardware(h)
    solis(s)
    if args.cpu:
        cpu(h,s)


if __name__ == "__main__":
    main()
