import contextlib
import glob
import json
import multiprocessing
import os
import pickle
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch import amp
from torch.utils.data import DataLoader, Dataset, SequentialSampler
from tqdm import tqdm
from transformers import RobertaModel, RobertaTokenizer

from model import Model
from utils import convert_examples_to_features, convert_examples_to_features_base
from test_config import set_test_args

# Reproducibility

def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

# Dataset wrappers

def _cache_prefix(file_path):
    p = Path(file_path)
    # Example: test_high_1000.json -> test_high_1000
    return p.stem


def _language_from_path(file_path, fallback_lang):
    parts = Path(file_path).parts
    for lang in ("python", "java", "ruby", "go", "javascript", "php"):
        if lang in parts:
            return lang
    return fallback_lang


class QueryDataset(Dataset):
    """Natural-language query + repository context dataset."""

    def __init__(self, tokenizer, args, file_path, pool):
        self.args = args
        lang = _language_from_path(file_path, args.lang)
        prefix = _cache_prefix(file_path)
        os.makedirs(args.results_dir, exist_ok=True)

        # Keep subset caches separate and encode key sequence-length settings.
        cache_name = (
            f"cache_{lang}_{prefix}_C_"
            f"nl{args.nl_length}_code{args.code_length}_ctx{args.context_length}.pkl"
        )
        cache_file = os.path.join(args.results_dir, cache_name)

        if os.path.exists(cache_file) and not args.overwrite_cache:
            print(f"[Cache] Loading query features: {cache_file}")
            with open(cache_file, "rb") as f:
                self.examples = pickle.load(f)
        else:
            data = []
            with open(file_path, "r", encoding="utf-8") as f:
                for line in tqdm(f, desc=f"Reading {Path(file_path).name}"):
                    line = line.strip()
                    if not line:
                        continue
                    js = json.loads(line)
                    data.append((js, tokenizer, args))

            self.examples = list(
                pool.map(
                    convert_examples_to_features,
                    tqdm(data, total=len(data), desc="Converting query features")
                )
            )
            with open(cache_file, "wb") as f:
                pickle.dump(self.examples, f)
            print(f"[Cache] Saved query features: {cache_file}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, item):
        ex = self.examples[item]
        return (
            torch.tensor(ex.code_ids),
            torch.tensor(ex.nl_ids),
            torch.tensor(ex.package_ids),
            torch.tensor(ex.function_ids),
            torch.tensor(ex.levels),
        )


class CodeDataset(Dataset):
    """Full retrieval candidate pool."""

    def __init__(self, tokenizer, args, file_path, pool):
        self.args = args
        lang = _language_from_path(file_path, args.lang)
        prefix = _cache_prefix(file_path)
        os.makedirs(args.results_dir, exist_ok=True)

        cache_name = f"cache_{lang}_{prefix}_code{args.code_length}.pkl"
        cache_file = os.path.join(args.results_dir, cache_name)

        if os.path.exists(cache_file) and not args.overwrite_cache:
            print(f"[Cache] Loading codebase features: {cache_file}")
            with open(cache_file, "rb") as f:
                self.examples = pickle.load(f)
        else:
            data = []
            with open(file_path, "r", encoding="utf-8") as f:
                for line in tqdm(f, desc=f"Reading {Path(file_path).name}"):
                    line = line.strip()
                    if not line:
                        continue
                    js = json.loads(line)
                    data.append((js, tokenizer, args))

            self.examples = list(
                pool.map(
                    convert_examples_to_features_base,
                    tqdm(data, total=len(data), desc="Converting codebase features")
                )
            )
            with open(cache_file, "wb") as f:
                pickle.dump(self.examples, f)
            print(f"[Cache] Saved codebase features: {cache_file}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, item):
        ex = self.examples[item]
        return torch.tensor(ex.code_ids), torch.tensor(ex.nl_ids)

# Checkpoint loading

def _epoch_number(path):
    m = re.search(r"model_epoch_(\d+)\.pt$", os.path.basename(path))
    return int(m.group(1)) if m else -1


def resolve_checkpoint(args):
    if args.checkpoint_path:
        path = args.checkpoint_path
        if not os.path.isfile(path):
            raise FileNotFoundError(f"checkpoint not found: {path}")
        return path

    candidates = glob.glob(os.path.join(args.output_dir, "model_epoch_*.pt"))
    if not candidates:
        raise FileNotFoundError(
            f"No model_epoch_*.pt found under output_dir={args.output_dir}. "
            "Specify --checkpoint_path explicitly."
        )

    candidates.sort(key=_epoch_number)
    return candidates[-1]


def load_model_state_flexible(model, checkpoint_path, device):
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    model_keys_have_module = any(k.startswith("module.") for k in model.state_dict().keys())
    ckpt_keys_have_module = any(k.startswith("module.") for k in state_dict.keys())

    if ckpt_keys_have_module and not model_keys_have_module:
        state_dict = {
            (k[len("module."):] if k.startswith("module.") else k): v
            for k, v in state_dict.items()
        }
    elif model_keys_have_module and not ckpt_keys_have_module:
        state_dict = {f"module.{k}": v for k, v in state_dict.items()}

    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys:
        print(f"[Warning] Missing keys: {len(incompatible.missing_keys)}")
        print("  first few:", incompatible.missing_keys[:10])
    if incompatible.unexpected_keys:
        print(f"[Warning] Unexpected keys: {len(incompatible.unexpected_keys)}")
        print("  first few:", incompatible.unexpected_keys[:10])

    if "epoch" in checkpoint:
        print(f"Checkpoint epoch: {checkpoint['epoch'] + 1}")

# Encoding

def autocast_context(args):
    if args.device.type == "cuda" and not args.disable_amp:
        return amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def encode_codebase(args, model, tokenizer, pool):
    """Encode the FULL codebase exactly once."""
    dataset = CodeDataset(tokenizer, args, args.codebase_file, pool)
    loader = DataLoader(
        dataset,
        sampler=SequentialSampler(dataset),
        batch_size=args.eval_batch_size,
        pin_memory=(args.device.type == "cuda"),
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
    )

    vecs = []
    model.eval()
    with torch.inference_mode():
        for code_ids, _ in tqdm(loader, desc="Encoding full codebase"):
            code_ids = code_ids.to(args.device, non_blocking=True)
            with autocast_context(args):
                code_vec = model(code_inputs=code_ids)
            vecs.append(code_vec.detach())

    code_vecs = torch.cat(vecs, dim=0)
    code_urls = [ex.url for ex in dataset.examples]

    print(f"Codebase size: {len(code_urls):,}")
    return code_vecs, code_urls


def encode_queries(args, model, tokenizer, pool, data_path):
    dataset = QueryDataset(tokenizer, args, data_path, pool)
    loader = DataLoader(
        dataset,
        sampler=SequentialSampler(dataset),
        batch_size=args.eval_batch_size,
        pin_memory=(args.device.type == "cuda"),
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
    )

    vecs = []
    model.eval()
    with torch.inference_mode():
        for code_ids, nl_ids, package_ids, function_ids, levels in tqdm(
            loader, desc=f"Encoding queries: {Path(data_path).name}"
        ):
            nl_inputs = nl_ids.to(args.device, non_blocking=True)
            package_inputs = package_ids.to(args.device, non_blocking=True)
            function_inputs = function_ids.to(args.device, non_blocking=True)

            with autocast_context(args):
                nl_vec = model(
                    nl_inputs=nl_inputs,
                    context_inputs=[package_inputs, function_inputs],
                    levels=levels,
                )
            vecs.append(nl_vec.detach())

    nl_vecs = torch.cat(vecs, dim=0)
    nl_urls = [ex.url for ex in dataset.examples]
    return nl_vecs, nl_urls


# Ranking metrics

def calculate_metrics(args, nl_vecs, nl_urls, code_vecs, code_urls, subset_name):
    if len(nl_urls) == 0:
        raise ValueError(f"No queries found for subset={subset_name}")

    code_urls_arr = np.asarray(code_urls, dtype=object)

    reciprocal_ranks = []
    top1 = top5 = top10 = top100 = 0
    details = []

    scoring_bs = args.score_batch_size

    with torch.inference_mode():
        for start in tqdm(
            range(0, len(nl_vecs), scoring_bs),
            desc=f"Ranking {subset_name}"
        ):
            q = nl_vecs[start:start + scoring_bs]

            # Match original behavior: score each query against the complete codebase.
            if args.device.type == "cuda":
                scores = torch.matmul(q.half(), code_vecs.T.half())
            else:
                scores = torch.matmul(q.float(), code_vecs.T.float())

            sort_ids = torch.argsort(scores, dim=-1, descending=True).cpu().numpy()
            batch_urls = nl_urls[start:start + scoring_bs]

            for local_i, (url, order) in enumerate(zip(batch_urls, sort_ids)):
                if args.max_rank > 0:
                    search_order = order[:args.max_rank]
                else:
                    search_order = order

                ranked_urls = code_urls_arr[search_order]
                hits = np.flatnonzero(ranked_urls == url)

                if len(hits) > 0:
                    rank = int(hits[0]) + 1
                    rr = 1.0 / rank
                else:
                    rank = None
                    rr = 0.0

                reciprocal_ranks.append(rr)
                if rank is not None:
                    if rank <= 1:
                        top1 += 1
                    if rank <= 5:
                        top5 += 1
                    if rank <= 10:
                        top10 += 1
                    if rank <= 100:
                        top100 += 1

                details.append({
                    "query_index_in_subset": start + local_i,
                    "query_url": url,
                    "rank": rank,
                    "reciprocal_rank": rr,
                })

    n = len(reciprocal_ranks)
    metrics = {
        "subset": subset_name,
        "num_queries": n,
        "num_candidates": len(code_urls),
        "max_rank": args.max_rank,
        "eval_mrr": float(np.mean(reciprocal_ranks)),
        "top1": float(top1 / n),
        "top5": float(top5 / n),
        "top10": float(top10 / n),
        "top100": float(top100 / n),
    }

    return metrics, details


def subset_paths(args):
    paths = {
        "high": args.high_test_data,
        "medium": args.medium_test_data,
        "low": args.low_test_data,
        "original": args.original_test_data,
    }
    if args.subset == "all":
        return [(name, paths[name]) for name in ("high", "medium", "low")]
    return [(args.subset, paths[args.subset])]


def validate_paths(args, selected_paths):
    required = [args.codebase_file, args.pretrained_model_path]
    required.extend(path for _, path in selected_paths)

    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        msg = "Missing required paths:\n" + "\n".join(f"  - {p}" for p in missing)
        raise FileNotFoundError(msg)


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def print_metrics(metrics):
    print("\n" + "=" * 72)
    print(f"Subset       : {metrics['subset']}")
    print(f"Queries      : {metrics['num_queries']:,}")
    print(f"Candidates   : {metrics['num_candidates']:,}")
    print(f"MRR          : {metrics['eval_mrr']:.6f}")
    print(f"Recall@1     : {metrics['top1']:.6f}")
    print(f"Recall@5     : {metrics['top5']:.6f}")
    print(f"Recall@10    : {metrics['top10']:.6f}")
    print(f"Recall@100   : {metrics['top100']:.6f}")
    print("=" * 72)

def main():
    args = set_test_args()
    set_seed(args.seed)

    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.results_dir, exist_ok=True)

    selected_paths = subset_paths(args)
    validate_paths(args, selected_paths)

    checkpoint_path = resolve_checkpoint(args)

    print("\nEvaluation configuration")
    print("-" * 72)
    print(f"language      : {args.lang}")
    print(f"subset        : {args.subset}")
    print(f"codebase      : {args.codebase_file}")
    print(f"checkpoint    : {checkpoint_path}")
    print(f"device        : {args.device}")
    print(f"eval batch    : {args.eval_batch_size}")
    print(f"score batch   : {args.score_batch_size}")
    print(f"max rank      : {args.max_rank if args.max_rank > 0 else 'FULL'}")
    print("-" * 72)

    tokenizer = RobertaTokenizer.from_pretrained(args.pretrained_model_path)
    encoder = RobertaModel.from_pretrained(args.pretrained_model_path)
    model = Model(encoder, num_hubs=args.num_hubs)
    model.to(args.device)

    load_model_state_flexible(model, checkpoint_path, args.device)
    model.eval()

    workers = args.feature_workers if args.feature_workers > 0 else multiprocessing.cpu_count()
    workers = max(1, workers)
    print(f"Feature conversion workers: {workers}")

    all_metrics = {}

    with multiprocessing.Pool(workers) as pool:
        # Important for the ambiguity experiment:
        # encode the same FULL candidate codebase once and reuse it for all subsets.
        code_vecs, code_urls = encode_codebase(args, model, tokenizer, pool)

        for subset_name, data_path in selected_paths:
            print(f"\n>>> Evaluating subset: {subset_name}")
            print(f"Query file: {data_path}")

            nl_vecs, nl_urls = encode_queries(
                args, model, tokenizer, pool, data_path
            )
            metrics, details = calculate_metrics(
                args,
                nl_vecs,
                nl_urls,
                code_vecs,
                code_urls,
                subset_name,
            )
            all_metrics[subset_name] = metrics
            print_metrics(metrics)

            detail_path = os.path.join(
                args.results_dir,
                f"{args.lang}_{subset_name}_query_ranks.jsonl"
            )
            save_jsonl(detail_path, details)
            print(f"Per-query ranks saved: {detail_path}")

            # Release query-side GPU memory before next subset.
            del nl_vecs
            if args.device.type == "cuda":
                torch.cuda.empty_cache()

    summary = {
        "language": args.lang,
        "checkpoint": checkpoint_path,
        "codebase_file": args.codebase_file,
        "candidate_pool_is_full_codebase": True,
        "positive_definition": "query_url == code_url",
        "metrics": all_metrics,
    }

    summary_path = os.path.join(
        args.results_dir,
        f"{args.lang}_{args.subset}_summary.json"
    )
    save_json(summary_path, summary)
    print(f"\nSummary saved: {summary_path}")


if __name__ == "__main__":
    main()
