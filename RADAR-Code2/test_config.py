import argparse
import os


def set_test_args():
    """
    Standalone evaluation configuration for RADAR ambiguity-subset experiments.

    Project structure expected:

    .
    ├── CodeSearchNet-C/
    │   └── python/
    │       ├── codebase.json
    │       ├── test.json
    │       └── ambiguity_subsets/
    │           ├── test_high_1000.json
    │           ├── test_medium_1000.json
    │           └── test_low_1000.json
    ├── outputs_model/
    │   └── best_mrr_model/
    │       └── python.pt
    ├── result/
    ├── model.py
    ├── utils.py
    ├── test_ambiguity.py
    └── test_config.py
    """

    parser = argparse.ArgumentParser(
        description="RADAR ambiguity-subset evaluation"
    )

    # ============================================================
    # 1. Experiment selection
    # ============================================================
    parser.add_argument(
        "--lang",
        default="java",
        choices=["python", "java"],
        type=str,
        help="Programming language."
    )

    parser.add_argument(
        "--subset",
        default="all",
        choices=["all", "high", "medium", "low", "original"],
        type=str,
        help=(
            "Query subset to evaluate. "
            "'all' evaluates high, medium and low sequentially."
        )
    )

    # Parse language first so path defaults can depend on it.
    partial_args, _ = parser.parse_known_args()
    lang = partial_args.lang

    # Data paths
    data_root = os.path.join(".", "CodeSearchNet-C", lang)
    subset_root = os.path.join(data_root, "ambiguity_subsets")

    parser.add_argument(
        "--data_root",
        default=data_root,
        type=str,
        help="Root directory of the selected language dataset."
    )

    parser.add_argument(
        "--subset_root",
        default=subset_root,
        type=str,
        help="Directory containing ambiguity query subsets."
    )

    # Original full test set.
    parser.add_argument(
        "--original_test_data",
        default=os.path.join(data_root, "test.json"),
        type=str,
        help="Original full test query file."
    )

    # All ambiguity subsets still retrieve against the same FULL codebase.
    parser.add_argument(
        "--codebase_file",
        default=os.path.join(data_root, "codebase.json"),
        type=str,
        help="Full candidate codebase used for every subset."
    )

    parser.add_argument(
        "--high_test_data",
        default=os.path.join(subset_root, "test_high_1000.json"),
        type=str,
        help="High-ambiguity query subset."
    )

    parser.add_argument(
        "--medium_test_data",
        default=os.path.join(subset_root, "test_medium_1000.json"),
        type=str,
        help="Medium-ambiguity query subset."
    )

    parser.add_argument(
        "--low_test_data",
        default=os.path.join(subset_root, "test_low_1000.json"),
        type=str,
        help="Low-ambiguity query subset."
    )

    # Model paths
    parser.add_argument(
        "--pretrained_model_path",
        default=os.path.join(".", "unixcoder-base"),
        type=str,
        help="Local UniXcoder base model directory."
    )

    # Fixed best model path.
    parser.add_argument(
        "--checkpoint_path",
        default=os.path.join(
            ".",
            "outputs_model",
            "best_mrr_model",
            f"{lang}.pt"
        ),
        type=str,
        help="RADAR best checkpoint."
    )

    # Kept for compatibility with test_ambiguity.py.
    # It is not used when checkpoint_path is non-empty.
    parser.add_argument(
        "--output_dir",
        default=os.path.join(".", "outputs_model"),
        type=str,
        help="Model output directory."
    )

    # Results are written under ./result/ambiguity/python by default.
    parser.add_argument(
        "--results_dir",
        default=os.path.join(
            ".",
            "result",
            "ambiguity",
            lang
        ),
        type=str,
        help="Directory for caches, metrics and per-query ranking results."
    )


    # Model/input settings
    # Must remain consistent with training.
    parser.add_argument(
        "--nl_length",
        default=128,
        type=int
    )

    parser.add_argument(
        "--code_length",
        default=256,
        type=int
    )

    parser.add_argument(
        "--context_length",
        default=20,
        type=int
    )

    parser.add_argument(
        "--data_flow_length",
        default=64,
        type=int
    )

    parser.add_argument(
        "--hidden_size",
        default=768,
        type=int
    )

    parser.add_argument(
        "--num_hubs",
        default=10,
        type=int
    )

    # ============================================================
    # 5. Evaluation settings
    # ============================================================
    parser.add_argument(
        "--eval_batch_size",
        default=32,
        type=int,
        help="Batch size for query/code encoding."
    )

    parser.add_argument(
        "--score_batch_size",
        default=32,
        type=int,
        help="Number of queries scored against the full codebase at once."
    )

    parser.add_argument(
        "--num_workers",
        default=4,
        type=int,
        help="PyTorch DataLoader worker count."
    )

    parser.add_argument(
        "--feature_workers",
        default=0,
        type=int,
        help=(
            "Feature-conversion multiprocessing workers. "
            "0 means use all available CPU cores."
        )
    )

    # Keep identical to the original evaluation implementation:
    # if the positive code is outside top-1000, its reciprocal rank is 0.
    parser.add_argument(
        "--max_rank",
        default=1000,
        type=int,
        help=(
            "Maximum ranking depth used for MRR/Recall evaluation. "
            "Use 0 for the exact full-candidate rank."
        )
    )

    parser.add_argument(
        "--seed",
        default=123456, #42,123456,2026
        type=int
    )

    parser.add_argument(
        "--disable_amp",
        action="store_true",
        help="Disable CUDA bfloat16 autocast."
    )

    parser.add_argument(
        "--overwrite_cache",
        action="store_true",
        help="Ignore existing feature caches and recompute them."
    )

    args = parser.parse_args()

    return args