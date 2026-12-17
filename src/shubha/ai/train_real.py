"""Train and evaluate the IEEE-CIS models (offline). One model per dataset; nothing here touches the API.

    python -m shubha.ai.train_real --dataset ieee-cis --transaction PATH --identity PATH \
        --out models/gbm_ieee_v1.json --version gbm-ieee-v1

It writes the gradient boosting model, a report next to it (models/gbm_ieee_v1.report.json) and three lines in
experiments/runs.jsonl (names real-ieee-never, real-ieee-nb, real-ieee-gbm). It refuses to overwrite a model, to write
inside data/, to read PaySim files, and to score the same model version on the same file twice (--allow-repeat).
"""
import argparse
import sys

from shubha.ai import real_data
from shubha.tracking import DEFAULT_PATH


def build_parser() -> argparse.ArgumentParser:
    """The command-line options."""
    p = argparse.ArgumentParser(description="Train Naive Bayes and gradient boosting on the IEEE-CIS tables.")
    p.add_argument("--dataset", required=True, choices=["ieee-cis"])
    p.add_argument("--transaction", required=True, help="path to train_transaction.csv")
    p.add_argument("--identity", required=True, help="path to train_identity.csv")
    p.add_argument("--out", required=True, help="model file to create, for example models/gbm_ieee_v1.json")
    p.add_argument("--version", required=True, help="model version name, for example gbm-ieee-v1")
    p.add_argument("--runs", default=str(DEFAULT_PATH), help="experiment log (default experiments/runs.jsonl)")
    p.add_argument("--allow-repeat", action="store_true", help="score the test slice again for a version already run")
    p.add_argument("--n-trees", type=int, default=400)
    p.add_argument("--max-depth", type=int, default=6)
    p.add_argument("--features", choices=["v1", "v2"], default="v1",
                   help="v2 adds label-free behaviour-so-far features (card history); default v1")
    p.add_argument("--validation-only", action="store_true",
                   help="train and report the validation slice only; the test slice is not scored or logged")
    return p


def main(argv=None) -> int:
    """Run the command; returns 0 on success and 2 with a one-line message on a refusal."""
    args = build_parser().parse_args(argv)
    if not 1 <= args.n_trees <= 3000 or not 1 <= args.max_depth <= 6:
        print("Refused: --n-trees must be 1 to 3000 and --max-depth 1 to 6.", file=sys.stderr)
        return 2
    params = {"n_trees": args.n_trees, "max_depth": args.max_depth}
    try:
        report = real_data.run(args.transaction, args.identity, args.out, args.version, runs_path=args.runs,
                               allow_repeat=args.allow_repeat, gbm_params=params,
                               progress=lambda msg: print(msg, flush=True), features=args.features,
                               validation_only=args.validation_only)
    except (real_data.DataError, FileExistsError, ValueError) as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2
    if report.get("validation_only"):
        val = report["results"]["gbm"]["validation"]
        print("Done (validation only, the test slice was not scored). Validation, gradient boosting: PR-AUC "
              f"{val['pr_auc']}, ROC-AUC {val['roc_auc']}, precision {val['precision']}, recall {val['recall']}.")
        return 0
    test = report["results"]["gbm"]["test"]
    print("Done. Test slice, gradient boosting: PR-AUC "
          f"{test['pr_auc']}, ROC-AUC {test['roc_auc']}. Details: {args.out} and its .report.json file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
