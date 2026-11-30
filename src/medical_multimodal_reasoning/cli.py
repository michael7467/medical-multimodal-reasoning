import argparse

from medical_multimodal_reasoning.config import MODELS, SPLITS, ensure_dirs


def cmd_prepare(args: argparse.Namespace) -> None:
    from medical_multimodal_reasoning.data.prepare import prepare

    counts = prepare(args.train, args.test, args.external, args.seed)
    for split, values in counts.items():
        print(split, values)


def cmd_features(args: argparse.Namespace) -> None:
    from medical_multimodal_reasoning.models.features import extract_split

    for model in args.models:
        for split in args.splits:
            extract_split(model, split, args.batch_size)


def cmd_probe(args: argparse.Namespace) -> None:
    from medical_multimodal_reasoning.evaluation.probe import run

    print(run(args.models).to_string(index=False))


def cmd_zeroshot(args: argparse.Namespace) -> None:
    from medical_multimodal_reasoning.evaluation.zeroshot import run

    print(run().to_string(index=False))


def cmd_robustness(args: argparse.Namespace) -> None:
    from medical_multimodal_reasoning.evaluation.robustness import run

    print(run(args.models, args.strengths, args.seed, args.batch_size).to_string(index=False))


def cmd_attention(args: argparse.Namespace) -> None:
    from medical_multimodal_reasoning.evaluation.attention import run

    run(args.split)


def cmd_reason(args: argparse.Namespace) -> None:
    from medical_multimodal_reasoning.reasoning.evaluate import run

    print(run(examples=args.examples, use_llm=args.llm, seed=args.seed).to_string(index=False))


def cmd_all(args: argparse.Namespace) -> None:
    cmd_prepare(args)
    args.models, args.splits = MODELS, SPLITS
    cmd_features(args)
    cmd_probe(args)
    cmd_zeroshot(args)
    args.models = ["resnet50", "phikon"]
    cmd_robustness(args)
    args.split = "test"
    cmd_attention(args)
    cmd_reason(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mmr", description="Medical multimodal reasoning experiments")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--batch-size", type=int, default=64)

    def add_prepare_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--train", type=int, default=300)
        p.add_argument("--test", type=int, default=100)
        p.add_argument("--external", type=int, default=150)

    p = sub.add_parser("prepare", help="Download a balanced sample of the datasets")
    add_prepare_args(p)
    add_common(p)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("features", help="Extract frozen features")
    p.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    p.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    add_common(p)
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("probe", help="Linear probe benchmark (part A)")
    p.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("zeroshot", help="PLIP zero-shot classification (part B)")
    p.set_defaults(func=cmd_zeroshot)

    p = sub.add_parser("robustness", help="Stain perturbation robustness (part A)")
    p.add_argument("--models", nargs="+", default=["resnet50", "phikon"], choices=MODELS)
    p.add_argument("--strengths", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3, 0.4])
    add_common(p)
    p.set_defaults(func=cmd_robustness)

    p = sub.add_parser("attention", help="Phikon attention maps (part A)")
    p.add_argument("--split", default="test", choices=SPLITS)
    p.set_defaults(func=cmd_attention)

    p = sub.add_parser("reason", help="Evidence-grounded reasoning (part C)")
    p.add_argument("--examples", type=int, default=6)
    p.add_argument("--llm", action="store_true", help="Use an OpenAI-compatible LLM for explanations")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_reason)

    p = sub.add_parser("all", help="Run the full pipeline")
    add_prepare_args(p)
    add_common(p)
    p.add_argument("--strengths", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3, 0.4])
    p.add_argument("--examples", type=int, default=6)
    p.add_argument("--llm", action="store_true")
    p.set_defaults(func=cmd_all)
    return parser


def main(argv: list[str] | None = None) -> None:
    ensure_dirs()
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
