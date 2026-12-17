import argparse
import os
from contextlib import nullcontext
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm

from code.baselines.baseline_path_logging import format_path_report
from code.baselines.baseline_path_fidelity import (
    aggregate_per_question,
    aggregate_value,
    answer_set,
    build_grapher,
    cleaned_path_and_relations,
    compute_path_fidelity,
    default_cache_path,
    effective_reference_length,
    exact_reference_match,
    format_metric,
    load_eval_frames,
    make_episode,
    metric_availability_notes,
    question_family_fields,
    resolve_reference_scope,
    row_id,
    valid_actions,
    write_results,
)


METRIC_NAMES = ["PED", "RTED", "RED", "F1_SG", "F1_Rel"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Random-walk path-fidelity baseline for MINERVA/THESEUS evaluation.")
    parser.add_argument("--triplet-path", "--data-input-dir", dest="data_input_dir", default="./datasets/nlq/kinship/",
                        help="Directory containing graph files and vocab/.")
    parser.add_argument("--question-path", default="./datasets/nlq/kinship/kinship_qa_nhop.csv",
                        help="Raw QA CSV file.")
    parser.add_argument("--cached-qa-metadata-path", default=None,
                        help="Cached QA metadata JSON. Defaults to ./.cache/itl/<question basename>.json.")
    parser.add_argument("--question-tokenizer-name", default="bert-base-uncased")
    parser.add_argument("--force-data-prepro", action="store_true")
    parser.add_argument("--num-rollout-steps", type=int, default=4,
                        help="Fixed hop budget. Preserved legacy name.")
    parser.add_argument("--max-hops", type=int, default=None,
                        help="Alias for the fixed hop budget. Overrides --num-rollout-steps when set.")
    parser.add_argument("--max-num-actions", type=int, default=200,
                        help="Maximum action slots per entity, matching MINERVA grapher truncation.")
    parser.add_argument("--num-walks", type=int, default=20,
                        help="Monte Carlo random walks per question.")
    parser.add_argument("--action-order", choices=["file", "lex"], default="file",
                        help="Order outgoing actions before truncation, matching MINERVA.")
    parser.add_argument("--deduplicate-actions", action="store_true",
                        help="Deduplicate outgoing actions before truncation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Evaluate only the first N examples from each selected split.")
    parser.add_argument("--test-only", action="store_true",
                        help="If set, only evaluate test questions.")
    parser.add_argument("--use-self-loops", action="store_true",
                        help="If set, allow NO_OP self-loop actions during random-walk generation.")
    parser.add_argument("--use-full-graph", action="store_true",
                        help="If set, navigate on full_graph.txt instead of graph.txt (source vs. filtered graph for datasets that provide both).")
    parser.add_argument("--reference-scope", choices=["released", "graph"], default="released",
                        help="Use released answers/path references or graph-expanded answers/path references. Independent of --use-full-graph.")
    parser.add_argument("--include-inverse-relations", action="store_true",
                        help="If set, allow inverse relation actions. By default the directed evaluator action space is used.")
    parser.add_argument("--use-stop-signal", action="store_true")
    parser.add_argument("--use-restart-signal", action="store_true")
    parser.add_argument("--path-segment-policy", default="final_segment_truncate",
                        choices=["raw", "truncate_at_stop", "final_segment", "final_segment_truncate"])
    parser.add_argument("--use-ideal-paths", action="store_true",
                        help="Preserve legacy RW-Path reporting: sampled exact annotated-path hit rate when entity paths are available.")
    parser.add_argument("--output", default="random_walk_stats.json")
    parser.add_argument("--output-format", choices=["json", "csv"], default="json")
    parser.add_argument("--paths-output", default=None, metavar="FILE",
                        help="Optional MINERVA-style text log: first sampled walk per question (unranked). "
                             "Does not change random draws or aggregated statistics.")
    return parser.parse_args()


def sample_walk(grapher, start_entity: int, hop_budget: int, rng: np.random.Generator, include_self_loops: bool) -> List[tuple]:
    current = int(start_entity)
    path: List[tuple] = []
    for _ in range(hop_budget):
        actions = valid_actions(grapher, current, include_self_loops=include_self_loops, include_stop_restart=False)
        if not actions:
            if include_self_loops:
                path.append((current, int(grapher.rNO_OP), current))
            break
        relation, target = actions[int(rng.integers(0, len(actions)))]
        path.append((current, int(relation), int(target)))
        current = int(target)
    return path


def metric_means(metrics: List[Dict[str, Optional[float]]]) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for name in METRIC_NAMES:
        vals = [m[name] for m in metrics if m.get(name) is not None]
        out[name] = float(np.mean(vals)) if vals else None
    return out


def evaluate_split(name: str, df: Any, metadata: Dict[str, Any], grapher, args: argparse.Namespace,
                   rng: np.random.Generator, path_output=None, tokenizer=None, vocab_maps=None):
    hop_budget = args.max_hops if args.max_hops is not None else args.num_rollout_steps
    episode = make_episode(
        grapher=grapher,
        df=df,
        metadata=metadata,
        path_length=hop_budget,
        reference_scope=args.reference_scope,
        use_stop_signal=args.use_stop_signal,
        use_restart_signal=args.use_restart_signal,
    )
    answer_column, _, multi_answers = resolve_reference_scope(
        metadata,
        args.reference_scope,
    )
    rows: List[Dict[str, Any]] = []

    for local_idx, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc=f"Random walk {name}", leave=False)):
        start = int(row["Source-Entity"])
        answers = answer_set(row[answer_column], multi_answers)
        walk_metrics: List[Dict[str, Optional[float]]] = []
        answer_hits: List[float] = []
        exact_path_hits: List[float] = []
        predicted_lengths: List[int] = []

        for walk_idx in range(args.num_walks):
            raw_path = sample_walk(grapher, start, hop_budget, rng, args.use_self_loops)
            cleaned, _ = cleaned_path_and_relations(episode, raw_path, args.path_segment_policy)
            predicted_lengths.append(len(cleaned))
            final_entity = raw_path[-1][2] if raw_path else start
            answer_hits.append(1.0 if int(final_entity) in answers else 0.0)
            one_walk_metrics = compute_path_fidelity(episode, raw_path, local_idx, args.path_segment_policy)
            walk_metrics.append(one_walk_metrics)

            if path_output is not None and walk_idx == 0:
                id2ent, id2rel, ent2name, rel2name = vocab_maps
                path_output.write(format_path_report(
                    question_id=row_id(row, local_idx),
                    question_tokens=row[metadata.get("question_column") or "Question"],
                    tokenizer=tokenizer,
                    start=start,
                    answers=answers,
                    episode=episode,
                    question_index=local_idx,
                    raw_path=raw_path,
                    cleaned_path=cleaned,
                    metrics=one_walk_metrics,
                    reference_length=effective_reference_length(episode, local_idx),
                    id2ent=id2ent,
                    id2rel=id2rel,
                    ent2name=ent2name,
                    rel2name=rel2name,
                    walk_number=1,
                    num_walks=args.num_walks,
                ))

            if args.use_ideal_paths and episode.paths_exists:
                exact_match = exact_reference_match(episode, cleaned, local_idx)
                exact_path_hits.append(1.0 if exact_match else 0.0)

        means = metric_means(walk_metrics)
        per_question: Dict[str, Any] = {
            "split": name,
            "question_id": row_id(row, local_idx),
            "start_entity": start,
            "valid_answer_entities": sorted(answers),
            "reference_path_length": effective_reference_length(episode, local_idx),
            "predicted_path_length": float(np.mean(predicted_lengths)) if predicted_lengths else 0.0,
            "answer_reached": float(np.mean(answer_hits)) if answer_hits else 0.0,
            "num_walks": args.num_walks,
            "seed": args.seed,
        }
        per_question.update(question_family_fields(row, metadata))
        per_question.update(means)
        if args.use_ideal_paths and episode.paths_exists:
            per_question["RW_Path"] = float(np.mean(exact_path_hits)) if exact_path_hits else None
        rows.append(per_question)

    return rows


def print_summary(summary: Dict[str, Any], output_path: Optional[str]) -> None:
    print("\n" + "=" * 88)
    print("Unbiased random-walk path-fidelity baseline")
    print("=" * 88)
    print(f"Evaluated questions: {summary['num_evaluated_questions']}")
    print(f"Walks/question:      {summary['num_walks']}")
    print(f"Seed:                {summary['seed']}")
    print(f"Hop budget:          {summary['hop_budget']}")
    print(f"Graph:               {summary['graph']}")
    print(f"Reference scope:     {summary['reference_scope']}")
    print(f"Self-loops sampled:  {summary['use_self_loops']}")
    print("-" * 88)
    print("Instance-micro:")
    print(f"  Average PED:    {format_metric(summary.get('average_PED_instance_micro'))}")
    print(f"  Average RTED:   {format_metric(summary.get('average_RTED_instance_micro'))}")
    print(f"  Average RED:    {format_metric(summary.get('average_RED_instance_micro'))}")
    print(f"  Average F1_SG:  {format_metric(summary.get('average_F1_SG_instance_micro'))}")
    print(f"  Average F1_Rel: {format_metric(summary.get('average_F1_Rel_instance_micro'))}")
    print(f"  RW-Ans:         {format_metric(summary.get('RW_Ans_instance_micro'))}")
    print("Family-macro:")
    print(f"  Families:       {summary.get('num_evaluated_families') if summary.get('num_evaluated_families') is not None else 'n/a'}")
    print(f"  Average PED:    {format_metric(summary.get('average_PED_family_macro'))}")
    print(f"  Average RTED:   {format_metric(summary.get('average_RTED_family_macro'))}")
    print(f"  Average RED:    {format_metric(summary.get('average_RED_family_macro'))}")
    print(f"  Average F1_SG:  {format_metric(summary.get('average_F1_SG_family_macro'))}")
    print(f"  Average F1_Rel: {format_metric(summary.get('average_F1_Rel_family_macro'))}")
    print(f"  RW-Ans:         {format_metric(summary.get('RW_Ans_family_macro'))}")
    if summary.get("metric_availability_notes"):
        print("Metric availability notes:")
        for metric, note in summary["metric_availability_notes"].items():
            print(f"  {metric}: {note}")
    if "RW_Path" in summary:
        print(f"RW-Path:        {format_metric(summary.get('RW_Path'))}")
    print("-" * 88)
    if output_path:
        print(f"Machine-readable output: {output_path}")


def main() -> None:
    args = parse_args()
    if args.paths_output and os.path.abspath(args.paths_output) == os.path.abspath(args.output):
        raise ValueError("--paths-output and --output must be different files.")
    hop_budget = args.max_hops if args.max_hops is not None else args.num_rollout_steps
    frames, metadata, ent2id, rel2id, id2ent, id2rel, ent2name, rel2name = load_eval_frames(
        data_input_dir=args.data_input_dir,
        question_path=args.question_path,
        cached_qa_metadata_path=args.cached_qa_metadata_path,
        question_tokenizer_name=args.question_tokenizer_name,
        seed=args.seed,
        force_data_prepro=args.force_data_prepro,
        test_only=args.test_only,
    )
    grapher = build_grapher(
        data_input_dir=args.data_input_dir,
        ent2id=ent2id,
        rel2id=rel2id,
        max_num_actions=args.max_num_actions,
        use_full_graph=args.use_full_graph,
        use_directed_graph=not args.include_inverse_relations,
        use_stop_signal=args.use_stop_signal,
        use_restart_signal=args.use_restart_signal,
        action_order=args.action_order,
        deduplicate_actions=args.deduplicate_actions,
    )

    rng = np.random.default_rng(args.seed)
    per_question: List[Dict[str, Any]] = []
    if args.paths_output:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.question_tokenizer_name)
        os.makedirs(os.path.dirname(args.paths_output) or ".", exist_ok=True)
    else:
        tokenizer = None
    path_context = open(args.paths_output, "w", encoding="utf-8") if args.paths_output else nullcontext(None)
    with path_context as path_output:
        for split_name, df in frames:
            if args.max_samples is not None:
                df = df.head(args.max_samples)
            per_question.extend(evaluate_split(
                split_name, df, metadata, grapher, args, rng,
                path_output=path_output, tokenizer=tokenizer,
                vocab_maps=(id2ent, id2rel, ent2name, rel2name),
            ))

    summary = aggregate_per_question(per_question, METRIC_NAMES)
    rw_ans_instance_micro, rw_ans_family_macro = aggregate_value(
        per_question,
        "answer_reached",
    )
    summary.update({
        "baseline": "unbiased_random_walk",
        "num_walks": args.num_walks,
        "seed": args.seed,
        "max_samples": args.max_samples,
        "hop_budget": hop_budget,
        "graph": "full_graph.txt" if args.use_full_graph else "graph.txt",
        "reference_scope": args.reference_scope,
        "use_self_loops": bool(args.use_self_loops),
        "use_directed_graph": not args.include_inverse_relations,
        "action_order": args.action_order,
        "deduplicate_actions": args.deduplicate_actions,
        "max_num_actions": args.max_num_actions,
        "path_segment_policy": args.path_segment_policy,
        "metric_availability_notes": metric_availability_notes(metadata, args.reference_scope),

        # Backward-compatible alias: historically RW_Ans was instance-micro.
        "RW_Ans": rw_ans_instance_micro,
        "RW_Ans_instance_micro": rw_ans_instance_micro,
        "RW_Ans_family_macro": rw_ans_family_macro,
    })
    if args.use_ideal_paths and per_question and "RW_Path" in per_question[0]:
        rw_path_instance_micro, rw_path_family_macro = aggregate_value(
            per_question,
            "RW_Path",
        )
        summary["RW_Path"] = rw_path_instance_micro
        summary["RW_Path_instance_micro"] = rw_path_instance_micro
        summary["RW_Path_family_macro"] = rw_path_family_macro

    payload = {"summary": summary, "per_question": per_question}
    output_path = write_results(args.output, args.output_format, payload)
    print_summary(summary, output_path)
    if args.paths_output:
        print(f"Path log (first sampled walk/question): {args.paths_output}")


if __name__ == "__main__":
    main()
