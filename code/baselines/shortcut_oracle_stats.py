import argparse
import os
from contextlib import nullcontext
from typing import Any, Dict, List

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
    shortest_path_to_answer,
    write_results,
)


METRIC_NAMES = ["PED", "RTED", "RED", "F1_SG", "F1_Rel"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Answer-oracle shortest-path baseline for MINERVA/THESEUS evaluation.")
    parser.add_argument("--triplet-path", "--data-input-dir", dest="data_input_dir", default="./datasets/nlq/kinship/",
                        help="Directory containing graph files and vocab/.")
    parser.add_argument("--question-path", default="./datasets/nlq/kinship/kinship_qa_nhop.csv",
                        help="Raw QA CSV file.")
    parser.add_argument("--cached-qa-metadata-path", default=None,
                        help="Cached QA metadata JSON. Defaults to ./.cache/itl/<question basename>.json.")
    parser.add_argument("--question-tokenizer-name", default="bert-base-uncased")
    parser.add_argument("--force-data-prepro", action="store_true")
    parser.add_argument("--num-rollout-steps", type=int, default=4,
                        help="Preserved for CLI compatibility; shortest paths are evaluated at their actual length.")
    parser.add_argument("--max-hops", type=int, default=None,
                        help="Episode hop budget for evaluator compatibility. Does not cap BFS unless --cap-search-at-hop-budget is set.")
    parser.add_argument("--cap-search-at-hop-budget", action="store_true",
                        help="If set, only search paths up to the configured hop budget.")
    parser.add_argument("--max-num-actions", type=int, default=200,
                        help="Maximum action slots per entity, matching MINERVA grapher truncation.")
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
                        help="Accepted for compatibility. NO_OP self-loops are ignored by shortest-path search.")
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
    parser.add_argument("--output", default="shortcut_oracle_stats.json")
    parser.add_argument("--output-format", choices=["json", "csv"], default="json")
    parser.add_argument("--paths-output", default=None, metavar="FILE",
                        help="Optional MINERVA-style text log of the deterministic shortest path per question.")
    return parser.parse_args()


def evaluate_split(name: str, df: Any, metadata: Dict[str, Any], grapher, args: argparse.Namespace,
                   path_output=None, tokenizer=None, vocab_maps=None):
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

    for local_idx, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc=f"Oracle {name}", leave=False)):
        start = int(row["Source-Entity"])
        answers = answer_set(row[answer_column], multi_answers)
        path = shortest_path_to_answer(
            grapher=grapher,
            start=start,
            answers=answers,
            include_self_loops=False,
        )
        if args.cap_search_at_hop_budget and path is not None and len(path) > hop_budget:
            path = None

        reached = path is not None and ((path[-1][2] if path else start) in answers)
        metrics = compute_path_fidelity(episode, path or [], local_idx, args.path_segment_policy) if path is not None else {
            "PED": None,
            "RTED": None,
            "RED": None,
            "F1_SG": None,
            "F1_Rel": None,
        }
        exact_match = exact_reference_match(episode, path or [], local_idx) if path is not None else None
        reference_len = effective_reference_length(episode, local_idx)
        shortest_len = len(path) if path is not None else None

        if path_output is not None:
            id2ent, id2rel, ent2name, rel2name = vocab_maps
            cleaned_path = cleaned_path_and_relations(episode, path, args.path_segment_policy)[0] if path is not None else None
            path_output.write(format_path_report(
                question_id=row_id(row, local_idx),
                question_tokens=row[metadata.get("question_column") or "Question"],
                tokenizer=tokenizer,
                start=start,
                answers=answers,
                episode=episode,
                question_index=local_idx,
                raw_path=path,
                cleaned_path=cleaned_path,
                metrics=metrics,
                reference_length=reference_len,
                id2ent=id2ent,
                id2rel=id2rel,
                ent2name=ent2name,
                rel2name=rel2name,
            ))

        per_question: Dict[str, Any] = {
            "split": name,
            "question_id": row_id(row, local_idx),
            "start_entity": start,
            "valid_answer_entities": sorted(answers),
            "reference_path_length": reference_len,
            "predicted_path_length": shortest_len,
            "answer_reached": bool(reached),
            "exact_reference_match": exact_match,
            "reaches_answer_different_path": bool(reached and exact_match is False),
        }
        if reference_len not in (None, 0) and shortest_len is not None:
            per_question["shortest_to_reference_length_ratio"] = float(shortest_len) / float(reference_len)
        else:
            per_question["shortest_to_reference_length_ratio"] = None
        per_question.update(question_family_fields(row, metadata))
        per_question.update(metrics)
        rows.append(per_question)

    return rows


def print_summary(summary: Dict[str, Any], output_path: str) -> None:
    print("\n" + "=" * 88)
    print("Answer-oracle shortest-path path-fidelity baseline")
    print("=" * 88)
    print(f"Evaluated questions:            {summary['num_evaluated_questions']}")
    print(f"Reference scope:                {summary['reference_scope']}")
    print(f"Missing-path questions:         {summary['missing_path_count']} ({format_metric(summary['missing_path_rate'])})")
    print(f"Answer success rate (micro):    {format_metric(summary['answer_success_rate_instance_micro'])}")
    print(f"Answer success rate (family):   {format_metric(summary['answer_success_rate_family_macro'])}")
    print(f"Average shortest-path length:   {format_metric(summary['average_shortest_path_length'])}")
    print(f"Average reference-path length:  {format_metric(summary['average_reference_path_length'])}")
    print(f"Average shortest/ref ratio:     {format_metric(summary['average_shortest_to_reference_length_ratio'])}")
    print(f"Exact reference-path matches:   {summary['exact_match_count']} ({format_metric(summary['exact_match_rate'])})")
    print(f"Correct answer, different path: {summary['different_path_success_count']} ({format_metric(summary['different_path_success_rate'])})")
    print("-" * 88)
    print("Instance-micro path fidelity:")
    print(f"  Average PED:    {format_metric(summary.get('average_PED_instance_micro'))}")
    print(f"  Average RTED:   {format_metric(summary.get('average_RTED_instance_micro'))}")
    print(f"  Average RED:    {format_metric(summary.get('average_RED_instance_micro'))}")
    print(f"  Average F1_SG:  {format_metric(summary.get('average_F1_SG_instance_micro'))}")
    print(f"  Average F1_Rel: {format_metric(summary.get('average_F1_Rel_instance_micro'))}")
    print("Family-macro path fidelity:")
    print(f"  Families:       {summary.get('num_evaluated_families') if summary.get('num_evaluated_families') is not None else 'n/a'}")
    print(f"  Average PED:    {format_metric(summary.get('average_PED_family_macro'))}")
    print(f"  Average RTED:   {format_metric(summary.get('average_RTED_family_macro'))}")
    print(f"  Average RED:    {format_metric(summary.get('average_RED_family_macro'))}")
    print(f"  Average F1_SG:  {format_metric(summary.get('average_F1_SG_family_macro'))}")
    print(f"  Average F1_Rel: {format_metric(summary.get('average_F1_Rel_family_macro'))}")
    if summary.get("metric_availability_notes"):
        print("Metric availability notes:")
        for metric, note in summary["metric_availability_notes"].items():
            print(f"  {metric}: {note}")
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
                split_name, df, metadata, grapher, args,
                path_output=path_output, tokenizer=tokenizer,
                vocab_maps=(id2ent, id2rel, ent2name, rel2name),
            ))

    summary = aggregate_per_question(per_question, METRIC_NAMES)
    n = len(per_question)
    missing = sum(1 for row in per_question if row["predicted_path_length"] is None)
    successes = sum(1 for row in per_question if row["answer_reached"])
    answer_success_instance_micro, answer_success_family_macro = aggregate_value(
        per_question,
        "answer_reached",
    )
    exact_matches = sum(1 for row in per_question if row["exact_reference_match"] is True)
    different_successes = sum(1 for row in per_question if row["reaches_answer_different_path"])

    shortest_lengths = [row["predicted_path_length"] for row in per_question if row["predicted_path_length"] is not None]
    reference_lengths = [row["reference_path_length"] for row in per_question if row["reference_path_length"] is not None]
    ratios = [row["shortest_to_reference_length_ratio"] for row in per_question if row["shortest_to_reference_length_ratio"] is not None]
    summary.update({
        "baseline": "answer_oracle_shortest_path",
        "seed": args.seed,
        "max_samples": args.max_samples,
        "hop_budget": hop_budget,
        "graph": "full_graph.txt" if args.use_full_graph else "graph.txt",
        "reference_scope": args.reference_scope,
        "use_directed_graph": not args.include_inverse_relations,
        "action_order": args.action_order,
        "deduplicate_actions": args.deduplicate_actions,
        "max_num_actions": args.max_num_actions,
        "self_loops_ignored_by_search": True,
        "tie_breaking": "BFS with outgoing actions sorted by (relation_id, target_entity_id)",
        "metric_availability_notes": metric_availability_notes(metadata, args.reference_scope),
        # Backward-compatible alias: historically answer_success_rate was
        # instance-micro.
        "answer_success_rate": answer_success_instance_micro,
        "answer_success_rate_instance_micro": answer_success_instance_micro,
        "answer_success_rate_family_macro": answer_success_family_macro,
        "missing_path_count": missing,
        "missing_path_rate": float(missing / n) if n else None,
        "average_shortest_path_length": float(np.mean(shortest_lengths)) if shortest_lengths else None,
        "average_reference_path_length": float(np.mean(reference_lengths)) if reference_lengths else None,
        # Backward-compatible alias retained for existing result consumers.
        "average_annotated_path_length": float(np.mean(reference_lengths)) if reference_lengths else None,
        "average_shortest_to_reference_length_ratio": float(np.mean(ratios)) if ratios else None,
        "exact_match_count": exact_matches,
        "exact_match_rate": float(exact_matches / n) if n else None,
        "different_path_success_count": different_successes,
        "different_path_success_rate": float(different_successes / n) if n else None,
    })

    payload = {"summary": summary, "per_question": per_question}
    output_path = write_results(args.output, args.output_format, payload)
    print_summary(summary, output_path)
    if args.paths_output:
        print(f"Path log (shortest path/question): {args.paths_output}")


if __name__ == "__main__":
    main()
