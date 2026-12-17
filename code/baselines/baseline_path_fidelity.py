import csv
import json
import math
import os
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from code.data.data_utils import load_dictionary, load_qa_data
from code.data.grapher import RelationEntityGrapher
from code.model.environment import EpisodeNLQ


MetricDict = Dict[str, Optional[float]]
Edge = Tuple[int, int, int]


def default_cache_path(question_path: str) -> str:
    base = os.path.splitext(os.path.basename(question_path))[0]
    return os.path.join(".", ".cache", "itl", f"{base}.json")


def load_eval_frames(
    data_input_dir: str,
    question_path: str,
    cached_qa_metadata_path: Optional[str],
    question_tokenizer_name: str,
    seed: int,
    force_data_prepro: bool,
    test_only: bool,
):
    ent2id, rel2id, id2ent, id2rel, ent2name, rel2name = load_dictionary(data_input_dir)
    cached_qa_metadata_path = cached_qa_metadata_path or default_cache_path(question_path)
    train_df, dev_df, test_df, metadata = load_qa_data(
        cached_metadata_path=cached_qa_metadata_path,
        raw_QAData_path=question_path,
        question_tokenizer_name=question_tokenizer_name,
        entity2id=ent2id,
        relation2id=rel2id,
        seed=seed,
        logger=None,
        force_recompute=force_data_prepro,
    )

    frames = [("test", test_df)] if test_only else [
        ("train", train_df),
        ("dev", dev_df),
        ("test", test_df),
    ]
    return frames, metadata, ent2id, rel2id, id2ent, id2rel, ent2name, rel2name


def build_grapher(
    data_input_dir: str,
    ent2id: Dict[str, int],
    rel2id: Dict[str, int],
    max_num_actions: int,
    use_full_graph: bool,
    use_directed_graph: bool,
    use_stop_signal: bool = False,
    use_restart_signal: bool = False,
    action_order: str = "file",
    deduplicate_actions: bool = False,
) -> RelationEntityGrapher:
    graph_file = "full_graph.txt" if use_full_graph else "graph.txt"
    return RelationEntityGrapher(
        triple_store=os.path.join(data_input_dir, graph_file),
        relation_vocab=rel2id,
        entity_vocab=ent2id,
        max_num_actions=max_num_actions,
        use_stop_signal=use_stop_signal,
        use_restart_signal=use_restart_signal,
        use_directed_graph=use_directed_graph,
        action_order=action_order,
        deduplicate_actions=deduplicate_actions,
    )


def answer_set(answer_value: Any, multi_answers: bool) -> Set[int]:
    if multi_answers:
        return {int(x) for x in answer_value}
    return {int(answer_value)}


def _is_encoded_edge(value: Any) -> bool:
    """Return True when value structurally resembles one encoded KG edge."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and not any(isinstance(x, (list, tuple, np.ndarray, dict)) for x in value)
    )


def flatten_reference_paths(value: Any) -> List[List[List[int]]]:
    """Normalize arbitrarily grouped path annotations to a flat list of paths.

    Released multi-annotated references and graph-expanded references may have
    different outer grouping levels. The evaluator only needs the complete set
    of entity-level reference paths, so grouping is removed while each path and
    its edge order are preserved.
    """
    refs: List[List[List[int]]] = []

    def visit(obj: Any) -> None:
        if isinstance(obj, np.ndarray):
            obj = obj.tolist()
        if not isinstance(obj, (list, tuple)) or len(obj) == 0:
            return
        if all(_is_encoded_edge(edge) for edge in obj):
            refs.append([[int(x) for x in edge] for edge in obj])
            return
        for child in obj:
            visit(child)

    visit(value)
    return refs


def resolve_reference_scope(
    metadata: Dict[str, Any],
    reference_scope: str,
) -> Tuple[str, Optional[str], bool]:
    """Resolve answer/path columns and answer cardinality for one reference scope.

    The released scope selects benchmark-released answers and entity-level
    reference paths. The graph scope selects graph-expanded answers and
    graph-expanded reference paths. Relation-chain annotations remain the
    released Path-Key semantics in both cases.
    """
    if reference_scope == "released":
        answer_column = metadata.get("answer_entity_column") or "Answer-Entity"
        paths_column = metadata.get("paths_column")
        multi_answers = bool(metadata.get("is_multi_answer", False))
    elif reference_scope == "graph":
        answer_column = metadata.get("graph_answer_entity_column")
        paths_column = metadata.get("graph_multi_paths_column")
        multi_answers = bool(metadata.get("is_multi_answer_graph", False))
        if answer_column is None:
            raise ValueError(
                "reference_scope='graph' requires Graph-Answer-Entity in the "
                "processed QA cache. Reprocess with --force-data-prepro if the "
                "cache predates graph-expanded reference support."
            )
    else:
        raise ValueError(
            f"Invalid reference_scope={reference_scope!r}; expected 'released' or 'graph'."
        )

    return answer_column, paths_column, multi_answers


def row_id(row: Any, fallback: int) -> Any:
    if "Question-Number" in row.index:
        value = row["Question-Number"]
        try:
            return int(value)
        except Exception:
            return value
    return int(fallback)


def question_family_fields(
    row: Any,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Return family metadata used for macro averaging.

    When Question-Family-Size is available, each instance receives weight
    1 / family_size. On a complete evaluation split, summing these weights
    gives every question family total weight 1, so a weighted instance mean is
    exactly the family-macro mean.

    Question-Family-ID is retained for diagnostics and for validating that a
    split contains complete families.
    """
    fields: Dict[str, Any] = {
        "question_family_id": None,
        "question_family_size": None,
        "family_weight": None,
    }

    family_id_column = metadata.get("question_family_id_column")
    if family_id_column is not None and family_id_column in row.index:
        value = row[family_id_column]
        if value is not None:
            fields["question_family_id"] = value

    family_size_column = metadata.get("question_family_size_column")
    if family_size_column is not None and family_size_column in row.index:
        value = row[family_size_column]
        if value is not None and not (isinstance(value, float) and math.isnan(value)):
            family_size = int(value)
            if family_size <= 0:
                raise ValueError(
                    f"Invalid {family_size_column}={family_size}; expected a positive integer."
                )
            fields["question_family_size"] = family_size
            fields["family_weight"] = 1.0 / float(family_size)

    return fields


def family_macro_info(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Describe whether inverse-family-size macro averaging is available."""
    if not rows:
        return {
            "available": False,
            "complete": False,
            "weight_sum": None,
            "num_families": None,
        }

    weights = [row.get("family_weight") for row in rows]
    if any(weight is None or float(weight) <= 0 for weight in weights):
        return {
            "available": False,
            "complete": False,
            "weight_sum": None,
            "num_families": None,
        }

    weight_sum = float(sum(float(weight) for weight in weights))
    family_ids = [row.get("question_family_id") for row in rows]

    # If IDs are present, verify that the current rows contain complete
    # families. This catches debug runs such as --max-samples that cut through
    # a family and would otherwise make inverse-family-size weighting misleading.
    if all(family_id is not None for family_id in family_ids):
        num_families = len(set(family_ids))
        complete = bool(np.isclose(weight_sum, float(num_families), rtol=0.0, atol=1e-8))
    else:
        num_families = None
        complete = True

    return {
        "available": bool(complete),
        "complete": bool(complete),
        "weight_sum": weight_sum,
        "num_families": num_families,
    }


def weighted_mean_optional(
    rows: List[Dict[str, Any]],
    value_key: str,
    weight_key: str = "family_weight",
) -> Optional[float]:
    """Compute a weighted mean while ignoring rows with unavailable values."""
    weighted_sum = 0.0
    weight_sum = 0.0

    for row in rows:
        value = row.get(value_key)
        weight = row.get(weight_key)
        if value is None or weight is None:
            continue

        value = float(value)
        weight = float(weight)
        if math.isnan(value) or math.isnan(weight) or weight <= 0:
            continue

        weighted_sum += value * weight
        weight_sum += weight

    if weight_sum <= 0:
        return None
    return float(weighted_sum / weight_sum)


def aggregate_value(
    rows: List[Dict[str, Any]],
    value_key: str,
) -> Tuple[Optional[float], Optional[float]]:
    """Return instance-micro and family-macro means for one per-question field."""
    instance_micro = mean_optional(row.get(value_key) for row in rows)
    family_info = family_macro_info(rows)
    family_macro = (
        weighted_mean_optional(rows, value_key)
        if family_info["available"]
        else None
    )
    return instance_micro, family_macro


def valid_actions(
    grapher: RelationEntityGrapher,
    entity: int,
    include_self_loops: bool,
    include_stop_restart: bool = False,
) -> List[Tuple[int, int]]:
    raw = grapher.return_next_raw_actions(np.asarray([int(entity)], dtype=np.int32))[0]
    invalid_entities = {grapher.ePAD, grapher.eUNKNOWN}
    invalid_relations = {grapher.rPAD, grapher.rUNKNOWN, grapher.rDUMMY}
    if not include_self_loops:
        invalid_relations.add(grapher.rNO_OP)
    if not include_stop_restart:
        invalid_relations.update({grapher.rSTOP, grapher.rRESTART})

    out: List[Tuple[int, int]] = []
    seen = set()
    for target, relation in raw:
        target = int(target)
        relation = int(relation)
        if target in invalid_entities or relation in invalid_relations:
            continue
        key = (relation, target)
        if key in seen:
            continue
        seen.add(key)
        out.append((relation, target))
    return out


def make_episode(
    grapher: RelationEntityGrapher,
    df: Any,
    metadata: Dict[str, Any],
    path_length: int,
    reference_scope: str = "released",
    use_stop_signal: bool = False,
    use_restart_signal: bool = False,
) -> EpisodeNLQ:
    source_column = metadata.get("source_entities_column") or "Source-Entity"
    answer_column, paths_column, multi_answers = resolve_reference_scope(
        metadata,
        reference_scope,
    )

    if answer_column not in df.columns:
        raise ValueError(
            f"Selected answer column {answer_column!r} is missing from the cached QA split."
        )

    starts = df[source_column].to_numpy(dtype=np.int32)
    answers = (
        df[answer_column].tolist()
        if multi_answers
        else df[answer_column].to_numpy(dtype=np.int32)
    )

    # EpisodeNLQ expects either one path or a flat list of reference paths.
    # Graph-Multi-Paths may retain relation-chain grouping in the cache, so
    # normalize both released and graph scopes to the same evaluator shape.
    paths = None
    if paths_column is not None and paths_column in df.columns:
        paths = [flatten_reference_paths(value) for value in df[paths_column].tolist()]

    path_keys_column = metadata.get("path_keys_column")
    path_keys = (
        df[path_keys_column].tolist()
        if path_keys_column is not None and path_keys_column in df.columns
        else None
    )
    direction_column = metadata.get("direction_column")
    directions = df[direction_column].tolist() if direction_column is not None and direction_column in df.columns else None
    hops_column = metadata.get("hops_column")
    hops = df[hops_column].tolist() if hops_column is not None and hops_column in df.columns else None
    dummy_questions = [[] for _ in range(len(df))]
    dummy_embeddings = np.zeros((len(df), 1), dtype=np.float32)
    return EpisodeNLQ(
        graph=grapher,
        question_tokens=dummy_questions,
        question_embeddings=dummy_embeddings,
        start_entities=starts,
        end_entities=answers,
        batch_size=len(df),
        path_len=path_length,
        num_rollouts=1,
        positive_reward=1.0,
        negative_reward=0.0,
        mode="test",
        multi_answers=multi_answers,
        paths=paths,
        path_keys=path_keys,
        path_hops=hops,
        path_directions=directions,
    )


def effective_reference_length(episode: EpisodeNLQ, idx: int) -> Optional[int]:
    """Return the evaluator's reference hop count for one question."""
    if not (episode.paths_exists or episode.path_key_exists):
        return None
    return int(episode.get_path_length(idx))


def cleaned_path_and_relations(
    episode: EpisodeNLQ,
    raw_path: Sequence[Edge],
    path_segment_policy: str,
) -> Tuple[List[Edge], List[int]]:
    cleaned = episode.clean_pred_path_for_eval(raw_path, policy=path_segment_policy)
    return cleaned, [int(step[1]) for step in cleaned]


def compute_path_fidelity(
    episode: EpisodeNLQ,
    pred_path: Sequence[Edge],
    idx: int,
    path_segment_policy: str = "final_segment_truncate",
) -> MetricDict:
    cleaned, relations = cleaned_path_and_relations(episode, pred_path, path_segment_policy)
    metrics: MetricDict = {"PED": None, "RTED": None, "RED": None, "F1_SG": None, "F1_Rel": None}

    if episode.paths_exists:
        metrics["PED"] = float(episode.get_path_edit_distance(cleaned, idx))
        metrics["RTED"] = float(episode.get_path_edit_distance(cleaned, idx, include_head=False))
        metrics["F1_SG"] = float(episode.get_subgraph_overlap(cleaned, idx)[2])
    elif episode.multi_answers and episode.path_key_exists and episode.mode == "test":
        ped = episode.get_reconstructed_path_edit_distance(cleaned, idx)
        overlap = episode.get_reconstructed_subgraph_overlap(cleaned, idx)
        metrics["PED"] = float(ped) if ped is not None else None
        rted = episode.get_reconstructed_path_edit_distance(cleaned, idx, include_head=False)
        metrics["RTED"] = float(rted) if rted is not None else None
        metrics["F1_SG"] = float(overlap[2]) if overlap is not None else None

    if episode.paths_exists or episode.path_key_exists:
        metrics["RED"] = float(episode.get_relation_edit_distance(relations, idx))
        metrics["F1_Rel"] = float(episode.get_relation_coverage(relations, idx)[2])

    return metrics


def mean_optional(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not vals:
        return None
    return float(np.mean(vals))


def std_optional(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not vals:
        return None
    return float(np.std(vals))


def aggregate_per_question(rows: List[Dict[str, Any]], metric_names: Sequence[str]) -> Dict[str, Any]:
    """Aggregate per-question metrics at instance-micro and family-macro levels.

    The historical average_<metric> keys are retained as aliases for the
    instance-micro values. When Question-Family-Size is available on every row,
    average_<metric>_family_macro uses inverse-family-size weighting so each
    question family contributes total weight 1.
    """
    family_info = family_macro_info(rows)
    summary: Dict[str, Any] = {
        "num_evaluated_questions": len(rows),
        "family_macro_available": family_info["available"],
        "family_macro_complete": family_info["complete"],
        "family_macro_weight_sum": family_info["weight_sum"],
        "num_evaluated_families": family_info["num_families"],
    }

    for name in metric_names:
        instance_micro, family_macro = aggregate_value(rows, name)

        # Backward-compatible alias.
        summary[f"average_{name}"] = instance_micro
        summary[f"average_{name}_instance_micro"] = instance_micro
        summary[f"average_{name}_family_macro"] = family_macro

    return summary


def shortest_path_to_answer(
    grapher: RelationEntityGrapher,
    start: int,
    answers: Set[int],
    include_self_loops: bool = False,
) -> Optional[List[Edge]]:
    start = int(start)
    if start in answers:
        return []

    queue = deque([(start, [])])
    visited = {start}

    while queue:
        entity, path = queue.popleft()
        actions = valid_actions(
            grapher,
            entity,
            include_self_loops=include_self_loops,
            include_stop_restart=False,
        )
        actions = [(relation, target) for relation, target in actions if target != entity]
        for relation, target in sorted(actions, key=lambda x: (x[0], x[1])):
            edge = (int(entity), int(relation), int(target))
            new_path = path + [edge]
            if target in answers:
                return new_path
            if target not in visited:
                visited.add(target)
                queue.append((target, new_path))
    return None


def canonical_semantic_path(episode: EpisodeNLQ, pred_path: Sequence[Edge]) -> List[Edge]:
    return [
        episode.canon_edge(h, r, t)
        for h, r, t in pred_path
        if r not in episode.special_tokens and r != episode.grapher.rNO_OP
    ]


def exact_reference_match(episode: EpisodeNLQ, pred_path: Sequence[Edge], idx: int) -> Optional[bool]:
    """Return whether a prediction exactly matches any active reference."""
    if episode.paths_exists:
        pred = canonical_semantic_path(episode, pred_path)
        return any(
            pred == [episode.canon_edge(*edge) for edge in ref_path]
            for ref_path in episode.get_paths(idx)
        )
    if episode.path_key_exists:
        pred_rels = [
            episode.canon_rel(r)
            for _, r, _ in pred_path
            if r not in episode.special_tokens and r != episode.grapher.rNO_OP
        ]
        return any(
            pred_rels == list(chain)
            for chain in episode.get_reference_relation_chains(idx)
        )
    return None


def safe_float(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {k: safe_float(v) for k, v in value.items()}
    if isinstance(value, list):
        return [safe_float(v) for v in value]
    return value


def write_results(path: Optional[str], output_format: str, payload: Dict[str, Any]) -> Optional[str]:
    if not path:
        return None
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = safe_float(payload)

    if output_format == "json":
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        return path

    if output_format == "csv":
        rows = payload.get("per_question", [])
        with open(path, "w", newline="") as f:
            fieldnames = sorted({key for row in rows for key in row.keys()})
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        summary_path = path + ".summary.json"
        with open(summary_path, "w") as f:
            json.dump(payload.get("summary", {}), f, indent=2, sort_keys=True)
        return f"{path} (+ {summary_path})"

    raise ValueError(f"Unsupported output format: {output_format}")



def metric_availability_notes(
    metadata: Dict[str, Any],
    reference_scope: str = "released",
) -> Dict[str, str]:
    notes: Dict[str, str] = {}
    _, paths_column, is_multi_answer = resolve_reference_scope(metadata, reference_scope)
    has_paths = paths_column is not None
    has_path_keys = metadata.get("path_keys_column") is not None

    if not has_paths and not (is_multi_answer and has_path_keys):
        notes["PED"] = (
            "unavailable: no entity-level reference paths and no multi-answer "
            "Path-Key reconstruction"
        )
        notes["RTED"] = notes["PED"]
        notes["F1_SG"] = (
            "unavailable: no entity-level reference paths and no multi-answer "
            "Path-Key reconstruction"
        )
    if not has_paths and not has_path_keys:
        notes["RED"] = "unavailable: no entity-level paths or Path-Key relation references"
        notes["F1_Rel"] = "unavailable: no entity-level paths or Path-Key relation references"
    return notes


def format_metric(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.6f}"
