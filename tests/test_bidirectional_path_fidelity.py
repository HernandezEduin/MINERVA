"""Regression tests for canonical paths with direction-aware RTED and calibration."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from code.baselines.baseline_path_fidelity import (
    aggregate_per_question, build_grapher, compute_path_fidelity, make_episode,
    shortest_path_to_answer,
)
from code.baselines.random_walk_stats import sample_walk
from code.data.data_utils import process_and_cache_triviaqa_data
from code.data.feed_data import QuestionBatcher
from code.model.environment import EpisodeNLQ, EnvNLQ


class _Tokenizer:
    name_or_path = "test-tokenizer"

    def encode(self, question, add_special_tokens=False):
        return [1, 2]


class BidirectionalPathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.entities = {"PAD": 0, "UNK": 1, "a": 2, "b": 3, "c": 4, "d": 5, "x": 6}
        self.relations = {
            "PAD": 0, "UNK": 1, "NO_OP": 2, "STOP": 3, "RESTART": 4,
            "DUMMY_START_RELATION": 5, "r": 6, "_r": 7, "s": 8, "_s": 9,
        }
        self.edges = [
            ("b", "r", "a"), ("a", "_r", "b"),
            ("b", "s", "c"), ("c", "_s", "b"),
            ("b", "s", "d"), ("d", "_s", "b"),
            ("x", "r", "a"), ("a", "_r", "x"),
            ("x", "s", "c"), ("c", "_s", "x"),
        ]
        (self.root / "full_graph.txt").write_text(
            "".join("\t".join(edge) + "\n" for edge in self.edges), encoding="utf-8"
        )
        self.graph = build_grapher(
            str(self.root), self.entities, self.relations, max_num_actions=8,
            use_full_graph=True, use_directed_graph=False, action_order="lex",
            deduplicate_actions=True,
        )
        self.refs = [[(3, 6, 2), (3, 8, 4)], [(3, 6, 2), (3, 8, 5)]]
        # Path traversals use inverse tokens while released triples stay canonical.
        self.correct = [(2, 7, 3), (3, 8, 4)]
        self.alternate = [(2, 7, 3), (3, 8, 5)]
        self.wrong_intermediate = [(2, 7, 6), (6, 8, 4)]

    def episode(self, paths, directions=None, keys=None, start=2, answers=(4, 5)):
        return EpisodeNLQ(
            self.graph, [[]], np.zeros((1, 1)), np.array([start]),
            [list(answers)], batch_size=1, path_len=2, num_rollouts=1,
            positive_reward=1.0, negative_reward=0.0, mode="test",
            multi_answers=True, paths=paths, path_keys=keys,
            path_directions=directions,
        )

    def test_project_edge_canonical_and_directional_pairs(self):
        episode = self.episode([self.refs], [["<-", "->"]])
        canonical = (3, 6, 2)
        backward = (2, 7, 3)
        self.assertEqual(episode.project_edge(canonical), canonical)
        self.assertEqual(episode.project_edge(backward), canonical)
        self.assertEqual(episode.project_edge(canonical, False), (6, 2))
        self.assertEqual(episode.project_edge(canonical, False, direction="<-"), (6, 3))
        self.assertEqual(episode.project_edge(backward, False), (6, 3))

    def test_bidirectional_best_reference_and_wrong_intermediate(self):
        episode = self.episode([self.refs], [["<-", "->"]], [[6, 8]])
        for prediction in (self.correct, self.alternate):
            metrics = compute_path_fidelity(episode, prediction, 0)
            self.assertEqual(metrics["PED"], 0)
            self.assertEqual(metrics["RTED"], 0)
            self.assertEqual(metrics["RED"], 0)
            self.assertAlmostEqual(metrics["F1_SG"], 1)
        metrics = compute_path_fidelity(episode, self.wrong_intermediate, 0)
        self.assertEqual(metrics["PED"], 2)
        # The first canonical tail is still 'a'; the actual wrong destination is 'x'.
        self.assertEqual(metrics["RTED"], 1)
        self.assertEqual(metrics["RED"], 0)
        self.assertEqual(episode.get_path_edit_distance([], 0, include_head=False), 2)
        self.assertEqual(episode.get_path_edit_distance(
            self.correct + [(4, self.graph.rNO_OP, 4)], 0, include_head=False), 0)

    def test_legacy_direction_and_malformed_direction(self):
        legacy = self.episode([[(3, 6, 2)]], start=3, answers=(2,))
        self.assertEqual(legacy.get_path_directions(0, 1), ["->"])
        self.assertEqual(legacy.get_path_edit_distance([(3, 6, 2)], 0, include_head=False), 0)
        # Canonical PED sees the same edge in either direction. RTED distinguishes the destination.
        self.assertEqual(legacy.get_path_edit_distance([(2, 7, 3)], 0), 0)
        self.assertEqual(legacy.get_path_edit_distance([(2, 7, 3)], 0, include_head=False), 1)
        invalid = self.episode([self.refs], [["<-"]])
        self.assertEqual(invalid.get_path_edit_distance(self.correct, 0), 0)
        with self.assertRaises(ValueError):
            invalid.get_path_edit_distance(self.correct, 0, include_head=False)

    def test_reconstructed_bidirectional_references(self):
        episode = self.episode(None, [["<-", "->"]], [[6, 8]])
        self.assertIn(self.correct, episode.get_reconstructed_reference_paths(0))
        metrics = compute_path_fidelity(episode, self.correct, 0)
        self.assertEqual(metrics["PED"], 0)
        self.assertEqual(metrics["RTED"], 0)
        self.assertAlmostEqual(metrics["F1_SG"], 1)
        self.assertEqual(metrics["RED"], 0)
        self.assertAlmostEqual(episode.get_reconstructed_subgraph_overlap(self.correct, 0, include_head=False)[2], 1)

    def test_calibration_uses_directions_and_active_actions(self):
        df = pd.DataFrame({
            "Source-Entity": [2], "Answer-Entity": [[4, 5]],
            "Paths": [self.refs], "Direction": [np.array(["<-", "->"])],
            "Path-Key": [[6, 8]], "Hops": [2],
        })
        metadata = {
            "is_multi_answer": True, "paths_column": "Paths", "path_keys_column": "Path-Key",
            "direction_column": "Direction", "hops_column": "Hops",
        }
        episode = make_episode(self.graph, df, metadata, path_length=2)
        self.assertEqual(episode.get_path_directions(0, 2), ["<-", "->"])
        self.assertEqual(self.graph.action_order, "lex")
        self.assertTrue(self.graph.deduplicate_actions)
        oracle = shortest_path_to_answer(self.graph, 2, {4, 5})
        self.assertEqual(compute_path_fidelity(episode, oracle, 0)["RTED"], 0)
        rng = np.random.default_rng(42)
        metrics = [compute_path_fidelity(episode, sample_walk(self.graph, 2, 2, rng, False), 0) for _ in range(4)]
        self.assertIsNotNone(aggregate_per_question(metrics, ["RTED"])["average_RTED_instance_micro"])

    def test_csv_mapping_and_episode_batching(self):
        refs = [[["b", "r", "a"], ["b", "s", "c"]], [["b", "r", "a"], ["b", "s", "d"]]]
        row = {
            "Question-Number": 1, "Question": "Where?", "Source": "a", "Source-Entity": "a",
            "Answer": json.dumps(["c", "d"]), "Answer-Entity": json.dumps(["c", "d"]),
            "Multi-Paths": json.dumps([refs]), "Direction": json.dumps(["<-", "->"]),
            "Rel-Key": json.dumps(["r", "s"]), "Hops": 2, "SplitLabel": "test",
        }
        train_row = dict(row, **{"Question-Number": 2, "SplitLabel": "train"})
        qa = self.root / "qa.csv"
        pd.DataFrame([row, train_row]).to_csv(qa, index=False)
        # Only the preprocessing logic is under test; avoid a dependency on Parquet I/O here.
        with patch.object(pd.DataFrame, "to_parquet"):
            splits, metadata = process_and_cache_triviaqa_data(
                str(qa), str(self.root / "qa.json"), _Tokenizer(),
                self.entities, self.relations, seed=42,
            )
        result = splits.test.iloc[0]
        self.assertEqual(result["Paths"], [[list(t) for t in p] for p in self.refs])
        self.assertEqual(result["Path-Key"], [6, 8])
        self.assertEqual(result["Direction"], ["<-", "->"])
        self.assertEqual(metadata["path_keys_source_column"], "Rel-Key")
        self.assertEqual(metadata["direction_column"], "Direction")

        batcher = QuestionBatcher.__new__(QuestionBatcher)
        batcher.eval_df = splits.test
        batcher.test_batch_size = 1
        batcher.source_entity_column = "Source-Entity"
        batcher.answer_entity_column = "Answer-Entity"
        batcher.multi_answers = True
        batcher.paths_column = "Paths"
        batcher.path_exists = True
        batcher.path_keys_column = "Path-Key"
        batcher.path_key_exists = True
        batcher.hops_column = "Hops"
        batcher.question_number_column = "Question-Number"
        batcher.direction_column = "Direction"
        batcher.question_family_id_column = None
        batcher.question_family_size_column = None
        batcher.question_format = "graph_only"
        batcher.tokenize_questions = lambda questions: [[] for _ in questions]
        batcher.get_embedding_dim = lambda: 1
        env = EnvNLQ.__new__(EnvNLQ)
        env.mode = "test"
        env.batcher = batcher
        env.grapher = self.graph
        env.test_batch_size = 1
        env.path_len = 2
        env.test_rollouts = 1
        env.multi_answers = True
        env.positive_reward = 1.0
        env.negative_reward = 0.0
        episode = next(env.get_episodes())
        self.assertEqual(episode.get_path_directions(0, 2), ["<-", "->"])
        self.assertEqual(episode.get_path_edit_distance(self.correct, 0, include_head=False), 0)


if __name__ == "__main__":
    unittest.main()
