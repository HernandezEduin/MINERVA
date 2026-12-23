"""Navigation behavior on raw MINERVA trajectories and uncapped KG actions."""

import random
import tempfile
import unittest
from pathlib import Path

from code.data.grapher import RelationEntityGrapher
from code.model.metrics import NAVIGATION_BEHAVIOR_METRICS
from code.model.environment import EpisodeNLQ


class NavigationBehaviorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.graph_path = Path(tmp.name) / "graph.txt"
        self.graph_path.write_text(
            "a\tr\tb\nb\t_r\ta\nb\tr\tx\nb\tr\tc\nc\t_r\tb\nc\tr\td\nd\t_r\tc\n",
            encoding="utf-8",
        )
        self.entities = {"PAD": 0, "UNK": 1, "a": 2, "b": 3, "c": 4, "d": 5, "x": 6}
        self.relations = {
            "PAD": 0, "UNK": 1, "NO_OP": 2, "STOP": 3, "RESTART": 4,
            "DUMMY_START_RELATION": 5, "r": 6, "_r": 7,
        }
        self.graph = self.grapher()

    def grapher(self, **kwargs):
        return RelationEntityGrapher(
            str(self.graph_path), self.relations, self.entities,
            max_num_actions=kwargs.pop("max_num_actions", 8),
            **kwargs,
        )

    def episode(self, start, answers, graph=None):
        episode = EpisodeNLQ.__new__(EpisodeNLQ)
        episode.grapher = graph if graph is not None else self.graph
        episode.special_tokens = {episode.grapher.rNO_OP, episode.grapher.rSTOP, episode.grapher.rRESTART}
        episode.invalid_rel_tokens = [episode.grapher.rPAD, episode.grapher.rUNKNOWN, episode.grapher.rDUMMY]
        episode.invalid_ent_tokens = [episode.grapher.ePAD, episode.grapher.eUNKNOWN]
        episode.num_rollouts = 2
        episode.start_entities = [self.entities["x"]] * 2 + [start] * 2
        episode.multi_answers = len(answers) != 1
        episode.end_entities = ([{self.entities["x"]}, set(answers)] if episode.multi_answers
                                else [self.entities["x"]] * 2 + list(answers) * 2)
        return episode

    def score(self, entities, relations, answers=("c",), graph=None):
        entity_ids = [self.entities[e] for e in entities]
        relation_ids = [self.relations[r] for r in relations]
        path = list(zip(entity_ids[:-1], relation_ids, entity_ids[1:]))
        episode = self.episode(entity_ids[0], {self.entities[e] for e in answers}, graph)
        return episode.get_navigation_behavior(path, 1)

    def check_decomposition(self, score, terminal):
        self.assertEqual(score["answer_within_path"], terminal + score["answer_passed"])
        self.assertEqual(
            terminal + score["answer_passed"] + score["answer_one_hop_away"] + score["remaining_gap"], 1,
        )

    def test_complete_outcomes(self):
        cases = [
            (["a", "b", "c"], ["r", "r"], 1, [1, 0, 0, 0, 0]),
            (["a", "b", "c", "d"], ["r", "r", "r"], 0, [1, 1, 0, 0, 0]),
            (["a", "b"], ["r"], 0, [0, 0, 1, 0, 0]),
            (["a"], [], 0, [0, 0, 0, 1, 0]),
        ]
        for entities, relations, terminal, expected in cases:
            with self.subTest(entities=entities):
                score = self.score(entities, relations)
                self.assertEqual(score, dict(zip(NAVIGATION_BEHAVIOR_METRICS, expected)))
                self.check_decomposition(score, terminal)

    def test_stop_and_terminal_no_op(self):
        for action in ("STOP", "NO_OP"):
            with self.subTest(action=action):
                score = self.score(["a", "b", "b"], ["r", action])
                self.assertEqual(score["premature_stop"], 1)
        score = self.score(["a", "b", "b", "b"], ["r", "NO_OP", "NO_OP"])
        self.assertEqual(score["premature_stop"], 1)

    def test_intermediate_no_op_and_horizon(self):
        score = self.score(["a", "a", "b"], ["NO_OP", "r"])
        self.assertEqual(score["answer_one_hop_away"], 1)
        self.assertEqual(score["premature_stop"], 0)
        score = self.score(["a", "b"], ["r"])
        self.assertEqual(score["premature_stop"], 0)

    def test_stop_without_one_hop_gap(self):
        score = self.score(["a", "a"], ["STOP"])
        self.assertEqual(score["remaining_gap"], 1)
        self.assertEqual(score["premature_stop"], 0)

    def test_multiple_answers_and_start_entity(self):
        score = self.score(["a", "b", "c", "d"], ["r", "r", "r"], ("b", "d"))
        self.assertEqual(score["answer_passed"], 0)
        score = self.score(["a", "b", "c", "c"], ["r", "r", "NO_OP"], ("b", "d"))
        self.assertEqual(score["answer_passed"], 1)
        self.assertEqual(score["answer_one_hop_away"], 0)
        self.assertEqual(score["premature_stop"], 0)
        score = self.score(["a", "b"], ["r"], ("a",))
        self.assertEqual(score["answer_passed"], 1)
        self.check_decomposition(score, 0)

    def test_restart_preserves_earlier_visits(self):
        score = self.score(["a", "b", "c", "a", "a"], ["r", "r", "RESTART", "NO_OP"])
        self.assertEqual(score["answer_passed"], 1)
        self.assertEqual(score["premature_stop"], 0)

    def test_reachability_ignores_action_cap(self):
        graph = self.grapher(max_num_actions=2)
        self.assertNotIn(self.entities["c"], graph.array_store[self.entities["b"], :, 0])
        score = self.score(["a", "b", "b"], ["r", "NO_OP"], graph=graph)
        self.assertEqual(score["answer_one_hop_away"], 1)
        self.assertEqual(score["premature_stop"], 1)

    def test_direction_and_terminal_only_reachability(self):
        for directed in (True, False):
            graph = self.grapher(use_directed_graph=directed)
            score = self.score(["d"], [], ("c",), graph)
            self.assertEqual(score["answer_one_hop_away"], int(not directed))
        score = self.score(["b", "x"], ["r"], ("c",))
        self.assertEqual(score["remaining_gap"], 1)

    def test_invalid_or_missing_trajectory(self):
        for entities, relations, answers in [
            (["a"], [], ()),
            (["a"], [], ("UNK",)),
            (["a", "PAD"], ["PAD"], ("c",)),
        ]:
            with self.subTest(entities=entities, relations=relations, answers=answers):
                self.assertEqual(
                    self.score(entities, relations, answers),
                    dict.fromkeys(NAVIGATION_BEHAVIOR_METRICS),
                )

    def test_discontinuous_path(self):
        episode = self.episode(2, {4})
        score = episode.get_navigation_behavior([(2, 6, 3), (4, 6, 5)], 1)
        self.assertEqual(score, dict.fromkeys(NAVIGATION_BEHAVIOR_METRICS))

    def test_analysis_adjacency_preserves_random_state(self):
        graph = self.grapher(action_order="random")
        rng_state = random.getstate()
        self.score(["a", "b"], ["r"], graph=graph)
        self.assertEqual(random.getstate(), rng_state)
        self.assertIsNone(graph.store)
        self.assertIsNotNone(graph._relation_chain_adjacency)


if __name__ == "__main__":
    unittest.main()
