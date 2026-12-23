"""
Natural Language Question (NLQ) environment for knowledge graph reasoning.

This module provides the reinforcement learning environment for MINERVA's natural
language question answering over knowledge graphs. It manages the interaction between
RL agents and knowledge graphs, handling multi-hop reasoning episodes where agents
navigate from query entities to answer entities.

Key components:
- Episode management with support for multiple rollouts per question
- Integration with question batching and embedding generation  
- State management for multi-step reasoning paths
- Reward computation based on reaching correct answer entities
- Mode switching between training and evaluation

The environment supports batch processing and multiple simultaneous exploration
paths (rollouts) per question to improve sample efficiency and exploration during
training. It integrates with the knowledge graph structure and question processing
pipeline to provide a complete framework for NLQ reasoning.

Classes:
    EpisodeNLQ: Manages a single reasoning episode with explicit data parameters
    EnvNLQ: Main environment class coordinating episodes and data flow
"""

from __future__ import absolute_import
from __future__ import division

import os
import sys
import logging

import numpy as np

from code.data import grapher
from code.data.embedding_server import EmbeddingServer
from code.data.feed_data import QuestionBatcher
from code.data.grapher import RelationEntityGrapher
from code.model.metrics import edit_distance, compute_precision_recall_f1, NAVIGATION_BEHAVIOR_METRICS

from typing import Any, Dict, Generator, List, Optional, Set, Union, Tuple, Literal, Sequence

logger = logging.getLogger()
logging.basicConfig(stream=sys.stdout, level=logging.INFO)

SegmentPolicy = Literal["raw", "truncate_at_stop", "final_segment", "final_segment_truncate"]

class EpisodeNLQ(object):
    """
    Single episode manager for natural language question (NLQ) multi-hop reasoning.

    Manages the state and dynamics of a multi-hop reasoning episode where an RL agent
    navigates a knowledge graph to answer a question. Supports multiple rollouts per
    question (by repeating the batch) to improve exploration and sample efficiency.

    State includes current entities and the next-step action space (next entities and
    relations). Rewards are based on whether the rollout ends at a correct answer.

    Attributes:
        grapher (RelationEntityGrapher): Knowledge graph navigator
        batch_size (int): Number of questions in the batch (unique questions)
        path_len (int): Maximum number of reasoning steps allowed
        num_rollouts (int): Number of rollouts per question
        mode (str): Current mode ('train', 'dev', or 'test')
        no_examples (int): Number of unique questions (same as batch_size)
        start_entities (np.ndarray): Starting entity IDs repeated per rollout
        end_entities:
            - If multi_answers=False: np.ndarray of target entity IDs repeated per rollout
            - If multi_answers=True: List[Set[int]] of gold answer sets (one set per question)
        question_embeddings (np.ndarray): Question embeddings repeated per rollout
        question_tokens (List[str]): Question tokens/text for analysis/logging (not used for transitions)
        paths (Optional[List[List[Tuple[int,int,int]]]]): Optional ground-truth edge paths (one per question)
        state (Dict[str, np.ndarray]): Current environment state

    Example:
        >>> episode = EpisodeNLQ(
        ...     grapher, question_tokens, question_embeddings, start_entities, end_entities,
        ...     batch_size=128, path_len=3, num_rollouts=20,
        ...     positive_reward=1.0, negative_reward=0.0, mode='train',
        ...     multi_answers=False, paths=paths
        ... )
        >>> state = episode.get_state()
        >>> state = episode(action_indices)
        >>> reward = episode.get_reward()
    """

    # 1) Lifecycle & main interface
    def __init__(
        self, 
        graph: RelationEntityGrapher, 
        question_tokens: List[str],
        question_embeddings: np.ndarray,
        start_entities: np.ndarray,
        end_entities: Union[np.ndarray, List[List[int]]],
        batch_size: int,
        path_len: int,
        num_rollouts: int,
        positive_reward: float,
        negative_reward: float,
        mode: str,
        multi_answers: bool = False,
        paths: Optional[List[List[Tuple[int, int, int]]]] = None,
        path_keys: Optional[List[List[int]]] = None,
        path_hops: Optional[List[int]] = None,
        question_family_ids: Optional[List[Any]] = None,
        question_family_sizes: Optional[List[int]] = None,
        ques_ids: Optional[List[Any]] = None,
        path_directions: Optional[List[Optional[List[str]]]] = None
    ) -> None:
        """
        Initialize a reinforcement learning episode for knowledge graph reasoning.

        Sets up the environment state for multi-path exploration in knowledge graphs,
        where the agent learns to navigate from start entities to target entities by
        following relation edges. Supports batch processing with multiple rollouts.

        Args:
            graph: Knowledge graph navigator providing action spaces and transitions.
            question_tokens: Question tokens/text (kept for analysis/logging).
            question_embeddings: Question embeddings [batch_size, embedding_dim].
            start_entities: Starting entity IDs [batch_size].
            end_entities:
                - If multi_answers=False: target answer entity IDs [batch_size].
                - If multi_answers=True: list of answer-ID lists (one list per question).
            batch_size: Number of questions in batch.
            path_len: Maximum reasoning steps allowed.
            num_rollouts: Number of rollouts per question.
            positive_reward: Reward for correct answers.
            negative_reward: Reward for incorrect answers.
            mode: Current mode ('train', 'dev', or 'test').
            multi_answers: Whether each question can have multiple correct answers.
            paths: Optional ground-truth paths (one per question), where each path is a list
                of edges (head, relation, tail) using integer IDs.
            path_keys: Optional list of path keys (e.g., relation sequences) corresponding to paths,
                for analysis/logging.
            path_hops: Optional list of hop counts for each question in the batch.
            path_directions: Optional traversal directions per question, shared by its reference paths.
        Note:
            - Internally repeats start_entities/question_embeddings for multiple rollouts.
            - For multi_answers=True, end_entities are converted to sets for fast membership tests.
        """
        self.grapher = graph
        self.batch_size = batch_size
        self.path_len = path_len
        self.mode = mode
        self.num_rollouts = num_rollouts
        self.multi_answers = multi_answers
        self.paths = paths
        self.path_keys = path_keys
        self.path_directions = path_directions
        self.paths_exists = paths is not None
        self.path_key_exists = path_keys is not None
        self.path_hops = path_hops
        self.question_family_ids = question_family_ids
        self.question_family_sizes = question_family_sizes
        self.question_ids = ques_ids
        self._semantic_valid_path_cache: Dict[int, List[List[Tuple[int, int, int]]]] = {}
        self.current_hop = 0
        self.no_examples = start_entities.shape[0]
        self.positive_reward = positive_reward
        self.negative_reward = negative_reward
        self.use_stop_signal = self.grapher.use_stop_signal
        self.use_restart_signal = self.grapher.use_restart_signal
        self.special_tokens = set([self.grapher.rNO_OP, self.grapher.rSTOP, self.grapher.rRESTART])  # if using stop/restart signals, we want to ignore them in path faithfulness evaluation since they are not part of the original graph
        self.invalid_rel_tokens = [self.grapher.rPAD, self.grapher.rUNKNOWN, self.grapher.rDUMMY]  # we want to exclude these from the valid action count and path evaluation since they are not valid graph relations
        self.invalid_ent_tokens = [self.grapher.ePAD, self.grapher.eUNKNOWN]  # we want to exclude these from the valid action count and path evaluation since they are not valid graph entities

        # Repeat entities/embeddings for multiple rollouts per question [batch_size,] -> [batch_size * num_rollouts]
        start_entities = np.repeat(start_entities, self.num_rollouts)
        # either [batch_size * num_rollouts] or [batch_size, variable_num_answers]
        end_entities  = np.repeat(end_entities, self.num_rollouts) if not self.multi_answers else [set(sublist) for sublist in end_entities] # faster lookup with set
        self.start_entities = start_entities
        self.end_entities = end_entities
        self.current_entities = np.array(start_entities)
        self.question_embeddings = np.repeat(question_embeddings, self.num_rollouts, axis=0) # [batch_size * num_rollouts, embedding_dim]
        self.question_tokens = question_tokens

        # Track which rollouts have stopped (if using stop signal) to prevent further transitions, but still allow reward calculation at the end of episode
        self.stopped_mask = np.zeros(self.current_entities.shape[0], dtype=bool)
        self.restarted_mask = np.zeros(self.current_entities.shape[0], dtype=bool)
        self.stop_steps = np.full(self.current_entities.shape[0], fill_value=self.path_len, dtype=int)  # track at which step each rollout stopped, initialized to max path length (i.e. not stopped)

        # Initialize state with available actions from starting positions
        next_actions = self.grapher.return_next_raw_actions(self.current_entities)

        if self.use_restart_signal: next_actions = self.process_restart_actions(next_actions)

        self.state = {}                                                         # RL states (next_relations, next_entities, current_entities)
        self.state['next_relations'] = next_actions[:, :, 1]
        self.state['next_entities'] = next_actions[:, :, 0]
        self.state['current_entities'] = self.current_entities

    def __call__(self, action: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Execute an action step in the knowledge graph reasoning environment.
        
        Takes the agent's selected actions and transitions all rollouts to new
        entity positions. Updates the environment state with new current positions
        and computes the next available actions from those positions.
        
        Args:
            action: Selected action indices [batch_size*total_rollouts] indicating which
                   next_entity/next_relation pair to follow
                   
        Returns:
            Updated state dictionary containing:
                - 'current_entities': New current entity positions
                - 'next_entities': Available next entities from new positions
                - 'next_relations': Available relations from new positions
                
        Note:
            - Increments the current reasoning step counter
            - Uses action indices to select from available next_entities
            - Dynamically computes new action spaces using the grapher (no masking)
            - State is automatically updated for the next reasoning step
        """
        self.current_hop += 1
        self.current_entities = self.state['next_entities'][np.arange(self.no_examples*self.num_rollouts), action]

        if self.use_stop_signal: 
            selected_relations = self.state['next_relations'][np.arange(self.no_examples*self.num_rollouts), action]

            stop_action_mask = (selected_relations == self.grapher.rSTOP)  # Identify which agents have selected the STOP action
            newly_stopped = stop_action_mask & (~self.stopped_mask)        # Identify which agents are newly stopped in this step (i.e., selected STOP now but were not previously stopped)
            
            self.stop_steps[newly_stopped] = self.current_hop - 1           # Update stop_steps for newly stopped agents

            self.stopped_mask = np.logical_or(self.stopped_mask, stop_action_mask) # Update stopped_mask to include newly stopped agents (once an agent is stopped, it remains stopped)
        if self.use_restart_signal:            
            selected_relations = self.state['next_relations'][np.arange(self.no_examples*self.num_rollouts), action]
            restart_action_mask = (selected_relations == self.grapher.rRESTART)
            self.restarted_mask = np.logical_or(self.restarted_mask, restart_action_mask)

        # Update state with new actions from new positions
        next_actions = self.grapher.return_next_raw_actions(self.current_entities)

        if self.use_stop_signal: next_actions = self.process_stop_actions(next_actions)            
        if self.use_restart_signal: next_actions = self.process_restart_actions(next_actions)

        self.state['next_relations'] = next_actions[:, :, 1]
        self.state['next_entities'] = next_actions[:, :, 0]
        self.state['current_entities'] = self.current_entities
        return self.state

    # 2) State & observations
    def get_state(self) -> Dict[str, np.ndarray]:
        """
        Get the current state of the reinforcement learning environment.
        
        Returns all necessary information for the agent to make informed decisions
        during knowledge graph reasoning. The state includes current entity positions
        and available next actions (entities and relations). Question embeddings are
        provided separately as they remain constant throughout the episode.
        
        Returns:
            Dictionary containing exactly three keys:
                - 'current_entities': Current entity positions [total_rollouts]
                - 'next_entities': Available next entities [total_rollouts, max_actions]
                - 'next_relations': Available relations [total_rollouts, max_actions]  
                
        Note:
            - State is updated after each environment step
            - Action spaces are dynamically computed based on current positions
            - No history tracking - only current position and immediate options
            - Used by agents to select optimal reasoning actions
        """
        return self.state

    def get_termination_step(self, clipped: bool = True) -> np.ndarray:
        """
        Get the termination step index for each rollout.

        If STOP is used, we track the (0-indexed) step at which STOP was first selected.
        Rollouts that never STOP are initialized to path_len (i.e. max path length) and 
        can be optionally clipped to path_len-1 to indicate "no stop" while keeping the 
        metric in [0, path_len-1].

        Returns:
            Array [batch_size * num_rollouts] containing a value in [0, path_len-1] per rollout:
                - 0 means STOP immediately (at the first step)
                - path_len-1 means STOP very late or never STOP (default / clipped)
        """
        if clipped: return np.clip(self.stop_steps, a_min=0, a_max=self.path_len - 1)
        return self.stop_steps

    def count_valid_action(
        self,
        next_entities: np.ndarray,
        next_relations: np.ndarray,
    ) -> np.ndarray:
        """
        Count valid actions based on next_entities and next_relations, excluding any with invalid relation/entity IDs.

        Preference order:
        1. Count actions whose relation/entity IDs are not known padding IDs.
        2. Fall back to counting actions with non-zero probability mass if padding IDs
            are unavailable.

        Args:
            next_entities: [B*R, A]
            next_relations: [B*R, A]
            fallback_log_probs: [A] log-probabilities, used only as fallback

        Returns:
            valid_counts: [B*R] integer count of valid actions
        """

        valid_mask = None

        if self.invalid_ent_tokens:
            ent_valid = ~np.isin(next_entities, self.invalid_ent_tokens)
            valid_mask = ent_valid if valid_mask is None else (valid_mask & ent_valid)

        if self.invalid_rel_tokens:
            rel_valid = ~np.isin(next_relations, self.invalid_rel_tokens)
            valid_mask = rel_valid if valid_mask is None else (valid_mask & rel_valid)

        return valid_mask.sum(axis=1).astype(np.int32)

    # 3) Question encoding
    def get_question_embedding(self) -> np.ndarray:
        """
        Get the question embeddings for the current episode batch.
        
        Returns the pre-computed embeddings for all questions in the current
        episode batch. These embeddings encode the natural language questions
        into dense vector representations that guide the reasoning process.
        The embeddings remain constant throughout the episode as the questions
        do not change during reasoning.
        
        Returns:
            Question embeddings array [batch_size * num_rollouts, embedding_dim]
            where each question is repeated for multiple rollouts to enable
            diverse exploration paths during training
            
        Note:
            - Embeddings are generated once during episode initialization
            - Same question embedding is shared across all rollouts
            - Used by agents to condition their reasoning decisions
        """
        return self.question_embeddings

    # 4) Reward computation & shaping
    # 4-a) Core reward
    def get_reward(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate hits and reward signal for the current state of all batches and rollouts.
        
        Computes binary rewards based on whether agents have reached their
        target entities. Used to train the reinforcement learning policy
        to navigate toward correct answers in the knowledge graph.
        
        Returns:
            Reward array [batch_size*total_rollouts] containing:
                - positive_reward: For agents at target entities
                - negative_reward: For agents not at target entities
            Hit mask array [batch_size*total_rollouts] indicating which rollouts have hit an answer
                
        Note:
            - Rewards are computed by comparing current positions to target entities
            - Positive rewards encourage successful reasoning paths
            - Negative rewards discourage incorrect reasoning directions
            - Reward values are configured during environment initialization
        """
        if self.multi_answers:
            hit_mask = self._has_hit_answer()  # boolean array indicating which rollouts have hit an answer
        else:
            hit_mask = (self.current_entities == self.end_entities)

        reward = np.where(hit_mask, self.positive_reward, self.negative_reward)  # assign rewards based on hit_mask
        return reward, hit_mask
    
    # 4-b) Answer-hit logic (helpers)
    def _has_hit_answer(self) -> np.ndarray:
        """
        Helper function to check if current entities have hit the target answer entities.
        Returns a boolean array indicating which rollouts have reached an answer.
        Used internally for reward adjustment when using STOP signals.
        """
        if self.multi_answers:
            return np.array([
                self.current_entities[i] in self.end_entities[i // self.num_rollouts]
                for i in range(self.current_entities.shape[0])
            ])
        else:
            return self.current_entities == self.end_entities

    def _reward_to_hit_answer(self, reward: np.ndarray) -> np.ndarray:
        """
        Helper function to determine which rollouts have hit the answer based on the reward array.
        Returns a boolean array indicating which rollouts have received a positive reward (i.e., hit an answer).
        Used internally for reward adjustment when using STOP signals.
        """
        return reward == self.positive_reward

    # 4-c) Post-processing / shaping
    def adjust_rewards(
            self,
            reward: np.ndarray, 
            stop_bonus: float, 
            stop_penalty: float, 
            length_penalty: float,
            hit_mask: Optional[np.ndarray] = None
        ) -> np.ndarray:
        """
        If using a STOP signal, we want to provide a small bonus for correctly stopping at an answer and a small penalty for incorrectly stopping at a non-answer.
        This function adjusts the reward array to include these bonuses/penalties based on the stopped_mask and whether the current entities are correct answers.
        
        Args:
            reward: Original reward array [batch_size*total_rollouts] before adjustment
            stop_bonus: Bonus to apply for correctly stopping at an answer
            stop_penalty: Penalty to apply for incorrectly stopping at a non-answer
            length_penalty: Penalty to apply based on the length of the episode
            hit_mask: Optional boolean array indicating which rollouts have hit an answer (if not provided, it will be computed from the reward array)
        Returns:
            Adjusted reward array [batch_size*total_rollouts] after applying STOP signal bonuses/penalties
        """
        if self.use_stop_signal:
            if hit_mask is None: hit_mask = self._reward_to_hit_answer(reward)  # which rollouts have hit an answer based on original reward
            correct_stop_mask = hit_mask & self.stopped_mask
            incorrect_stop_mask = (~hit_mask) & self.stopped_mask

            # ---- length cost in [0,1], 0 = earliest stop, 1 = latest / no stop ----
            denom = max(1, int(self.path_len))
            step_cost = (self.stop_steps) / denom  # shape [N], float in [0,1]

            # convert to float for reward adjustment calculations
            reward = reward.astype(np.float32)

            # apply length penalty to all rollouts (no-stop should have cost ~1)
            if length_penalty > 0:
                reward -= length_penalty * step_cost
                
            # STOP bonuses/penalties
            reward[correct_stop_mask] += stop_bonus
            reward[incorrect_stop_mask] -= stop_penalty

        return reward

    # 5) Special action handling
    def process_stop_actions(self, next_actions: np.ndarray) -> np.ndarray:
        """
        If using a STOP signal, we want to ensure that once an agent selects the STOP action,
        it cannot transition to any new entity in subsequent steps.
            - We can achieve this by masking out all other actions except the STOP action for that agent in future steps.
        
        This function modifies the next_actions array to enforce this constraint based on the stopped_mask.
        
        Args:
            next_actions: The original next actions array [total_rollouts, max_actions, 2] containing entity and relation IDs for each possible action
        
        Returns:
            Modified next_actions array where agents that have selected STOP can only select the STOP action (which keeps them at the same entity) and all other actions are masked out.
        """
        for i0 in range(len(self.stopped_mask)):
            if self.stopped_mask[i0]:
                next_actions[i0, :, 0] = self.current_entities[i0]      # Stay at current entity
                next_actions[i0, :, 1] = self.grapher.rPAD              # Mask everything
                next_actions[i0, 0, 0] = self.current_entities[i0]      # Except STOP
                next_actions[i0, 0, 1] = self.grapher.rSTOP
        return next_actions

    def process_restart_actions(self, next_actions: np.ndarray) -> np.ndarray:
        """
        If using a RESTART signal, we want to ensure that when an agent selects the RESTART action, it transitions back to the start entity in the next step.
        This function modifies the next_actions array to enforce this constraint based on the restart_mask. If stop signal is used, the restart action will disappear for stopped agents,
        so we only apply the restart logic to non-stopped agents.

        Args:
            next_actions: The original next actions array [total_rollouts, max_actions, 2] containing entity and relation IDs for each possible action
        Returns:
            Modified next_actions array where the RESTART action leads back to the start entity for that agent.
        """
        restart_mask = (next_actions[:, :, 1] == self.grapher.rRESTART) # Mask to identify which actions are RESTART actions
        
        if not np.any(restart_mask):
            return next_actions  # No RESTART actions, return original next_actions
        
        rollout_idx, action_idx = np.where(restart_mask) # Get indices of RESTART actions (not all agents may have a RESTART action, so we check if any exist first)

        next_actions[rollout_idx, action_idx, 0] = self.start_entities[rollout_idx] # Set the next entity for RESTART actions to the start entity for that rollout
        return next_actions

    # 6) Path utilities & normalization
    # 6-a) Path access
    @staticmethod
    def _is_encoded_edge(value: Any) -> bool:
        """
        Check if a value is an encoded (head, relation, tail) edge.

        An encoded edge is represented as a list, tuple, or numpy array of length 3,
        where each element is not a nested list, tuple, or dictionary.

        Args:
            value: The value to check for encoded edge structure.
        Returns:
            True if the value is an encoded edge, False otherwise.
        """
        return (
            isinstance(value, (list, tuple, np.ndarray))
            and len(value) == 3
            and not any(isinstance(x, (list, tuple, np.ndarray, dict)) for x in value)
        )

    def get_paths(self, idx: int) -> List[List[Tuple[int, int, int]]]:
        """
        Get all the annotated reference paths for a given question index.

        Legacy datasets store a single path per row. New format stores a list of
        valid reference paths. Both representations are normalized here.

        Args:
            idx: Index of the question in the batch (0 <= idx < batch_size)
        Returns:
            List of reference paths, where each path is a list of edges (head, relation, tail).
            If no paths are available, returns an empty list.
        """
        if not self.paths_exists:
            return []

        # Normalize the raw path data to a list of reference paths
        raw = self.paths[idx]
        if isinstance(raw, np.ndarray):
            raw = raw.tolist()
        if not isinstance(raw, (list, tuple)) or len(raw) == 0:
            return []

        # If the first element is an encoded edge, treat the entire raw data as a single path
        if self._is_encoded_edge(raw[0]):
            return [[tuple(int(x) for x in edge) for edge in raw]]

        # If the first element is a list/tuple of edges, treat each as a separate reference path
        refs: List[List[Tuple[int, int, int]]] = []
        for path in raw:
            if isinstance(path, np.ndarray):
                path = path.tolist()
            if (
                isinstance(path, (list, tuple))
                and len(path) > 0
                and self._is_encoded_edge(path[0])
            ):
                refs.append([tuple(int(x) for x in edge) for edge in path])
        return refs

    def get_path(self, idx: int) -> Optional[List[Tuple[int, int, int]]]:
        """
        Get a single ground-truth path for a given question index.

        Args:
            idx: Index of the question in the batch (0 <= idx < batch_size)
        Returns:
            The first reference path as a list of edges (head, relation, tail), or None if no paths are available.
        """
        paths = self.get_paths(idx)
        return paths[0] if paths else None

    def get_path_directions(self, idx: int, hops: int) -> List[str]:
        """Return the gold traversal directions; legacy annotations are forward."""
        raw = self.path_directions[idx] if self.path_directions is not None else None
        if raw is None:
            return ["->"] * hops
        if isinstance(raw, np.ndarray):
            raw = raw.tolist()
        if not isinstance(raw, (list, tuple)) or len(raw) != hops or any(d not in ("->", "<-") for d in raw):
            raise ValueError(f"Invalid Direction annotation for question {idx}: {raw!r} (expected {hops} hops)")
        return list(raw)

    def get_path_keys(self, idx: int) -> List[List[int]]:
        """
        Get all released reference relation chains for one question.

        Args:
            idx: Index of the question in the batch (0 <= idx < batch_size)
        Returns:
            List of relation chains, where each chain is a list of relation IDs.
            If no path keys are available, returns an empty list.
        """
        if not self.path_key_exists:
            return []

        raw = self.path_keys[idx]
        if isinstance(raw, np.ndarray):
            raw = raw.tolist()
        if not isinstance(raw, (list, tuple)) or len(raw) == 0:
            return []

        if isinstance(raw[0], (list, tuple, np.ndarray)):
            return [[int(r) for r in chain] for chain in raw]
        return [[int(r) for r in raw]]

    def get_path_key(self, idx: int) -> Optional[List[int]]:
        """
        Get a single released reference relation chain for one question.
        
        Args:
            idx: Index of the question in the batch (0 <= idx < batch_size)
        Returns:
            The first relation chain as a list of relation IDs, or None if no path keys are available.
        """
        keys = self.get_path_keys(idx)
        return keys[0] if keys else None

    def get_reference_relation_chains(self, idx: int) -> List[List[int]]:
        """
        Return all released relation references for fidelity metrics.

        Args:
            idx: Index of the question in the batch (0 <= idx < batch_size)
        Returns:
            List of relation chains, where each chain is a list of relation IDs.
            If no path keys are available, returns an empty list.
        """
        keys = self.get_path_keys(idx)
        if keys:
            return keys
        return [[int(r) for _, r, _ in path] for path in self.get_paths(idx)]

    def get_path_length(self, idx: int) -> int:
        """
        Get the length of the ground-truth path for a given question index. 
        If no path is available, returns 0.

        If multiple paths are available, returns the length of the first path. If no paths are available, returns 0.

        Returns:
            The number of edges in the ground-truth path for the question; or 0 if paths are not available.
        """
        if self.path_hops is not None:
            return self.path_hops[idx]

        paths = self.get_paths(idx)
        if paths:
            return len(paths[0])

        keys = self.get_path_keys(idx)
        if keys:
            return len(keys[0])

        return 0

    def get_ques_id(self, idx: int) -> Optional[Any]:
        """
        Get the question ID for a given question index.

        Returns:
            The question ID for the question; or None if question IDs are not available.
        """
        if self.question_ids is not None:
            return self.question_ids[idx]
        return None

    def get_reconstructed_reference_paths(self, idx: int) -> List[List[Tuple[int, int, int]]]:
        """
        Reconstruct all answer-consistent entity-level reference paths.

        For every annotated relation chain associated with the question, enumerate
        all paths in the active evaluator KG that:

        1. start at the question's source entity;
        2. follow the relation chain exactly; and
        3. terminate at one of the released valid answer entities.

        Duplicate entity-level paths are removed across relation chains.

        Results are cached per question because reconstruction may be used by
        multiple path-fidelity metrics during the same evaluation.

        Returns:
            List of unique reconstructed entity-level paths. Returns an empty list
            if no annotated relation chain produces an answer-consistent path.
        """
        assert self.mode == "test", "Semantic valid path expansion is only used for test evaluation."
        assert self.multi_answers, "Semantic valid path expansion is only defined for multi-answer questions."
        assert self.path_key_exists, "No Path-Key relation chain available for semantic path expansion."

        if idx in self._semantic_valid_path_cache:
            return self._semantic_valid_path_cache[idx]

        relation_chains = self.get_path_keys(idx)
        if not relation_chains:
            self._semantic_valid_path_cache[idx] = []
            return []

        start_entity = int(self.start_entities[idx * self.num_rollouts])
        valid_answers = set(int(e) for e in self.end_entities[idx])

        valid_paths: List[List[Tuple[int, int, int]]] = []
        seen = set()
        for relation_chain in relation_chains:
            directions = self.get_path_directions(idx, len(relation_chain))
            if "<-" in directions:
                inverse_by_relation = {base: inv for inv, base in self.grapher.inverse_mapping.items()}
                if any(d == "<-" and r not in inverse_by_relation for r, d in zip(relation_chain, directions)):
                    continue
                relation_chain = [inverse_by_relation[r] if d == "<-" else r for r, d in zip(relation_chain, directions)]
            # iterate over all relation chains and find all entity-level paths that follow the chain and end in a valid answer
            for path in self.grapher.find_paths_by_relation_chain(
                start_entity=start_entity,
                relation_chain=relation_chain,
                target_entities=valid_answers,
            ):
                key = tuple(tuple(int(x) for x in edge) for edge in path)
                if key not in seen:
                    seen.add(key)
                    valid_paths.append(path)

        self._semantic_valid_path_cache[idx] = valid_paths
        return valid_paths

    def get_hop_count(self, idx: int) -> Optional[int]:
        """
        Get the hop count for a given question index.

        Returns:
            The hop count for the question; or None if hop counts are not available.
        """
        if self.path_hops is not None:
            return self.path_hops[idx]
        else:
            return None

    # 6-b) Edge / relation helpers
    def canon_edge(self, h: int, r: int, t: int) -> Tuple[int, int, int]:
        """
        Convert an edge to its canonical form (head, relation, tail).
        If the relation is an inverse token, swap head and tail and map relation back to original.
        Returns:
            (h, r, t): Canonical edge representation
        """
        if r in self.grapher.inverse_tokens:
            r = self.grapher.inverse_mapping[r]
            h, t = t, h
        return (h, r, t)
    
    def canon_rel(self, r: int) -> int:
        """
        Convert a relation to its canonical form.
        If the relation is an inverse token, map it back to the original relation.
        Returns:
            r: Canonical relation ID
        """
        if r in self.grapher.inverse_tokens:
            return self.grapher.inverse_mapping[r]
        return r

    def project_edge(
        self,
        edge: Tuple[int, int, int],
        full_edge: bool = True,
        direction: Optional[str] = None,
    ) -> Tuple[int, ...]:
        """Canonicalize an edge and return a triple or relation-destination pair.

        Explicit direction applies to canonical reference triples. If omitted,
        infer direction from the predicted or reconstructed inverse-relation token.
        """
        h, r, t = self.canon_edge(*edge)
        if full_edge:
            return (h, r, t)

        # infer the direction if inverse is provided
        if direction is None:
            direction = "<-" if edge[1] in self.grapher.inverse_tokens else "->"
        
        # RTED uses the entity reached by each traversal, not the canonical KG tail.
        return (r, h if direction == "<-" else t)
    
    def is_inverse_rel(self, r_prev: int, r_cur: int) -> bool:
        """
        Check if the current relation is the inverse of the previous relation (i.e., backtracking).
        Returns:
            True if r_cur is the inverse token of r_prev OR r_prev is the inverse token of r_cur; False otherwise.
        """
        # True if r_cur is the inverse token of r_prev OR r_prev is inverse token of r_cur
        # (assumes inverse_mapping is inverse_token -> base_relation)
        if r_cur in self.grapher.inverse_tokens and self.grapher.inverse_mapping.get(r_cur) == r_prev:
            return True
        if r_prev in self.grapher.inverse_tokens and self.grapher.inverse_mapping.get(r_prev) == r_cur:
            return True
        return False

    def clean_pred_path_for_eval(
        self,
        pred_path: Sequence[Tuple[int, int, int]],
        policy: SegmentPolicy = "final_segment_truncate",
    ) -> List[Tuple[int, int, int]]:
        """
        Normalize a logged rollout path for evaluation.

        Policies:
        - raw:                 return as-is (no filtering)
        - truncate_at_stop:    cut at first STOP (exclusive of STOP edge), keep earlier attempts
        - final_segment:       keep only edges after last RESTART, keep possible STOP trailing edges
        - final_segment_truncate: keep only edges after last RESTART and cut at first STOP

        Returns:
        A list of (h, r, t) edges, still containing KG edges + possibly special edges depending on policy.
        """
        if not pred_path:
            return []
        
        if policy == "raw":
            return list(pred_path)  # no filtering, return as-is

        # --- remove any NO_OP edges (if present) ---
        pred_path = [edge for edge in pred_path if edge[1] != self.grapher.rNO_OP]

        # --- find first STOP index (if any) ---
        stop_idx = None
        if self.use_stop_signal:
            for i0, (_, r, _) in enumerate(pred_path):
                if r == self.grapher.rSTOP:
                    stop_idx = i0
                    break

        # --- find last RESTART index (if any) ---
        last_restart_idx = -1
        if self.use_restart_signal:
            for i0, (_, r, _) in enumerate(pred_path):
                if r == self.grapher.rRESTART:
                    last_restart_idx = i0

        out = list(pred_path)

        if policy in ("truncate_at_stop", "final_segment_truncate") and stop_idx is not None:
            out = out[:stop_idx]  # exclude the STOP edge and anything after

        if policy in ("final_segment", "final_segment_truncate") and last_restart_idx >= 0:
            out = out[last_restart_idx + 1 :]  # keep only after last RESTART

        return out

    # 7) Metrics & diagnostics
    # 7-a) Answer-set metric
    def get_multi_answer_coverage(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate multi-answer coverage metrics (precision, recall, F1) per question.

        For each question i, we take the set of final entities reached by its rollouts and compare
        it against the set of gold answers (end_entities[i]). Metrics are computed per question.
        
        Used to evaluate how well the agent's final positions cover the set of correct answers when 
        multiple answers are possible.
        
        Returns:
            precision: np.ndarray [no_examples] precision per question
            recall: np.ndarray [no_examples] recall per question
            f1_score: np.ndarray [no_examples] F1 per question

        Note:
            - Only meaningful when multi_answers=True.
            - If multi_answers=False, returns zero arrays (no multi-answer set to compare against).
        """
        recall = np.zeros(self.no_examples, dtype=np.float32)
        precision = np.zeros(self.no_examples, dtype=np.float32)
        f1_score = np.zeros(self.no_examples, dtype=np.float32)

        if self.multi_answers:
            for i0 in range(self.no_examples):
                rollout_ends = self.current_entities[i0*self.num_rollouts:(i0+1)*self.num_rollouts]
                current_answers = set(rollout_ends)          # unique predicted endpoints
                correct_answers = self.end_entities[i0]      # set of gold endpoints

                precision[i0], recall[i0], f1_score[i0] = compute_precision_recall_f1(current_answers, correct_answers)
        else:
            for i0 in range(self.no_examples):
                rollout_ends = self.current_entities[i0*self.num_rollouts:(i0+1)*self.num_rollouts]
                current_answers = set(rollout_ends)                 # unique predicted endpoints
                correct_answer = {self.end_entities[i0*self.num_rollouts]}      # single gold endpoint

                tp = len(current_answers & correct_answer)  # assuming single correct answer in list

                recall[i0] = tp / 1  # either we covered the single correct answer or not
                precision[i0] = tp / (len(current_answers) + 1e-8)
                f1_score[i0] = 2 * tp / (len(current_answers) + 1 + 1e-8)

        return precision, recall, f1_score

    # 7-b) Path similarity metrics
    def get_subgraph_overlap(self, pred_path: List[List[int]], idx: int) -> Tuple[float, float, float]:
        """
        F1_SG: Best-reference subgraph overlap against released reference paths.

        Computes permutation-invariant edge-set overlap between the predicted path
        and every released entity-level reference path for the question. This
        supports both the single-Path representation and the multi-reference 
        representation.

        Predicted special actions (e.g., NO_OP, STOP, RESTART) are removed before
        evaluation, and inverse relations are canonicalized to their corresponding
        forward KG edges.

        For a question with released reference-path set R(q):

            F1_SG(q) = max_{P* in R(q)} F1_SG(P_pred(q), P*)

        The returned precision, recall, and F1 values are those of the reference
        path that maximizes F1.

        Args:
            pred_path:
                Predicted sequence of edges (head, relation, tail), using integer
                IDs. The path may contain special actions.
            idx:
                Question index used to retrieve the released reference paths.

        Returns:
            Tuple[float, float, float]:
                Precision, recall, and F1 for the best-matching released reference
                path.

        Note:
            Edge order and multiplicity are ignored by this metric.
            Do not use this metric as a reward signal.
        """
        gt_paths = self.get_paths(idx)
        assert gt_paths, "No ground-truth paths available for faithfulness evaluation!"

        # convert to a set of edges for easier comparison, edge-based
        pred_edges = set(
            self.canon_edge(h, r, t)  # map inverse tokens back to their original relation for evaluation purposes (e.g. _relation -> relation)
            for h, r, t in pred_path
            if r not in self.special_tokens   #   remove cycles and stop/restart signals
        )

        # Amongst all released reference paths, find the one that maximizes F1_SG with the predicted path
        best: Optional[Tuple[float, float, float]] = None
        for gt_path in gt_paths:
            gt_edges = set((h, r, t) for h, r, t in gt_path)
            scores = compute_precision_recall_f1(pred_edges, gt_edges)
            if best is None or scores[2] > best[2]:
                best = scores

        return best if best is not None else (0.0, 0.0, 0.0)

    def get_path_edit_distance(self, pred_path: List[List[int]], idx: int, full_edge: bool = True) -> float:
        """
        PED: Best-reference Path Edit Distance against released reference paths.

        Computes edge-sequence edit distance between the predicted path and every
        released entity-level reference path for the question. This supports both
        the single-Path representation and the multi-reference representation.

        Predicted special actions (e.g., NO_OP, STOP, RESTART) are removed before
        evaluation, and inverse relations are canonicalized to their corresponding
        forward KG edges.

        For a question with released reference-path set R(q):

            PED(q) = min_{P* in R(q)} PED(P_pred(q), P*)

        Args:
            pred_path:
                Predicted sequence of edges (head, relation, tail), using integer
                IDs. The path may contain special actions.
            idx:
                Question index used to retrieve the released reference paths.
            full_edge:
                Whether to include the source entity in the projected edge representation
                for edit distance computation. If False, RTED uses (canonical relation,
                actual traversal destination) pairs, including for backwards traversals.

        Returns:
            float:
                Minimum edit distance between the predicted path and any released
                reference path.

        Note:
            Unlike F1_SG, PED is sequence-sensitive and therefore accounts for
            edge order and multiplicity.
            Intended for evaluation/analysis rather than reward shaping.
        """
        gt_paths = self.get_paths(idx)
        assert gt_paths, "No ground-truth paths available for edit distance evaluation!"

        # Filter out no-op, restart, and stop signals from both paths
        pred_clean = [
            self.project_edge((h, r, t), full_edge=full_edge)
            for h, r, t in pred_path
            if r not in self.special_tokens
        ]

        return float(min(
            edit_distance(pred_clean, [
                self.project_edge(edge, full_edge=full_edge, direction=d)
                for edge, d in zip(gt_path, [None] * len(gt_path) if full_edge
                                   else self.get_path_directions(idx, len(gt_path)))
            ])[0]
            for gt_path in gt_paths
        ))

    def get_reconstructed_path_edit_distance(self, pred_path: List[List[int]], idx: int, full_edge: bool = True) -> Optional[float]:
        """
        PED against graph-reconstructed reference paths.

        Used when released entity-level reference paths are unavailable but one or
        more annotated relation chains are available.

        Reference paths are reconstructed on demand by starting from the question's
        source entity, following each released Path-Key relation chain in the
        active evaluator KG, and retaining only paths whose terminal entity belongs
        to the released valid-answer set.

        Let G(q) denote the resulting set of reconstructed entity-level paths:

            PED_reconstructed(q)
                = min_{P* in G(q)} PED(P_pred(q), P*)

        This is currently used primarily for multi-answer datasets such as
        MQuAKE-ST MA, but the reconstruction procedure itself supports multiple
        relation chains and is not conceptually tied to answer cardinality.

        Args:
            pred_path:
                Predicted sequence of edges (head, relation, tail), using integer
                IDs.
            idx:
                Question index used to retrieve the source entity, answer set, and
                annotated relation chain(s).
            full_edge:
                Whether to include the source entity in the projected edge representation
                for edit distance computation. If False, RTED uses (canonical relation,
                actual traversal destination) pairs, including for backwards traversals.

        Returns:
            Optional[float]:
                Minimum edit distance to any reconstructed valid reference path, or
                None if no valid reference path can be reconstructed in the active
                graph.
        """
        valid_paths = self.get_reconstructed_reference_paths(idx)
        if not valid_paths:
            return None

        pred_path = [self.project_edge((h, r, t), full_edge=full_edge) for h, r, t in pred_path if r not in self.special_tokens]
        distances = []
        for gt_path in valid_paths:
            ed_dist, _, _ = edit_distance(pred_path, [self.project_edge(edge, full_edge=full_edge) for edge in gt_path])
            distances.append(ed_dist)
        return float(min(distances))

    def get_reconstructed_subgraph_overlap(self, pred_path: List[List[int]], idx: int, full_edge: bool = True) -> Optional[Tuple[float, float, float]]:
        """
        F1_SG against graph-reconstructed reference paths.

        Used when released entity-level reference paths are unavailable but one or
        more annotated relation chains are available.

        Reference paths are reconstructed on demand by starting from the question's
        source entity, following each released Path-Key relation chain in the
        active evaluator KG, and retaining only paths whose terminal entity belongs
        to the released valid-answer set.

        Let G(q) denote the resulting set of reconstructed entity-level paths:

            F1_SG_reconstructed(q)
                = max_{P* in G(q)} F1_SG(P_pred(q), P*)

        The returned precision, recall, and F1 values correspond to the
        reconstructed reference path that maximizes F1.

        This is currently used primarily for multi-answer datasets such as
        MQuAKE-ST MA, but the reconstruction procedure itself supports multiple
        relation chains and is not conceptually tied to answer cardinality.

        Args:
            pred_path:
                Predicted sequence of edges (head, relation, tail), using integer
                IDs.
            idx:
                Question index used to retrieve the source entity, answer set, and
                annotated relation chain(s).
            full_edge:
                Whether to include the source entity in the projected edge representation
                for F1 computation. If False, (canonical relation, actual traversal
                destination) pairs are used.

        Returns:
            Optional[Tuple[float, float, float]]:
                Precision, recall, and F1 for the best-matching reconstructed
                reference path, or None if no valid reference path can be
                reconstructed in the active graph.
        """
        valid_paths = self.get_reconstructed_reference_paths(idx)
        if not valid_paths:
            return None

        pred_edges = set(
            self.project_edge((h, r, t), full_edge=full_edge)
            for h, r, t in pred_path
            if r not in self.special_tokens
        )

        best: Optional[Tuple[float, float, float]] = None
        for gt_path in valid_paths:
            gt_edges = set(self.project_edge(edge, full_edge=full_edge) for edge in gt_path)
            scores = compute_precision_recall_f1(pred_edges, gt_edges)
            if best is None or scores[2] > best[2]:
                best = scores
        return best

    def get_relation_edit_distance(self, pred_rels: List[int], idx: int) -> float:
        """
        RED: Best-reference Relation Edit Distance.

        Computes sequence edit distance between the predicted relation sequence and
        every released reference relation chain for the question.

        Released relation chains may come directly from Path-Key or Multi-Paths-Key,
        or may be derived from released entity-level reference paths when explicit
        path keys are unavailable.

        Predicted special actions (e.g., NO_OP, STOP, RESTART) are removed before
        evaluation, and inverse relation tokens are canonicalized to their
        corresponding forward relations.

        For a question with released relation-chain set R_rel(q):

            RED(q)
                = min_{R* in R_rel(q)}
                    RED(R_pred(q), R*)

        Args:
            pred_rels:
                Predicted sequence of relation IDs. The sequence may contain
                special navigation actions.
            idx:
                Question index used to retrieve the released reference relation
                chains.

        Returns:
            float:
                Minimum relation edit distance between the predicted sequence and
                any released reference relation chain.

        Note:
            RED is sequence-sensitive and therefore accounts for relation order and
            multiplicity. It is intended for evaluation and analysis rather than
            reward shaping.
        """
        gt_chains = self.get_reference_relation_chains(idx)
        assert gt_chains, "No ground-truth relation chains available for edit distance evaluation!"

        # Filter out no-op, restart, and stop signals from both paths
        pred_clean = [
            self.canon_rel(r)
            for r in pred_rels
            if r not in self.special_tokens
        ]
        return float(min(edit_distance(pred_clean, gt_rels)[0] for gt_rels in gt_chains))

    # 7-c) Coverage metrics
    def get_node_coverage(self, pred_entities: List[int], idx: int) -> Tuple[float, float, float]:
        """
        Best-reference node-set overlap against released reference paths.

        Computes permutation-invariant node-set overlap between the entities visited
        by the predicted trajectory and every released entity-level reference path
        for the question.

        For each reference path, the ground-truth node set contains every head and
        tail entity appearing in that path. Duplicate visits and node order are
        ignored.

        For a question with released reference-path set R(q), the reference path
        maximizing node-set F1 is selected:

            F1_NODE(q)
                = max_{P* in R(q)}
                    F1_NODE(P_pred(q), P*)

        The returned precision, recall, and F1 values all correspond to that same
        best-matching reference path.

        Args:
            pred_entities:
                Entity IDs visited by the predicted trajectory. Duplicate entities
                are allowed but are evaluated as a set.
            idx:
                Question index used to retrieve the released entity-level
                reference paths.

        Returns:
            Tuple[float, float, float]:
                Precision, recall, and F1 for the best-matching released reference
                path.

        Note:
            This metric is permutation-invariant: node order and multiplicity are
            ignored.
        """
        gt_paths = self.get_paths(idx)
        assert gt_paths, "No ground-truth paths available for faithfulness evaluation!"

        pred_nodes = set(pred_entities)
        best: Optional[Tuple[float, float, float]] = None
        for gt_path in gt_paths:
            gt_nodes = set(t for _, _, t in gt_path) | set(h for h, _, _ in gt_path)
            scores = compute_precision_recall_f1(pred_nodes, gt_nodes)
            if best is None or scores[2] > best[2]:
                best = scores

        return best if best is not None else (0.0, 0.0, 0.0)

    def get_relation_coverage(self, pred_relations: List[int], idx: int) -> Tuple[float, float, float]:
        """
        F1_REL: Best-reference relation-set overlap.

        Computes permutation-invariant relation-set overlap between the predicted
        trajectory and every released reference relation chain for the question.

        Predicted special actions (e.g., NO_OP, STOP, RESTART) are removed before
        evaluation, and inverse relation tokens are canonicalized to their
        corresponding forward relations.

        For a question with released relation-chain set R_rel(q):

            F1_REL(q)
                = max_{R* in R_rel(q)}
                    F1_REL(R_pred(q), R*)

        The returned precision, recall, and F1 values correspond to the same
        reference relation chain that maximizes F1.

        Args:
            pred_relations:
                Relation IDs used by the predicted trajectory. Duplicate relations
                are allowed but are evaluated as a set.
            idx:
                Question index used to retrieve the released reference relation
                chains.

        Returns:
            Tuple[float, float, float]:
                Precision, recall, and F1 for the best-matching released reference
                relation chain.

        Note:
            This metric ignores relation order and multiplicity. RED should be used
            when sequence order is important.
        """
        gt_chains = self.get_reference_relation_chains(idx)
        assert gt_chains, "No ground-truth relation chains available for faithfulness evaluation!"

        pred_rels = set(
            self.grapher.inverse_mapping.get(r, r)      # map inverse tokens back to their original relation
            for r in pred_relations
            if r not in self.special_tokens             #   remove cycles and stop/restart signals
        )

        best: Optional[Tuple[float, float, float]] = None
        for gt_chain in gt_chains:
            scores = compute_precision_recall_f1(pred_rels, set(gt_chain))
            if best is None or scores[2] > best[2]:
                best = scores

        return best if best is not None else (0.0, 0.0, 0.0)

    # 7-d) High-level analysis
    def get_navigation_behavior(
        self, pred_path: List[List[int]], idx: int,
    ) -> Dict[str, Optional[float]]:
        """Score the raw executed trajectory, including visits before a RESTART.

        A terminal NO_OP (or STOP) counts as stopping; intermediate NO_OP actions
        do not. One-hop reachability uses real KG edges before action truncation,
        respecting the active graph and directionality.
        """
        start_entity = self.start_entities[idx * self.num_rollouts]
        answers = (self.end_entities[idx] if self.multi_answers
                   else {self.end_entities[idx * self.num_rollouts]})
        answers.difference_update(self.invalid_ent_tokens)
        visited = {start_entity}
        final_entity = start_entity
        for h, r, tail in pred_path:
            if h != final_entity or r in self.invalid_rel_tokens:
                return dict.fromkeys(NAVIGATION_BEHAVIOR_METRICS)
            visited.add(tail)
            final_entity = tail
        if not answers or visited.intersection(self.invalid_ent_tokens):
            return dict.fromkeys(NAVIGATION_BEHAVIOR_METRICS)

        within = bool(answers.intersection(visited))
        wrong = final_entity not in answers
        one_hop = False
        if wrong and not within:
            neighbors = self.grapher.get_relation_chain_adjacency().get(final_entity, {})
            one_hop = any(
                answers.intersection(targets)
                for relation, targets in neighbors.items()
                if relation not in self.special_tokens and relation not in self.invalid_rel_tokens
            )
        stopped = bool(pred_path and pred_path[-1][1] in {self.grapher.rSTOP, self.grapher.rNO_OP})
        return {
            "answer_within_path": float(within),
            "answer_passed": float(within and wrong),
            "answer_one_hop_away": float(one_hop),
            "remaining_gap": float(wrong and not within and not one_hop),
            "premature_stop": float(stopped and one_hop),
        }

    def get_reasoning_diagnostic(self, pred_path: List[List[int]]) -> Tuple[float, float, float, float, float, float, float]:
        """
        Compute diagnostic metrics for a predicted reasoning path.

        This function evaluates the quality of a predicted reasoning path by calculating the following metrics:
        
        - **Special Action Rate**: Fraction of steps that are "special" (e.g., restart, stop, no-op) or involve actions that do not correspond to a valid knowledge graph edge.
        - **Cycle Ratio**: Fraction of steps that revisit an entity already visited in the same rollout.
        - **Backtrack Ratio**: Fraction of steps that reverse the immediately previous relation (i.e., backtracking).
        - **Effective Path Length**: Number of unique knowledge graph edges traversed, excluding special tokens.
        - **Redundancy**: Measures the proportion of redundant edges in the path, calculated as \(1 - \frac{\text{unique\_edges}}{H}\), where \(H\) is the total number of non-special steps.
        - **Restart Rate**: Fraction of restart actions in the path.
        - **No-Op Rate**: Fraction of no-op actions in the path.
        Args:
            pred_path (List[List[int]]): The predicted reasoning path, where each step is represented as a tuple (head, relation, tail).

        Returns:
            Tuple[float, float, float, float, float, float, float]: A tuple containing the following diagnostic metrics:
                - special_action_rate (float): Fraction of special actions in the path.
                - cycle_rate (float): Fraction of steps revisiting previously visited entities.
                - backtrack_rate (float): Fraction of steps that backtrack to the previous entity.
                - unique_edges (float): Number of unique edges traversed in the path.
                - redundancy (float): Measure of redundant edges in the path.
                - restart_rate (float): Fraction of restart actions in the path.
                - no_op_rate (float): Fraction of no-op actions in the path.

        Note:
            - Special tokens (e.g., NO_OP, STOP, RESTART) are ignored in the calculation of effective path length and redundancy.
            - These metrics are intended for diagnostic purposes and should not be used as reward signals during training.
        """
        if not pred_path:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        special_steps = 0
        cycle_steps = 0
        backtrack_steps = 0
        non_special_steps = 0
        restart_steps = 0
        no_op_steps = 0

        visited_nodes: Set[int] = {pred_path[0][0]}
        unique_edge_set: Set[Tuple[int, int, int]] = set()

        for i0, (h, r, t) in enumerate(pred_path):
            # special cycle token (e.g. NO_OP, STOP, RESTART) do not represent meaningful reasoning steps.
            is_special = r in self.special_tokens
            if is_special:
                special_steps += 1
                if r == self.grapher.rRESTART:
                    restart_steps += 1
                elif r == self.grapher.rNO_OP:
                    no_op_steps += 1
                continue

            non_special_steps += 1

            # cycle: next node already visited
            if t in visited_nodes:
                cycle_steps += 1

            # backtrack: go back to entity_{i-1} via inverse of previous relation
            if i0 >= 1:
                if (t == pred_path[i0 - 1][0]) and self.is_inverse_rel(pred_path[i0 - 1][1], r):
                    backtrack_steps += 1

            visited_nodes.add(t)
            unique_edge_set.add(self.canon_edge(h, r, t))
        
        special_action_rate = special_steps / (len(pred_path) + 1e-8)
        restart_rate = restart_steps / (len(pred_path) + 1e-8)
        no_op_rate = no_op_steps / (len(pred_path) + 1e-8)

        cycle_rate = cycle_steps / (non_special_steps + 1e-8)
        backtrack_rate = backtrack_steps / (non_special_steps + 1e-8)

        unique_edges = float(len(unique_edge_set))
        redundancy = 1.0 - (unique_edges / (non_special_steps + 1e-8))
        
        return special_action_rate, cycle_rate, backtrack_rate, unique_edges, redundancy, restart_rate, no_op_rate

    def get_stop_quality(self, hit_mask: np.ndarray) -> Tuple[float, float, float, float]:
        """
        STOP quality diagnostics (rollout-level).

        Returns:
            stop_rate (float): P(stopped)
            correct_stop_rate (float): P(stopped and hit)
            incorrect_stop_rate (float): P(stopped and miss)
            hit_without_stop_rate (float): P(hit and not stopped)

        Note:
            - Only meaningful if use_stop_signal=True.
            - All rates are w.r.t. all rollouts (not conditioned), so they sum sensibly:
                stop_rate = correct_stop_rate + incorrect_stop_rate
        """
        if not self.use_stop_signal:
            return 0.0, 0.0, 0.0, 0.0

        hit_mask = hit_mask.astype(bool)
        stopped = self.stopped_mask.astype(bool)

        n = float(hit_mask.shape[0]) + 1e-8

        stop_rate = float(np.sum(stopped) / n)
        correct_stop_rate = float(np.sum(stopped & hit_mask) / n)
        incorrect_stop_rate = float(np.sum(stopped & ~hit_mask) / n)
        hit_without_stop_rate = float(np.sum(~stopped & hit_mask) / n)

        return stop_rate, correct_stop_rate, incorrect_stop_rate, hit_without_stop_rate

    def get_restart_quality(
        self,
        hit_mask: np.ndarray,
    ) -> Tuple[float, float, float]:
        """
        RESTART quality diagnostics (rollout-level).

        Args:
            hit_mask: boolean array [N] final success per rollout.

        Returns:
            restart_any_rate (float): P(ever_restarted)
            post_restart_success_rate (float): P(hit | ever_restarted)  (0 if none restarted)
            restart_and_hit_rate (float): P(ever_restarted and hit)

        Note:
            - Only meaningful if use_restart_signal=True.
        """
        if not self.use_restart_signal:
            return 0.0, 0.0, 0.0

        hit_mask = hit_mask.astype(bool)
        ever_restarted = self.restarted_mask.astype(bool)

        n = float(hit_mask.shape[0]) + 1e-8
        restart_any_rate = float(np.sum(ever_restarted) / n)
        restart_and_hit_rate = float(np.sum(ever_restarted & hit_mask) / n)

        denom = float(np.sum(ever_restarted)) + 1e-8
        post_restart_success_rate = float(np.sum(ever_restarted & hit_mask) / denom) if denom > 1e-7 else 0.0

        return restart_any_rate, post_restart_success_rate, restart_and_hit_rate

class EnvNLQ(object):
    """
    Natural Language Question (NLQ) environment for reinforcement learning agents.

    Manages the full NLQ KG-reasoning setup: batching questions/answers, building the
    knowledge-graph navigator, and yielding EpisodeNLQ objects for training/evaluation.

    Attributes:
        grapher (RelationEntityGrapher): Knowledge graph navigator / action-space provider
        batcher (QuestionBatcher): Batch generator for question/answer data
        mode (str): Current mode ('train', 'dev', or 'test')
        embedding_server (Optional[EmbeddingServer]): Optional embedding service used by the batcher

    Example:
        >>> env = EnvNLQ(...)
        >>> episode = next(env.get_episodes())
        >>> state = episode.get_state()
        >>> state = episode(action)
        >>> reward = episode.get_reward()
    """
    def __init__(
        self, 
        batch_size: int,
        test_batch_size: int,
        num_rollouts: int,
        test_rollouts: int,
        positive_reward: float,
        negative_reward: float,
        path_length: int,
        data_input_dir: str,
        question_tokenizer_name: str,
        question_format: str,
        reference_scope: str,
        cached_QAMetaData_path: str,
        raw_QAData_path: str,
        force_data_prepro: bool,
        max_num_actions: int,
        entity_vocab: Dict[str, int], 
        relation_vocab: Dict[str, int], 
        mode: str = 'train',
        evaluate_paraphrases: bool = False,
        use_weighted_hop_sampling: bool = False,
        use_full_graph: bool = False,
        use_directed_graph: bool = True,
        use_stop_signal: bool = False,
        use_restart_signal: bool = False,
        action_order: str = 'file',
        deduplicate_actions: bool = False,
        seed: Optional[int] = None,
        embedding_server: Optional[EmbeddingServer] = None
    ) -> None:
        """
        Initialize the NLQ environment with knowledge graph and data processing components.
        
        Sets up the complete environment infrastructure including knowledge graph
        navigation, question batch processing, and embedding generation. Creates
        the foundation for episodic reinforcement learning interactions.
        
        Args:
            batch_size: Number of questions per training batch
            test_batch_size: Number of questions per evaluation batch (dev/test)
            num_rollouts: Number of training rollouts per question
            positive_reward: Reward value for reaching correct answer entities
            negative_reward: Reward value for incorrect or no answer
            path_length: Maximum number of reasoning steps allowed per episode
            test_rollouts: Number of evaluation rollouts per question
            data_input_dir: Directory containing knowledge graph and question data
            question_tokenizer_name: Name/path of tokenizer for question processing
            question_format: Format of the question input ('full_text', 'relation_only', 'graph_only')
            reference_scope: Scope of the reference annotations ('released', 'graph')
            cached_QAMetaData_path: Path to cached question-answer metadata
            raw_QAData_path: Path to raw question-answer data files
            force_data_prepro: Whether to force data preprocessing
            max_num_actions: Maximum number of actions/relations per entity
            entity_vocab: Mapping from entity names to unique integer IDs
            relation_vocab: Mapping from relation names to unique integer IDs  
            mode: Operation mode - 'train' for training, 'dev'/'test' for evaluation
            evaluate_paraphrases: Whether to evaluate on paraphrased questions instead of original text
            use_weighted_hop_sampling: Whether to use weighted sampling of hops during training
            use_full_graph: Whether to use the full graph (including test/dev triples) or only training graph
            use_directed_graph: Whether to treat the graph as directed (no inverse relations) or undirected (include inverse relations)
            use_stop_signal: Whether to include a STOP action in the action space
            use_restart_signal: Whether to include a RESTART action in the action space
            seed: Optional seed for random number generation
            action_order: Order in which to process actions ('file', 'lex', 'random')
            deduplicate_actions: Whether to remove duplicate actions
            embedding_server: Optional service for generating question embeddings
                             from natural language text
                             
        Note:
            - Creates RelationEntityGrapher for knowledge graph navigation
            - Initializes QuestionBatcher for efficient batch processing
            - Stores vocabularies for entity/relation ID conversion
            - Embedding server enables dynamic question encoding
        """
        self.batch_size = batch_size
        self.num_rollouts = num_rollouts
        self.positive_reward = positive_reward
        self.negative_reward = negative_reward
        self.mode = mode
        self.path_len = path_length
        self.test_batch_size = test_batch_size
        self.test_rollouts = test_rollouts
        self.evaluate_paraphrases = evaluate_paraphrases
        self.use_weighted_hop_sampling = use_weighted_hop_sampling
        input_dir = data_input_dir

        self.batcher = QuestionBatcher(
            input_dir=input_dir,
            batch_size=self.batch_size,
            test_batch_size=self.test_batch_size,
            question_tokenizer_name=question_tokenizer_name,
            cached_QAMetaData_path=cached_QAMetaData_path,
            question_format=question_format,
            reference_scope=reference_scope,
            use_weighted_hop_sampling=use_weighted_hop_sampling,
            evaluate_paraphrases=evaluate_paraphrases,
            raw_QAData_path=raw_QAData_path,
            force_data_prepro=force_data_prepro,
            mode=self.mode,
            seed=seed,
            embedding_server=embedding_server,
        )

        self.paths_exists = self.batcher.has_paths()
        self.path_key_exists = self.batcher.has_path_keys()
        self.multi_answers = self.batcher.has_multi_answers()

        self.total_no_examples = self.batcher.get_question_num()
        self.token_embedding_dim = self.batcher.get_embedding_dim()

        graph_path = os.path.join(input_dir, 'full_graph.txt') if use_full_graph else os.path.join(input_dir, 'graph.txt')

        # Initialize the knowledge graph
        self.grapher = RelationEntityGrapher(
            triple_store=graph_path,
            max_num_actions=max_num_actions,
            entity_vocab=entity_vocab,
            relation_vocab=relation_vocab,
            use_stop_signal=use_stop_signal,
            use_restart_signal=use_restart_signal,
            use_directed_graph=use_directed_graph,
            action_order=action_order,
            deduplicate_actions=deduplicate_actions
        )

    def get_episodes(self) -> Generator[EpisodeNLQ, None, None]:
        """
        Generate episodes for reinforcement learning training or evaluation.
        
        Creates a generator that yields EpisodeNLQ instances for each batch
        of questions. Each episode encapsulates the complete state and interaction
        interface needed for RL agents to perform knowledge graph reasoning.
        
        Yields:
            EpisodeNLQ instances containing:
                - Initialized environment state for the batch
                - Question embeddings and target entities  
                - Knowledge graph navigation interface
                - Reward computation capabilities
                
        Note:
            - Training mode yields batches continuously for epoch-based training
            - Evaluation modes (dev/test) yield finite batches then terminate
            - Each episode supports multiple rollouts for variance reduction
            - Episodes are automatically configured with current environment parameters
        """
        if self.mode == 'train':
            for data in self.batcher.yield_next_batch_train():
                question_tokens, question_embeddings, start_entities, end_entities, _, _, _, _ = data # paths, path_keys, and hops should not be used during training, so we ignore them here
                yield EpisodeNLQ(
                    self.grapher, 
                    question_tokens,
                    question_embeddings,
                    start_entities,
                    end_entities,
                    batch_size=self.batch_size,
                    path_len=self.path_len,
                    num_rollouts=self.num_rollouts,
                    positive_reward=self.positive_reward,
                    negative_reward=self.negative_reward,
                    mode=self.mode,
                    multi_answers=self.multi_answers,
                    paths=None,
                    path_keys=None,
                    path_hops=None,
                    ques_ids=None,
                )
        else:
            for data in self.batcher.yield_next_batch_test():
                if data == None:
                    return
                question_tokens, question_embeddings, start_entities, end_entities, paths, path_keys, hops, ques_ids, family_ids, family_sizes, directions = data
                yield EpisodeNLQ(
                    self.grapher, 
                    question_tokens,
                    question_embeddings,
                    start_entities,
                    end_entities,
                    batch_size=self.test_batch_size,
                    path_len=self.path_len,
                    num_rollouts=self.test_rollouts,
                    positive_reward=self.positive_reward,
                    negative_reward=self.negative_reward,
                    mode=self.mode,
                    multi_answers=self.multi_answers,
                    paths=paths,
                    path_keys=path_keys,
                    path_hops=hops,
                    question_family_ids=family_ids,
                    question_family_sizes=family_sizes,
                    ques_ids=ques_ids,
                    path_directions=directions
                )

    def change_mode(self, mode: str) -> None:
        """
        Switch the environment between training and evaluation modes.
        
        Changes the operational mode of both the environment and its batch
        generator, affecting data sampling patterns and rollout behavior.
        Training mode enables continuous batch generation while evaluation
        modes process finite datasets.
        
        Args:
            mode: Target operation mode - 'train', 'dev', or 'test'
            
        Raises:
            AssertionError: If mode is not one of the valid options
            
        Note:
            - Training mode uses different rollout counts than evaluation
            - Mode change propagates to the underlying batch generator
            - Affects episode generation behavior in get_episodes()
        """
        assert mode in ['train', 'dev', 'test'], f"Error! Invalid mode: {mode}"

        if self.mode == "test" and mode != "test":
            self.grapher.clear_relation_chain_adjacency()

        self.mode = mode
        self.batcher.set_mode(mode)
        self.total_no_examples = self.batcher.get_question_num()
    
    def change_test_rollouts(self, test_rollouts: int) -> None:
        """
        Update the number of rollouts used during evaluation/testing.
        
        Modifies the rollout count for evaluation modes (dev/test) to control
        the amount of exploration during inference. Higher rollout counts
        improve answer accuracy through increased exploration but require
        more computational resources.
        
        Args:
            test_rollouts: Number of rollouts to use per question during evaluation.
                          Typical values range from 1 (fast inference) to 100+
                          (thorough exploration for maximum accuracy)
                          
        Note:
            - Only affects evaluation modes, training rollouts remain unchanged
            - Higher values improve accuracy but increase inference time
            - Used for ablation studies and performance tuning
            - Takes effect for subsequent episodes generated after this call
        """
        self.test_rollouts = test_rollouts

    def has_paths(self) -> bool:
        """
        Check if ground-truth paths are available for faithfulness evaluation.
        
        Returns whether the current batch of questions includes ground-truth
        reasoning paths. This information is used to determine if path-based
        evaluation metrics can be computed.
        
        Returns:
            True if ground-truth paths are available, False otherwise
        """
        return self.paths_exists
    
    def has_path_keys(self) -> bool:
        """
        Check if relation chains are available for path-based evaluation 
        (important if path  does not exist but path keys do, e.g. for 
        Multi-Answers).
        
        Path keys are used to evaluate path-based metrics even when explicit 
        paths are not provided  for all questions (e.g., in multi-answer 
        settings where some questions may have paths for some answers but not 
        others). This function indicates whether such path keys are available 
        for the current batch of questions.
        
        Returns:
            True if path keys are available, False otherwise
        """
        return self.path_key_exists
    
    def has_paths_or_keys(self) -> bool:
        """
        Check if either ground-truth paths or path keys are available for evaluation.
        
        Returns whether the current batch of questions includes either explicit
        ground-truth paths or path keys (relation chains) that can be used for
        path-based evaluation metrics. This is a more general check than has_paths()
        or has_path_keys() alone.
        
        Returns:
            True if either paths or path keys are available, False otherwise
        """
        return self.paths_exists or self.path_key_exists
    
    def has_multi_answers(self) -> bool:
        """
        Check if the current batch of questions includes multiple correct answers.
        
        Returns whether the questions in the current batch have multiple valid
        answer entities. This information is used to determine if multi-answer
        coverage metrics can be computed.
        
        Returns:
            True if multiple answers are present, False otherwise
        """
        return self.multi_answers