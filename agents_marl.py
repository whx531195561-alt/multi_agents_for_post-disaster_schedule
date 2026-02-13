from __future__ import annotations

from typing import Dict, Tuple, List

import numpy as np
import networkx as nx

from city_env import CityRepairEnv


class BaseAgent:
    """多智能体的基类"""

    def __init__(self, agent_id: int, env: CityRepairEnv):
        self.agent_id = agent_id
        self.env = env

    def select_action(self, training: bool = True) -> int:
        raise NotImplementedError


class GreedyNearestTaskAgent(BaseAgent):
    """
    贪心策略：每一步选择“当前队伍位置到未修复任务的最短路长度”最小的任务。
    仅用于参考，现在主要演示用的是 train_marl.py 里的集中式调度函数。
    """

    def select_action(self, training: bool = True) -> int:
        # 如果没有未修复任务，则选择等待
        valid_actions = self.env.valid_actions(self.agent_id)
        if len(valid_actions) == 1 and valid_actions[0] == self.env.n_tasks:
            return self.env.n_tasks

        best_action = self.env.n_tasks  # 默认等待
        best_dist = float("inf")
        current_node = self.env.agent_nodes[self.agent_id]

        for a in valid_actions:
            if a == self.env.n_tasks:
                continue
            task = self.env.tasks[a]
            try:
                dist = nx.shortest_path_length(
                    self.env.G,
                    source=current_node,
                    target=task.node,
                    weight="length",
                )
            except (nx.NetworkXNoPath, nx.NetworkXError):
                dist = float("inf")

            if dist < best_dist:
                best_dist = dist
                best_action = a

        return best_action


class QLearningAgent(BaseAgent):
    """
    简单表格型 Q-learning Agent，只使用压缩后的离散状态（encode_state）进行学习。

    状态: (loc_idx, bucket)
    动作: 0..n_tasks (n_tasks 表示等待)
    """

    def __init__(
        self,
        agent_id: int,
        env: CityRepairEnv,
        epsilon: float = 0.2,
        alpha: float = 0.1,
        gamma: float = 0.95,
    ):
        super().__init__(agent_id, env)
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.n_actions = env.n_tasks + 1

        # Q 表: key=state(tuple), value=np.ndarray(shape=[n_actions])
        self.Q: Dict[Tuple[int, int], np.ndarray] = {}

        # 记录上一步状态和动作，便于学习
        self._last_state: Tuple[int, int] | None = None
        self._last_action: int | None = None

    def _ensure_state(self, state: Tuple[int, int]) -> None:
        if state not in self.Q:
            self.Q[state] = np.zeros(self.n_actions, dtype=float)

    def select_action(self, training: bool = True) -> int:
        state = self.env.encode_state(self.agent_id)
        self._ensure_state(state)
        valid_actions = self.env.valid_actions(self.agent_id)

        if training and np.random.rand() < self.epsilon:
            # 探索
            action = int(np.random.choice(valid_actions))
        else:
            # 利用：在合法动作中选 Q 最大的
            q_values = self.Q[state]
            mask = np.full_like(q_values, -1e9, dtype=float)
            mask[valid_actions] = q_values[valid_actions]
            action = int(np.argmax(mask))

        self._last_state = state
        self._last_action = action
        return action

    def learn(self, reward: float, done: bool) -> None:
        if self._last_state is None or self._last_action is None:
            return

        s = self._last_state
        a = self._last_action
        self._ensure_state(s)

        # 下一个状态
        next_state = self.env.encode_state(self.agent_id)
        self._ensure_state(next_state)

        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.Q[next_state])

        self.Q[s][a] += self.alpha * (target - self.Q[s][a])
