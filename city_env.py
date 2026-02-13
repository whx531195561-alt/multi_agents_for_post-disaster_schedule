from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import osmnx as ox


@dataclass
class Task:
    """受损基础设施任务（时间单位：小时）"""
    id: int
    node: int
    infra_type: str               # 道路 / 通信 / 电力 / 供水 / 燃气
    damage_level: int             # 损坏等级 1/2/3
    priority: int = 2             # 优先级 1=高 2=中 3=低
    deadline: float = 0.0         # 截止时间（小时）
    is_repaired: bool = False
    assigned_team: Optional[int] = None
    start_time: Optional[float] = None
    finish_time: Optional[float] = None
    delay: float = 0.0
    travel_time: float = 0.0
    repair_time: float = 0.0


class CityRepairEnv:
    """长江路街道多专业协同灾后抢修环境，时间单位为小时"""

    def __init__(
        self,
        n_agents: int = 5,
        n_tasks: int = 12,
        max_time: float = 72.0,
        seed: int = 0,
        place_name: str = "长江路街道, 黄岛区, 青岛市, 中国",
        cache_dir: str = "cache",
        team_names: Optional[List[str]] = None,
    ):
        self.n_agents = n_agents
        self.n_tasks = n_tasks
        self.max_time = max_time
        self.seed = seed
        self.place_name = place_name
        self.cache_dir = cache_dir

        if team_names is None:
            self.team_names = [
                "道路抢修队",
                "通信抢修队",
                "电力抢修队",
                "供水抢修队",
                "燃气抢修队",
            ]
        else:
            self.team_names = team_names
        assert len(self.team_names) == self.n_agents

        # 每支队伍的主专业
        self.team_major: Dict[int, str] = {
            0: "道路",
            1: "通信",
            2: "电力",
            3: "供水",
            4: "燃气",
        }

        self.random_state = np.random.RandomState(seed)

        # osmnx 设置
        ox.settings.use_cache = True
        os.makedirs(cache_dir, exist_ok=True)
        ox.settings.cache_folder = cache_dir

        self.G = self._load_graph()
        self.depot_node = self._choose_depot_node()

        self.tasks: List[Task] = []
        self.current_time: float = 0.0
        self.agent_nodes: List[int] = []
        self.agent_times: List[float] = []
        self.agent_routes: Dict[int, List[int]] = {}
        self.done: bool = False

    # ---------- 图与任务 ----------

    def _graphml_path(self) -> str:
        return os.path.join(self.cache_dir, "changjianglu.graphml")

    def _load_graph(self) -> nx.MultiDiGraph:
        path = self._graphml_path()
        if os.path.exists(path):
            print(f"[Env] 从缓存加载路网: {path}")
            G = ox.load_graphml(path)
        else:
            print(f"[Env] 下载路网: {self.place_name}")
            G = ox.graph_from_place(self.place_name, network_type="drive")
            ox.save_graphml(G, path)
            print(f"[Env] 已缓存路网到 {path}")
            G = ox.load_graphml(path)
        return G

    def _choose_depot_node(self) -> int:
        degrees = dict(self.G.degree())
        depot = max(degrees, key=degrees.get)
        print(f"[Env] 选择节点 {depot} 作为抢修队伍统一出发点（depot）")
        return depot

    def _estimate_deadline(self, task: Task) -> float:
        """根据距离和损坏等级估算截止时间（小时）"""
        try:
            dist = nx.shortest_path_length(
                self.G,
                source=self.depot_node,
                target=task.node,
                weight="length",
            )
        except Exception:
            dist = 5000.0

        travel_est = (dist / 1000.0) / 30.0  # 小时
        base_repair = 2.0 * task.damage_level
        base = travel_est + base_repair

        if task.priority == 1:
            factor = 1.5
        elif task.priority == 2:
            factor = 2.0
        else:
            factor = 2.5

        return base * factor

    def _generate_tasks(self) -> None:
        nodes = [n for n in self.G.nodes() if n != self.depot_node]
        if self.n_tasks > len(nodes):
            raise ValueError("任务数量太多，超过路网节点数量")

        task_nodes = self.random_state.choice(nodes, size=self.n_tasks, replace=False)
        infra_types = ["道路", "通信", "电力", "供水", "燃气"]

        tasks: List[Task] = []
        for i, node in enumerate(task_nodes):
            infra = infra_types[i % len(infra_types)]
            damage = int(self.random_state.choice([1, 2, 3], p=[0.3, 0.5, 0.2]))
            priority = int(self.random_state.choice([1, 2, 3], p=[0.3, 0.5, 0.2]))
            t = Task(
                id=i,
                node=int(node),
                infra_type=infra,
                damage_level=damage,
                priority=priority,
            )
            t.deadline = self._estimate_deadline(t)
            tasks.append(t)
        self.tasks = tasks

    # ---------- 基本接口 ----------

    def reset(self) -> Dict:
        self.random_state.seed(self.seed)
        self.current_time = 0.0
        self._generate_tasks()

        self.agent_nodes = [self.depot_node for _ in range(self.n_agents)]
        self.agent_times = [0.0 for _ in range(self.n_agents)]
        self.agent_routes = {i: [self.depot_node] for i in range(self.n_agents)}
        self.done = False
        return self._get_obs()

    def _get_obs(self) -> Dict:
        tasks_info = [
            {
                "任务编号": t.id,
                "节点编号": t.node,
                "基础设施类型": t.infra_type,
                "损坏等级": t.damage_level,
                "优先级": t.priority,
                "截止时间": round(t.deadline, 2),
                "是否已修复": t.is_repaired,
                "负责队伍": None if t.assigned_team is None else self.team_names[t.assigned_team],
            }
            for t in self.tasks
        ]
        agents_info = [
            {
                "队伍编号": i,
                "队伍名称": self.team_names[i],
                "当前位置节点": self.agent_nodes[i],
                "当前用时": round(self.agent_times[i], 2),
            }
            for i in range(self.n_agents)
        ]
        return {
            "当前全局时间": round(self.current_time, 2),
            "任务列表": tasks_info,
            "队伍列表": agents_info,
        }

    # ---------- 时间与奖励 ----------

    def _compute_repair_time(self, agent_id: int, task: Task) -> float:
        base_time = 2.0 * task.damage_level
        major = self.team_major.get(agent_id)
        coef = 0.7 if (major is not None and task.infra_type == major) else 1.5
        return base_time * coef

    def _task_completion_reward(self, task: Task) -> float:
        mapping = {1: 200.0, 2: 140.0, 3: 100.0}
        return mapping.get(task.priority, 140.0)

    @staticmethod
    def _priority_label(priority: int) -> str:
        return {1: "高", 2: "中", 3: "低"}.get(priority, "中")

    # ---------- step ----------

    def step(self, actions: List[int]) -> Tuple[Dict, List[float], bool, Dict]:
        if self.done:
            raise RuntimeError("环境已结束，请先 reset()")

        if len(actions) != self.n_agents:
            raise ValueError("actions 长度必须等于 n_agents")

        rewards = [0.0 for _ in range(self.n_agents)]

        for agent_id, action in enumerate(actions):
            if self.agent_times[agent_id] >= self.max_time:
                rewards[agent_id] -= 1.0
                continue

            if action == self.n_tasks:  # 等待
                self.agent_times[agent_id] += 0.5
                rewards[agent_id] -= 1.0
                continue

            if not (0 <= action < self.n_tasks):
                rewards[agent_id] -= 5.0
                continue

            task = self.tasks[action]
            if task.is_repaired:
                self.agent_times[agent_id] += 0.5
                rewards[agent_id] -= 2.0
                continue

            try:
                path = nx.shortest_path(
                    self.G,
                    source=self.agent_nodes[agent_id],
                    target=task.node,
                    weight="length",
                )
                path_length = nx.path_weight(self.G, path, weight="length")
            except (nx.NetworkXNoPath, nx.NetworkXError):
                path = [self.agent_nodes[agent_id], task.node]
                path_length = 100000.0

            # 米 -> 小时（速度 30km/h）
            travel_time = (path_length / 1000.0) / 30.0
            repair_time = self._compute_repair_time(agent_id, task)

            self.agent_nodes[agent_id] = task.node
            self._append_path_to_route(agent_id, path)

            self.agent_times[agent_id] += travel_time + repair_time

            task.is_repaired = True
            task.assigned_team = agent_id
            task.travel_time = travel_time
            task.repair_time = repair_time
            task.start_time = self.agent_times[agent_id] - repair_time
            task.finish_time = self.agent_times[agent_id]
            task.delay = max(0.0, task.finish_time - task.deadline)

            base_reward = self._task_completion_reward(task)
            lateness_penalty = 5.0 * task.delay
            rewards[agent_id] += base_reward - (travel_time + repair_time) - lateness_penalty

        self.current_time = max(self.agent_times)
        self.done = all(t.is_repaired for t in self.tasks) or self.current_time >= self.max_time

        info = {
            "当前全局时间": self.current_time,
            "剩余任务数": sum(not t.is_repaired for t in self.tasks),
        }
        return self._get_obs(), rewards, self.done, info

    def _append_path_to_route(self, agent_id: int, path: List[int]) -> None:
        if agent_id not in self.agent_routes:
            self.agent_routes[agent_id] = []
        route = self.agent_routes[agent_id]
        start_idx = 1 if route else 0
        for node in path[start_idx:]:
            route.append(node)

    # ---------- 状态编码 ----------

    def encode_state(self, agent_id: int) -> Tuple[int, int]:
        location = self.agent_nodes[agent_id]
        loc_idx = self.n_tasks + 1
        if location == self.depot_node:
            loc_idx = 0
        else:
            for t in self.tasks:
                if location == t.node:
                    loc_idx = t.id + 1
                    break

        remaining = sum(not t.is_repaired for t in self.tasks)
        if remaining == 0:
            bucket = 0
        elif remaining <= 3:
            bucket = 1
        elif remaining <= 6:
            bucket = 2
        else:
            bucket = 3
        return loc_idx, bucket

    def valid_actions(self, agent_id: int) -> List[int]:
        acts = [i for i, t in enumerate(self.tasks) if not t.is_repaired]
        acts.append(self.n_tasks)
        return acts

    # ---------- 结果汇总 & 可视化 ----------

    def _node_brief(self, node: int) -> str:
        data = self.G.nodes[node]
        lon, lat = data["x"], data["y"]

        street = None
        try:
            for _, _, _, edata in self.G.edges(node, keys=True, data=True):
                name = edata.get("name")
                if name:
                    street = name[0] if isinstance(name, list) else name
                    break
        except Exception:
            street = None

        if street:
            return f"靠近「{street}」(经度 {lon:.5f}, 纬度 {lat:.5f})"
        return f"经度 {lon:.5f}, 纬度 {lat:.5f}"

    def get_schedule(self) -> Dict:
        schedule: Dict[str, Dict] = {}
        for agent_id in range(self.n_agents):
            team_name = self.team_names[agent_id]
            team_tasks = [t for t in self.tasks if t.assigned_team == agent_id]
            # 这里之前写错成 lambda x: (t.start_time ...)，已经改成 tt
            team_tasks_sorted = sorted(team_tasks, key=lambda tt: (tt.start_time or 0.0))

            records = []
            for t in team_tasks_sorted:
                finished = t.finish_time or 0.0
                deadline = t.deadline
                is_late = finished > deadline
                records.append(
                    {
                        "任务编号": t.id,
                        "节点编号": t.node,
                        "位置描述": self._node_brief(t.node),
                        "基础设施类型": t.infra_type,
                        "损坏等级": t.damage_level,
                        "优先级": t.priority,
                        "优先级标签": self._priority_label(t.priority),
                        "截止时间": round(deadline, 2),
                        "到达时间": round((t.start_time or 0.0), 2),
                        "完成时间": round(finished, 2),
                        "是否逾期": is_late,
                        "延误时间": round(t.delay, 2),
                    }
                )

            schedule[team_name] = {
                "路线节点序列": self.agent_routes.get(agent_id, []),
                "任务执行明细": records,
                "总用时": round(self.agent_times[agent_id], 2),
            }
        return schedule

    def get_text_instructions(self) -> str:
        schedule = self.get_schedule()
        lines: List[str] = []

        lines.append("============== 灾后应急抢修调度方案（自动生成） ==============")
        lines.append(f"总任务数：{len(self.tasks)}")
        lines.append(f"参与队伍数：{self.n_agents}")
        lines.append("队伍列表：" + "，".join(self.team_names))
        lines.append("------------------------------------------------------------")
        lines.append("说明：时间单位均为小时，可按需要折算成分钟。")
        lines.append("      优先级：高 > 中 > 低；任务逾期会受到惩罚。")
        lines.append("============================================================\n")

        for team_name, info in schedule.items():
            lines.append(f"【{team_name}】")
            lines.append(f"  总用时：{info['总用时']} 小时")

            records = info["任务执行明细"]
            if not records:
                lines.append("  本队本次未分配具体抢修任务，可作为机动增援力量。")
                lines.append("")
                continue

            for idx, rec in enumerate(records, start=1):
                late_flag = rec["是否逾期"]
                delay = rec["延误时间"]
                late_str = "按时完成" if not late_flag else f"逾期，延误 {delay:.2f} 小时"
                lines.append(
                    f"  步骤 {idx}：在时间 {rec['到达时间']} ~ {rec['完成时间']} 小时，"
                    f"前往节点 {rec['节点编号']}（{rec['位置描述']}），"
                    f"抢修 {rec['基础设施类型']} 设施（损坏等级 {rec['损坏等级']}，"
                    f"优先级 {rec['优先级标签']}，要求在 {rec['截止时间']} 小时前完成，{late_str}）。"
                )

            first = records[0]
            last = records[-1]
            lines.append(
                f"  指挥建议：{team_name} 于 {first['到达时间']} 小时左右从基地出发，"
                f"依照上述步骤顺序完成任务，预计在 {last['完成时间']} 小时左右收尾。"
            )
            lines.append("")

        return "\n".join(lines)

    def export_text_instructions(self, filepath: str = "dispatch_plan.txt") -> None:
        text = self.get_text_instructions()
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[Env] 已将详细调度方案保存到 {filepath}")

    def plot_damage_map(self, save_path: str = "damaged_nodes.png") -> None:
        print(f"[Env] 正在绘制受损节点图: {save_path}")
        fig, ax = ox.plot_graph(
            self.G,
            show=False,
            close=False,
            node_size=0,
            edge_color="#999999",
            edge_alpha=0.7,
        )

        infra_to_color = {
            "道路": "red",
            "通信": "blue",
            "电力": "orange",
            "供水": "green",
            "燃气": "purple",
        }

        xs, ys, colors, sizes = [], [], [], []
        for t in self.tasks:
            node_data = self.G.nodes[t.node]
            xs.append(node_data["x"])
            ys.append(node_data["y"])
            colors.append(infra_to_color.get(t.infra_type, "black"))
            sizes.append(30 + 20 * t.damage_level)

        ax.scatter(xs, ys, c=colors, s=sizes, alpha=0.9, zorder=5)
        ax.set_title("长江路街道受损基础设施节点分布图", fontproperties="SimHei")

        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("[Env] 受损节点图已保存。")

    def plot_routes(self, save_path: str = "routes.png") -> None:
        print(f"[Env] 正在绘制各专业队调度路线图: {save_path}")
        fig, ax = ox.plot_graph(
            self.G,
            show=False,
            close=False,
            node_size=0,
            edge_color="#dddddd",
            edge_alpha=0.7,
        )

        colors = ["red", "blue", "orange", "green", "purple"]

        for agent_id in range(self.n_agents):
            color = colors[agent_id % len(colors)]
            route = self.agent_routes.get(agent_id, [])
            if len(route) < 2:
                continue
            xs, ys = [], []
            for node in route:
                node_data = self.G.nodes[node]
                xs.append(node_data["x"])
                ys.append(node_data["y"])
            ax.plot(xs, ys, color=color, linewidth=2, alpha=0.9, label=self.team_names[agent_id])

        ax.set_title("长江路街道各专业抢修队调度路线图", fontproperties="SimHei")
        ax.legend(prop={"family": "SimHei", "size": 8})

        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("[Env] 调度路线图已保存。")

    def plot_gantt(self, save_path: str = "gantt.png") -> None:
        print(f"[Env] 正在绘制甘特图: {save_path}")
        fig, ax = plt.subplots(figsize=(10, 6))

        infra_to_color = {
            "道路": "red",
            "通信": "blue",
            "电力": "orange",
            "供水": "green",
            "燃气": "purple",
        }

        for i in range(self.n_agents):
            team_tasks = [t for t in self.tasks if t.assigned_team == i]
            for t in team_tasks:
                if t.start_time is None or t.finish_time is None:
                    continue
                start = t.start_time
                duration = t.finish_time - t.start_time
                ax.barh(
                    y=i,
                    width=duration,
                    left=start,
                    color=infra_to_color.get(t.infra_type, "gray"),
                    alpha=0.8,
                )
                ax.text(
                    start + duration / 2,
                    i,
                    f"T{t.id}",
                    va="center",
                    ha="center",
                    fontsize=8,
                    color="white",
                )

        ax.set_yticks(range(self.n_agents))
        ax.set_yticklabels(self.team_names, fontproperties="SimHei")
        ax.set_xlabel("时间（小时）", fontproperties="SimHei")
        ax.set_title("各专业队抢修任务甘特图", fontproperties="SimHei")

        fig.tight_layout()
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("[Env] 甘特图已保存。")
