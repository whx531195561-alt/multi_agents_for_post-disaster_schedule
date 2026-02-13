from __future__ import annotations

from typing import List

import numpy as np
import networkx as nx

from city_env import CityRepairEnv
from agents_marl import QLearningAgent


def centralized_greedy_actions(env: CityRepairEnv) -> List[int]:
    """
    集中式贪心调度（时间单位为小时）：
    - 综合考虑：距离、队伍当前工作量、专业匹配、任务优先级、截止时间与预估完成时间差
    """
    n_agents = env.n_agents
    wait_action = env.n_tasks
    actions = [wait_action] * n_agents

    remaining_task_ids = [i for i, t in enumerate(env.tasks) if not t.is_repaired]
    if not remaining_task_ids:
        return actions

    triplets = []  # (cost, agent_id, task_id)

    # 超参数
    distance_weight = 1.0
    load_weight = 0.8
    lateness_base_weight = 2.0
    major_bonus_factor = 0.7
    non_major_factor = 1.2
    priority_factor_map = {1: 0.7, 2: 1.0, 3: 1.3}

    for agent_id in range(n_agents):
        current_node = env.agent_nodes[agent_id]
        current_load = env.agent_times[agent_id]  # 小时
        major = env.team_major.get(agent_id)

        for task_id in remaining_task_ids:
            task = env.tasks[task_id]

            # 距离（米）
            try:
                dist = nx.shortest_path_length(
                    env.G,
                    source=current_node,
                    target=task.node,
                    weight="length",
                )
            except Exception:
                continue

            # 行驶时间 + 抢修时间（小时）
            travel_est = (dist / 1000.0) / 30.0
            repair_est = env._compute_repair_time(agent_id, task)
            finish_est = current_load + travel_est + repair_est

            slack = task.deadline - finish_est
            lateness = max(0.0, -slack)

            norm_dist = dist / 1000.0
            norm_load = current_load / 10.0

            cost = distance_weight * norm_dist + load_weight * norm_load

            if major is not None and task.infra_type == major:
                cost *= major_bonus_factor
            else:
                cost *= non_major_factor

            p_factor = priority_factor_map.get(task.priority, 1.0)
            cost *= p_factor

            lateness_weight = lateness_base_weight
            if task.priority == 1:
                lateness_weight *= 2.0
            cost += lateness_weight * lateness

            triplets.append((cost, agent_id, task_id))

    triplets.sort(key=lambda x: x[0])

    assigned_tasks = set()
    assigned_agents = set()

    for cost, agent_id, task_id in triplets:
        if agent_id in assigned_agents:
            continue
        if task_id in assigned_tasks:
            continue
        actions[agent_id] = task_id
        assigned_agents.add(agent_id)
        assigned_tasks.add(task_id)
        if len(assigned_agents) == n_agents or len(assigned_tasks) == len(remaining_task_ids):
            break

    return actions


def train_marl(
    n_episodes: int = 100,
    n_agents: int = 5,
    n_tasks: int = 12,
    seed: int = 0,
) -> List[QLearningAgent]:
    """
    简单的多智能体 Q-learning 训练过程（示例性质，时间单位为小时）。
    """
    env = CityRepairEnv(
        n_agents=n_agents,
        n_tasks=n_tasks,
        seed=seed,
        max_time=72.0,   # 训练阶段假设 3 天内必须完成
    )

    agents: List[QLearningAgent] = [
        QLearningAgent(agent_id=i, env=env) for i in range(n_agents)
    ]

    print(f"[Train] 开始训练，共 {n_episodes} 个 episode。")
    for ep in range(n_episodes):
        env.reset()
        done = False
        ep_rewards = np.zeros(n_agents, dtype=float)

        while not done:
            actions = [ag.select_action(training=True) for ag in agents]
            _, rewards, done, info = env.step(actions)

            for i, ag in enumerate(agents):
                ag.learn(reward=rewards[i], done=done)
                ep_rewards[i] += rewards[i]

        print(
            f"[Train] Episode {ep + 1}/{n_episodes} | "
            f"平均奖励: {ep_rewards.mean():.2f} | "
            f"剩余任务数: {info['剩余任务数']}"
        )

    print("[Train] 训练结束。")
    return agents


def print_evaluation_metrics(env: CityRepairEnv) -> None:
    """
    打印调度效果评价指标（时间单位：小时）：
    - 任务完成率、按时完成率
    - 各专业队总工作时间及负载均衡情况
    - 高优先级任务完成情况
    """
    schedule = env.get_schedule()
    team_times = [info["总用时"] for info in schedule.values()]
    total_tasks = len(env.tasks)
    completed_tasks = sum(1 for t in env.tasks if t.is_repaired)
    on_time_tasks = sum(
        1 for t in env.tasks
        if t.is_repaired and (t.finish_time is not None) and (t.finish_time <= t.deadline)
    )

    avg_time = float(np.mean(team_times)) if team_times else 0.0
    std_time = float(np.std(team_times)) if team_times else 0.0

    high_tasks = [t for t in env.tasks if t.priority == 1]
    high_done = sum(1 for t in high_tasks if t.is_repaired)
    high_on_time = sum(
        1 for t in high_tasks
        if t.is_repaired and (t.finish_time is not None) and (t.finish_time <= t.deadline)
    )

    late_tasks = [t for t in env.tasks if t.delay > 0.0]
    avg_delay = float(np.mean([t.delay for t in late_tasks])) if late_tasks else 0.0

    print("\n================= 调度效果评价指标 =================")
    print(f"任务总数：{total_tasks}")
    print(f"已完成任务数：{completed_tasks}")
    print(f"按时完成任务数：{on_time_tasks}")
    if completed_tasks > 0:
        print(f"按时完成率：{on_time_tasks / completed_tasks * 100:.1f}%")
    print(f"平均延误时间（仅统计逾期任务，小时）：{avg_delay:.2f}")

    print("\n各专业队总工作时间（小时）：")
    for team_name, info in schedule.items():
        print(f"  {team_name}: {info['总用时']}")

    print(f"\n队伍平均工作时间（小时）：{avg_time:.2f}")
    print(f"队伍负载标准差（越小表示越均衡，单位：小时）：{std_time:.2f}")

    print("\n高优先级任务统计：")
    print(f"  高优先级任务总数：{len(high_tasks)}")
    print(f"  已完成：{high_done}")
    print(f"  按时完成：{high_on_time}")
    if len(high_tasks) > 0:
        print(f"  高优先级任务完成率：{high_done / len(high_tasks) * 100:.1f}%")
        print(f"  高优先级任务按时完成率：{high_on_time / len(high_tasks) * 100:.1f}%")


def run_greedy_demo(
    n_agents: int = 5,
    n_tasks: int = 12,
    seed: int = 0,
) -> None:
    """
    使用集中式贪心分配策略运行一条完整调度，并生成：
    - 各专业队调度方案（表格）
    - 文字调度命令（dispatch_plan.txt）
    - 调度效果指标
    - damaged_nodes.png / routes.png / gantt.png
    （时间单位均为小时）
    """
    env = CityRepairEnv(
        n_agents=n_agents,
        n_tasks=n_tasks,
        seed=seed,
        max_time=1e6,   # 足够大，保证能完成
    )
    env.reset()

    done = False
    step_id = 0
    print("[Demo] 使用集中式贪心分配策略进行调度模拟。")
    while not done:
        actions = centralized_greedy_actions(env)
        _, _, done, info = env.step(actions)
        step_id += 1
        print(
            f"[Demo] 步骤 {step_id} | "
            f"全局时间: {info['当前全局时间']:.2f} 小时 | "
            f"剩余任务: {info['剩余任务数']}"
        )

    schedule = env.get_schedule()
    print("\n================= 各专业抢修队调度方案（表格） =================")
    for team_name, team_info in schedule.items():
        print(f"\n【{team_name}】")
        print(f"总用时：{team_info['总用时']} 小时")
        print("路线节点序列（用于画图）：")
        print("  " + " -> ".join(str(n) for n in team_info["路线节点序列"]))

        print("任务执行明细（可直接作为抢修顺序参考）：")
        if not team_info["任务执行明细"]:
            print("  （本队没有承担任务）")
        else:
            print("  任务编号 | 节点编号 | 位置描述 | 类型 | 损坏 | 优先级 | 截止时间 | 到达时间 | 完成时间 | 是否逾期 | 延误(小时)")
            for rec in team_info["任务执行明细"]:
                loc_brief = rec["位置描述"][:18]
                late_flag = "是" if rec["是否逾期"] else "否"
                print(
                    f"  {rec['任务编号']:>4}   | "
                    f"{rec['节点编号']:>8} | "
                    f"{loc_brief:<18} | "
                    f"{rec['基础设施类型']:<2} | "
                    f"{rec['损坏等级']:>2}   | "
                    f"{rec['优先级标签']:<2}    | "
                    f"{rec['截止时间']:>8.2f} | "
                    f"{rec['到达时间']:>8.2f} | "
                    f"{rec['完成时间']:>8.2f} | "
                    f"{late_flag:^6} | "
                    f"{rec['延误时间']:>5.2f}"
                )

    print("\n================= 面向指挥员的文字版调度命令 =================")
    text_plan = env.get_text_instructions()
    print(text_plan)
    env.export_text_instructions("dispatch_plan.txt")

    print_evaluation_metrics(env)

    env.plot_damage_map("damaged_nodes.png")
    env.plot_routes("routes.png")
    env.plot_gantt("gantt.png")
    print("\n[Demo] 已生成图像：damaged_nodes.png, routes.png, gantt.png 和文字调度方案 dispatch_plan.txt")


if __name__ == "__main__":
    trained_agents = train_marl(
        n_episodes=50,
        n_agents=5,
        n_tasks=12,
        seed=0,
    )

    run_greedy_demo(
        n_agents=5,
        n_tasks=12,
        seed=1,
    )
