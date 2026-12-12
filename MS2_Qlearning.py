# milestone2_qlearning.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import itertools
import math
import random
import time

# ----------------- (reuse your config + helper classes) -----------------

@dataclass
class CloudConfig:
    capacity: float  # W_c


@dataclass
class TaskConfig:
    arrival_rate: float  # λ_k
    service_rate: float  # μ_k
    resource: float      # w_k


@dataclass
class ModelConfig:
    clouds: Dict[int, CloudConfig]                # cloud_id -> CloudConfig
    tasks: Dict[int, TaskConfig]                  # task_type -> TaskConfig
    reward_static: Dict[Tuple[int, int], float]   # (cloud, type) -> reward
    reward_ondemand: Dict[Tuple[int, int], float] # (cloud, type) -> reward
    discount: float = 0.95
    reject_penalty: float = 0.0

    def max_tasks_per_cloud_type(self) -> Dict[Tuple[int, int], int]:
        limits: Dict[Tuple[int, int], int] = {}
        for c, cloud in self.clouds.items():
            for k, task in self.tasks.items():
                if task.resource > 0:
                    limits[(c, k)] = int(cloud.capacity / task.resource + 1e-9)
                else:
                    limits[(c, k)] = 0
        return limits


def example_config() -> ModelConfig:
    clouds = {1: CloudConfig(capacity=0.5), 2: CloudConfig(capacity=0.4), 3: CloudConfig(capacity=0.4)}
    tasks = {
        1: TaskConfig(arrival_rate=3.51, service_rate=0.90, resource=0.10),
        2: TaskConfig(arrival_rate=1.17, service_rate=0.30, resource=0.20),
    }
    reward_static = {(1,1):1.00,(2,1):0.90,(3,1):1.25,(1,2):4.00,(3,2):5.00}
    reward_ondemand = {(1,1):0.20,(2,1):0.30,(3,1):0.25,(1,2):0.35,(3,2):0.40}
    return ModelConfig(clouds=clouds, tasks=tasks, reward_static=reward_static,
                       reward_ondemand=reward_ondemand, discount=0.95, reject_penalty=-1.0)


# State and action classes (same as your MDP code)
State = Tuple[int, int, int, int, int, int]

@dataclass(frozen=True)
class Action:
    cloud: int
    task_type: int
    mode: str  # "static","ondemand","reject"

class StateActionSpaces:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.state_list: List[State] = self._enumerate_states()
        self.state_index: Dict[State, int] = {s: i for i, s in enumerate(self.state_list)}

    def _enumerate_states(self) -> List[State]:
        limits = self.cfg.max_tasks_per_cloud_type()
        def valid_state(s: State) -> bool:
            S11, S12, S21, S22, S31, S32 = s
            if S22 != 0: return False
            if (self.cfg.tasks[1].resource * S11 + self.cfg.tasks[2].resource * S12) > self.cfg.clouds[1].capacity: return False
            if (self.cfg.tasks[1].resource * S21) > self.cfg.clouds[2].capacity: return False
            if (self.cfg.tasks[1].resource * S31 + self.cfg.tasks[2].resource * S32) > self.cfg.clouds[3].capacity: return False
            return True

        max_11 = limits[(1,1)]; max_12 = limits[(1,2)]
        max_21 = limits[(2,1)]; max_31 = limits[(3,1)]; max_32 = limits[(3,2)]
        states: List[State] = []
        for S11, S12, S21, S31, S32 in itertools.product(range(max_11+1), range(max_12+1), range(max_21+1), range(max_31+1), range(max_32+1)):
            s = (S11, S12, S21, 0, S31, S32)
            if valid_state(s):
                states.append(s)
        return states

    def actions_for_task(self, k: int) -> List[Action]:
        acts: List[Action] = [Action(cloud=0, task_type=k, mode="reject")]
        for c in self.cfg.clouds.keys():
            if k == 2 and c == 2: continue
            acts.append(Action(cloud=c, task_type=k, mode="static"))
            acts.append(Action(cloud=c, task_type=k, mode="ondemand"))
        return acts

# ----------------- Reuse placement & transition helpers -----------------

def _can_place(cfg: ModelConfig, s: State, a: Action) -> bool:
    if a.mode == "reject" or a.cloud == 0:
        return True
    S11, S12, S21, S22, S31, S32 = s
    s_list = [S11, S12, S21, S22, S31, S32]
    if a.task_type == 1:
        if a.cloud == 1: s_list[0] += 1
        elif a.cloud == 2: s_list[2] += 1
        elif a.cloud == 3: s_list[4] += 1
    else:
        if a.cloud == 1: s_list[1] += 1
        elif a.cloud == 3: s_list[5] += 1
        else: return False
    S11, S12, S21, S22, S31, S32 = tuple(s_list)
    if (cfg.tasks[1].resource * S11 + cfg.tasks[2].resource * S12) > cfg.clouds[1].capacity: return False
    if (cfg.tasks[1].resource * S21) > cfg.clouds[2].capacity: return False
    if (cfg.tasks[1].resource * S31 + cfg.tasks[2].resource * S32) > cfg.clouds[3].capacity: return False
    return True

def _apply_action_on_arrival(cfg: ModelConfig, s: State, a: Action) -> Tuple[State, float]:
    if a.mode == "reject" or a.cloud == 0 or not _can_place(cfg, s, a):
        return s, cfg.reject_penalty
    S11, S12, S21, S22, S31, S32 = s
    s_list = [S11, S12, S21, S22, S31, S32]
    if a.task_type == 1:
        if a.cloud == 1: s_list[0] += 1
        elif a.cloud == 2: s_list[2] += 1
        elif a.cloud == 3: s_list[4] += 1
    else:
        if a.cloud == 1: s_list[1] += 1
        elif a.cloud == 3: s_list[5] += 1
    s_next = tuple(s_list)
    reward = cfg.reward_static.get((a.cloud, a.task_type), 0.0) if a.mode == "static" else cfg.reward_ondemand.get((a.cloud, a.task_type), 0.0)
    return s_next, reward

def uniformization_rate(cfg: ModelConfig, s: State) -> float:
    S11, S12, S21, S22, S31, S32 = s
    n1 = S11 + S21 + S31
    n2 = S12 + S22 + S32
    lam1 = cfg.tasks[1].arrival_rate
    lam2 = cfg.tasks[2].arrival_rate
    mu1 = cfg.tasks[1].service_rate
    mu2 = cfg.tasks[2].service_rate
    v = lam1 + lam2 + mu1 * n1 + mu2 * n2
    if v <= 0.0: v = 1.0
    return v

# ----------------- Simulator helpers -----------------

def sample_next_event(cfg: ModelConfig, s: State) -> Tuple[str, float]:
    """
    Return (event_type, dt)
    event_type in {"arr1","arr2","dep1","dep2"}
    dt sampled via exponential with corresponding rate.
    If a rate is zero, we return +inf dt.
    """
    S11, S12, S21, S22, S31, S32 = s
    n1 = S11 + S21 + S31
    n2 = S12 + S22 + S32

    lam1 = cfg.tasks[1].arrival_rate
    lam2 = cfg.tasks[2].arrival_rate
    mu1 = cfg.tasks[1].service_rate
    mu2 = cfg.tasks[2].service_rate

    rates = {
        "arr1": lam1,
        "arr2": lam2,
        "dep1": mu1 * n1,
        "dep2": mu2 * n2
    }
    # sample times (exponential). For zero rate -> inf
    times = {}
    for ev, rate in rates.items():
        if rate > 0:
            times[ev] = random.expovariate(rate)
        else:
            times[ev] = float("inf")
    # choose min
    ev = min(times, key=times.get)
    return ev, times[ev]

def apply_departure(cfg: ModelConfig, s: State, event_type: str) -> State:
    """
    For a departure event, remove one task of the matching type chosen uniformly among counts.
    """
    S11, S12, S21, S22, S31, S32 = s
    if event_type == "dep1":
        n1 = S11 + S21 + S31
        if n1 == 0: return s
        # choose which cloud loses a type1 task proportional to counts
        choices = []
        if S11 > 0: choices.extend([(0)] * S11)
        if S21 > 0: choices.extend([(2)] * S21)
        if S31 > 0: choices.extend([(4)] * S31)
        idx = random.choice(choices)
        lst = list(s); lst[idx] -= 1; return tuple(lst)
    elif event_type == "dep2":
        n2 = S12 + S22 + S32
        if n2 == 0: return s
        choices = []
        if S12 > 0: choices.extend([(1)] * S12)
        if S32 > 0: choices.extend([(5)] * S32)
        idx = random.choice(choices)
        lst = list(s); lst[idx] -= 1; return tuple(lst)
    else:
        return s

# ----------------- Q-Learning -----------------

def q_learning(cfg: ModelConfig, spaces: StateActionSpaces,
               episodes: int = 20000,
               max_arrivals_per_episode: int = 200,
               alpha: float = 0.1,
               gamma: float = 0.95,
               eps_start: float = 0.6,
               eps_end: float = 0.05,
               eps_decay_steps: int = 15000,
               seed: int = None):
    if seed is not None:
        random.seed(seed)

    # Initialize Q: nested dict Q[(state_index,k)][action_index] -> value
    Q: Dict[Tuple[int,int], List[float]] = {}
    actions_cache: Dict[int, List[Action]] = {}
    for i, s in enumerate(spaces.state_list):
        for k in (1,2):
            acts = spaces.actions_for_task(k)
            actions_cache[(i,k)] = acts
            Q[(i,k)] = [0.0 for _ in range(len(acts))]

    def epsilon_by_step(step: int) -> float:
        if step >= eps_decay_steps: return eps_end
        return eps_start - (eps_start - eps_end) * (step / eps_decay_steps)

    total_steps = 0
    start_time = time.time()

    for ep in range(episodes):
        # Reset env: start from empty state (common) or random small state
        s = (0,0,0,0,0,0)
        i_s = spaces.state_index[s]

        # Each episode we simulate until a fixed number of decisions (arrivals)
        arrivals_this_episode = 0
        while arrivals_this_episode < max_arrivals_per_episode:
            # Simulate until next arrival (processing departures that occur before it)
            while True:
                ev, dt = sample_next_event(cfg, s)
                if ev in ("arr1", "arr2"):
                    arrival_type = 1 if ev == "arr1" else 2
                    break
                # departure: apply and continue simulating
                s = apply_departure(cfg, s, ev)
            # Now arrival event of type arrival_type occurs in state s
            i_s = spaces.state_index[s]
            acts = actions_cache[(i_s, arrival_type)]
            # epsilon greedy select action index
            eps = epsilon_by_step(total_steps)
            if random.random() < eps:
                a_idx = random.randrange(len(acts))
            else:
                # pick argmax (break ties randomly)
                qlist = Q[(i_s, arrival_type)]
                maxq = max(qlist)
                candidates = [idx for idx, qv in enumerate(qlist) if abs(qv - maxq) < 1e-12]
                a_idx = random.choice(candidates)

            a = acts[a_idx]
            # Apply action immediately (arrival accepted/rejected)
            s_after, reward = _apply_action_on_arrival(cfg, s, a)

            # Now simulate until the next arrival to get (s_next_decision, next_arrival_type)
            s_next = s_after
            while True:
                ev2, dt2 = sample_next_event(cfg, s_next)
                if ev2 in ("arr1", "arr2"):
                    next_arrival_type = 1 if ev2 == "arr1" else 2
                    break
                s_next = apply_departure(cfg, s_next, ev2)

            i_next = spaces.state_index[s_next]
            # compute max_a' Q[(i_next, next_arrival_type)]
            qlist_next = Q[(i_next, next_arrival_type)]
            max_q_next = max(qlist_next) if qlist_next else 0.0

            # Q-learning update
            cur_q = Q[(i_s, arrival_type)][a_idx]
            target = reward + gamma * max_q_next
            Q[(i_s, arrival_type)][a_idx] = cur_q + alpha * (target - cur_q)

            # advance
            s = s_next
            total_steps += 1
            arrivals_this_episode += 1

        # optional logging
        if (ep+1) % max(1, episodes//20) == 0:
            elapsed = time.time() - start_time
            print(f"Episode {ep+1}/{episodes} - total_steps {total_steps} - eps {epsilon_by_step(total_steps):.4f} - elapsed {elapsed:.1f}s")

    # derive policy: for each state and arrival type choose argmax action
    policy: Dict[Tuple[int,int], Action] = {}
    for (i,k), qlist in Q.items():
        acts = actions_cache[(i,k)]
        best_idx = max(range(len(qlist)), key=lambda idx: qlist[idx])
        policy[(i,k)] = acts[best_idx]

    return Q, policy

# ----------------- Run training when executed as script -----------------
if __name__ == "__main__":
    cfg = example_config()
    spaces = StateActionSpaces(cfg)
    print(f"Number of states: {len(spaces.state_list)}")

    # training parameters you can tweak
    Q, policy = q_learning(cfg, spaces,
                           episodes=4000,
                           max_arrivals_per_episode=150,
                           alpha=0.1,
                           gamma=0.95,
                           eps_start=0.6,
                           eps_end=0.05,
                           eps_decay_steps=200000,
                           seed=42)

    # print first 20 states' learned policy
    for idx, s in list(enumerate(spaces.state_list))[:20]:
        a1 = policy.get((idx,1))
        a2 = policy.get((idx,2))
        print(idx, s, "-> type1:", a1, "| type2:", a2)

    # Optionally: save Q and policy to disk or return them for further analysis
