from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import itertools
import math
import random

# ---------- 1. Problem configuration ----------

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
        """
        Upper bound on S_ck using floor(W_c / w_k).
        Works correctly for fractional capacities like 0.5 and 0.1.
        """
        limits: Dict[Tuple[int, int], int] = {}
        for c, cloud in self.clouds.items():
            for k, task in self.tasks.items():
                if task.resource > 0:
                    limits[(c, k)] = int(cloud.capacity / task.resource + 1e-9)
                else:
                    limits[(c, k)] = 0
        return limits


def example_config() -> ModelConfig:
    # Capacities W_c
    clouds = {
        1: CloudConfig(capacity=0.5),
        2: CloudConfig(capacity=0.4),
        3: CloudConfig(capacity=0.4),
    }

    # Task parameters (same for all clouds)
    tasks = {
        1: TaskConfig(arrival_rate=3.51, service_rate=0.90, resource=0.10),
        2: TaskConfig(arrival_rate=1.17, service_rate=0.30, resource=0.20),
    }

    # Rewards for static assignment r^p_{c,k}
    reward_static = {
        (1, 1): 1.00,  # cloud 1, type 1
        (2, 1): 0.90,  # cloud 2, type 1
        (3, 1): 1.25,  # cloud 3, type 1
        (1, 2): 4.00,  # cloud 1, type 2
        # (2, 2) is not allowed
        (3, 2): 5.00,  # cloud 3, type 2
    }

    # Rewards for on-demand assignment r^o_{c,k}
    reward_ondemand = {
        (1, 1): 0.20,
        (2, 1): 0.30,
        (3, 1): 0.25,
        (1, 2): 0.35,
        # (2, 2) is not allowed
        (3, 2): 0.40,
    }

    return ModelConfig(
        clouds=clouds,
        tasks=tasks,
        reward_static=reward_static,
        reward_ondemand=reward_ondemand,
        discount=0.95,
        reject_penalty=-1.0,
    )

# ---------- 2. State and action representation ----------

# State s = (S11, S12, S21, S22, S31, S32)
# S_ck = number of tasks of type k on cloud c
State = Tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class Action:
    cloud: int       # 1, 2, 3 or 0 for "reject"
    task_type: int   # 1 or 2
    mode: str        # "static", "ondemand", or "reject"


class StateActionSpaces:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.state_list: List[State] = self._enumerate_states()
        self.state_index: Dict[State, int] = {
            s: i for i, s in enumerate(self.state_list)
        }

    def _enumerate_states(self) -> List[State]:
        """
        Enumerate all accepted states:
        - Capacity constraint per cloud.
        - Task type 2 not allowed on cloud 2.
        """
        limits = self.cfg.max_tasks_per_cloud_type()

        def valid_state(s: State) -> bool:
            S11, S12, S21, S22, S31, S32 = s

            # Task type 2 not allowed on cloud 2
            if S22 != 0:
                return False

            # Cloud 1 capacity
            if (self.cfg.tasks[1].resource * S11 +
                self.cfg.tasks[2].resource * S12) > self.cfg.clouds[1].capacity:
                return False

            # Cloud 2 capacity (only type 1)
            if (self.cfg.tasks[1].resource * S21) > self.cfg.clouds[2].capacity:
                return False

            # Cloud 3 capacity
            if (self.cfg.tasks[1].resource * S31 +
                self.cfg.tasks[2].resource * S32) > self.cfg.clouds[3].capacity:
                return False

            return True

        max_11 = limits[(1, 1)]
        max_12 = limits[(1, 2)]
        max_21 = limits[(2, 1)]
        max_31 = limits[(3, 1)]
        max_32 = limits[(3, 2)]

        states: List[State] = []
        for S11, S12, S21, S31, S32 in itertools.product(
            range(max_11 + 1),
            range(max_12 + 1),
            range(max_21 + 1),
            range(max_31 + 1),
            range(max_32 + 1),
        ):
            s = (S11, S12, S21, 0, S31, S32)
            if valid_state(s):
                states.append(s)
        return states

    def actions_for_task(self, k: int) -> List[Action]:
        """
        Actions when a new task of type k arrives:
        - Place on any allowed cloud using static or on-demand.
        - Or reject.
        """
        acts: List[Action] = [Action(cloud=0, task_type=k, mode="reject")]
        for c in self.cfg.clouds.keys():
            if k == 2 and c == 2:
                continue
            acts.append(Action(cloud=c, task_type=k, mode="static"))
            acts.append(Action(cloud=c, task_type=k, mode="ondemand"))
        return acts


# ---------- 3. Transition model with uniformization ----------

def uniformization_rate(cfg: ModelConfig, s: State) -> float:
    """
    Compute v = sum of all arrival and service rates in state s.
    """
    S11, S12, S21, S22, S31, S32 = s

    n1 = S11 + S21 + S31
    n2 = S12 + S22 + S32

    lam1 = cfg.tasks[1].arrival_rate
    lam2 = cfg.tasks[2].arrival_rate
    mu1 = cfg.tasks[1].service_rate
    mu2 = cfg.tasks[2].service_rate

    v = lam1 + lam2 + mu1 * n1 + mu2 * n2
    if v <= 0.0:
        v = 1.0
    return v


def _can_place(cfg: ModelConfig, s: State, a: Action) -> bool:
    """
    Check capacity constraint if the arrival is placed using action a.
    """
    if a.mode == "reject" or a.cloud == 0:
        return True

    S11, S12, S21, S22, S31, S32 = s
    s_list = [S11, S12, S21, S22, S31, S32]

    if a.task_type == 1:
        if a.cloud == 1:
            s_list[0] += 1
        elif a.cloud == 2:
            s_list[2] += 1
        elif a.cloud == 3:
            s_list[4] += 1
    elif a.task_type == 2:
        if a.cloud == 1:
            s_list[1] += 1
        elif a.cloud == 3:
            s_list[5] += 1
        else:
            return False

    new_s = tuple(s_list)  # type: ignore
    S11, S12, S21, S22, S31, S32 = new_s

    if (cfg.tasks[1].resource * S11 +
        cfg.tasks[2].resource * S12) > cfg.clouds[1].capacity:
        return False

    if (cfg.tasks[1].resource * S21) > cfg.clouds[2].capacity:
        return False

    if (cfg.tasks[1].resource * S31 +
        cfg.tasks[2].resource * S32) > cfg.clouds[3].capacity:
        return False

    return True


def _apply_action_on_arrival(
    cfg: ModelConfig, s: State, a: Action
) -> Tuple[State, float]:
    """
    Apply action 'a' when an arrival of type a.task_type occurs in state s.
    Returns (next_state, reward).
    If action is reject or cannot place, returns (s, reject_penalty).
    """
    if a.mode == "reject" or a.cloud == 0 or not _can_place(cfg, s, a):
        return s, cfg.reject_penalty

    S11, S12, S21, S22, S31, S32 = s
    s_list = [S11, S12, S21, S22, S31, S32]

    if a.task_type == 1:
        if a.cloud == 1:
            s_list[0] += 1
        elif a.cloud == 2:
            s_list[2] += 1
        elif a.cloud == 3:
            s_list[4] += 1
    elif a.task_type == 2:
        if a.cloud == 1:
            s_list[1] += 1
        elif a.cloud == 3:
            s_list[5] += 1

    s_next = tuple(s_list)  # type: ignore

    if a.mode == "static":
        reward = cfg.reward_static.get((a.cloud, a.task_type), 0.0)
    else:
        reward = cfg.reward_ondemand.get((a.cloud, a.task_type), 0.0)

    return s_next, reward


def transitions_on_arrival(cfg: ModelConfig, s: State, a: Action, k: int) -> List[Tuple[State, float, float]]:
    """
    Returns list of (s_next, prob_conditional, reward) conditional on an arrival of type k occurring,
    when the agent chooses action a (which must be for task type k).
    For arrivals, the conditional distribution is typically deterministic:
      - either placement (deterministic next state) or rejection (stay in s).
    But we still return a list for uniformity.
    """
    # Sanity: action.task_type should match k, but we allow using action that has .task_type == k.
    if a.task_type != k:
        # treat as invalid: same-state, zero reward (or could be reject_penalty)
        return [(s, 1.0, cfg.reject_penalty)]

    # Apply action for this arrival type
    s_next, reward = _apply_action_on_arrival(cfg, s, a)
    return [(s_next, 1.0, reward)]


def departure_transitions(cfg: ModelConfig, s: State) -> List[Tuple[State, float]]:
    """
    Return list of (s_next, prob_conditional) for departures:
    - conditional on a departure of type 1 (choose among all running type1 tasks uniformly by counts)
    - conditional on a departure of type 2
    We'll return aggregated transitions for each departure type separately in calling code.
    """
    S11, S12, S21, S22, S31, S32 = s
    n1 = S11 + S21 + S31
    n2 = S12 + S22 + S32

    dep1_list: List[Tuple[State, float]] = []
    if n1 > 0:
        for (count, idx) in [
            (S11, 0),
            (S21, 2),
            (S31, 4),
        ]:
            if count == 0:
                continue
            prob_task = count / n1
            lst = list(s)
            lst[idx] -= 1
            s_next = tuple(lst)  # type: ignore
            dep1_list.append((s_next, prob_task))
    else:
        dep1_list.append((s, 1.0))  # no type1 tasks -> improbable but keep degenerate

    dep2_list: List[Tuple[State, float]] = []
    if n2 > 0:
        for (count, idx) in [
            (S12, 1),
            (S32, 5),
        ]:
            if count == 0:
                continue
            prob_task = count / n2
            lst = list(s)
            lst[idx] -= 1
            s_next = tuple(lst)  # type: ignore
            dep2_list.append((s_next, prob_task))
    else:
        dep2_list.append((s, 1.0))

    return dep1_list, dep2_list


# ---------- 4. Value iteration (fixed) ----------

def value_iteration(cfg: ModelConfig, spaces: StateActionSpaces, max_iters=2000, tol=1e-6):
    num_states = len(spaces.state_list)
    V = [0.0] * num_states
    policy: Dict[Tuple[int, int], Action] = {}  # (state_index, arrival_type) -> Action

    for it in range(max_iters):
        delta = 0.0
        V_new = V.copy()

        for i, s in enumerate(spaces.state_list):
            # compute uniformization rate and event probabilities
            v = uniformization_rate(cfg, s)

            lam1 = cfg.tasks[1].arrival_rate
            lam2 = cfg.tasks[2].arrival_rate
            mu1 = cfg.tasks[1].service_rate
            mu2 = cfg.tasks[2].service_rate

            S11, S12, S21, S22, S31, S32 = s
            n1 = S11 + S21 + S31
            n2 = S12 + S22 + S32

            p_arr1 = lam1 / v
            p_arr2 = lam2 / v
            p_dep1 = (mu1 * n1) / v if n1 > 0 else 0.0
            p_dep2 = (mu2 * n2) / v if n2 > 0 else 0.0

            # --- arrivals: for each arrival type, find best action and its expected Q ---
            # Type 1
            best_Q1 = -math.inf
            best_a1 = None
            for a in spaces.actions_for_task(1):
                # get conditional transitions when arrival type1 occurs and we use action a
                trans = transitions_on_arrival(cfg, s, a, 1)  # list of (s_next, prob_cond, reward)
                Q = 0.0
                for s_next, prob_cond, reward in trans:
                    j = spaces.state_index[s_next]
                    Q += prob_cond * (reward + cfg.discount * V[j])
                if Q > best_Q1:
                    best_Q1 = Q
                    best_a1 = a
            if best_a1 is None:
                # No available actions? treat as reject
                best_Q1 = cfg.reject_penalty + cfg.discount * V[i]
                best_a1 = Action(cloud=0, task_type=1, mode="reject")
            policy[(i, 1)] = best_a1

            # Type 2
            best_Q2 = -math.inf
            best_a2 = None
            for a in spaces.actions_for_task(2):
                trans = transitions_on_arrival(cfg, s, a, 2)
                Q = 0.0
                for s_next, prob_cond, reward in trans:
                    j = spaces.state_index[s_next]
                    Q += prob_cond * (reward + cfg.discount * V[j])
                if Q > best_Q2:
                    best_Q2 = Q
                    best_a2 = a
            if best_a2 is None:
                best_Q2 = cfg.reject_penalty + cfg.discount * V[i]
                best_a2 = Action(cloud=0, task_type=2, mode="reject")
            policy[(i, 2)] = best_a2

            # --- departures: compute expected future value after departure (no immediate reward) ---
            dep1_list, dep2_list = departure_transitions(cfg, s)

            # Expected gamma*V after a type1 departure (conditional on departure)
            exp_after_dep1 = 0.0
            if p_dep1 > 0:
                for s_next, prob_cond in dep1_list:
                    j = spaces.state_index[s_next]
                    exp_after_dep1 += prob_cond * (cfg.discount * V[j])

            # Expected gamma*V after a type2 departure (conditional on departure)
            exp_after_dep2 = 0.0
            if p_dep2 > 0:
                for s_next, prob_cond in dep2_list:
                    j = spaces.state_index[s_next]
                    exp_after_dep2 += prob_cond * (cfg.discount * V[j])

            # Compose the Bellman-like uniformized expected value:
            # V(s) = p_arr1 * max_a Q1(a) + p_arr2 * max_a Q2(a)
            #        + p_dep1 * E[ gamma * V(s') | dep1 ]
            #        + p_dep2 * E[ gamma * V(s') | dep2 ]
            # Note: arrivals include immediate reward; departures don't.
            V_s = 0.0
            V_s += p_arr1 * best_Q1
            V_s += p_arr2 * best_Q2
            V_s += p_dep1 * exp_after_dep1
            V_s += p_dep2 * exp_after_dep2

            # In rare case v was set to 1 as fallback (when there are no events),
            # we should keep V_s defined — the above covers that.

            V_new[i] = V_s

            delta = max(delta, abs(V_new[i] - V[i]))

        V = V_new

        if it % 20 == 0:
            print(f"Iteration {it}, delta = {delta:.4e}")
        if delta < tol:
            print(f"Converged at iteration {it}, delta = {delta:.4e}")
            break

    return V, policy

def sample_next_event(cfg: ModelConfig, s: State) -> Tuple[str, float]:
    """
    Returns:
        event_type: "arr1", "arr2", "dep1", "dep2"
        time: sampled exponential time
    Used only for MS3 simulation (not for MDP).
    """
    S11, S12, S21, S22, S31, S32 = s

    n1 = S11 + S21 + S31
    n2 = S12 + S22 + S32

    lam1 = cfg.tasks[1].arrival_rate
    lam2 = cfg.tasks[2].arrival_rate
    mu1  = cfg.tasks[1].service_rate
    mu2  = cfg.tasks[2].service_rate

    rates = {
        "arr1": lam1,
        "arr2": lam2,
        "dep1": mu1 * n1,
        "dep2": mu2 * n2,
    }

    times = {}
    for ev, rate in rates.items():
        times[ev] = random.expovariate(rate) if rate > 0 else float("inf")

    # event with minimum sampled time
    ev = min(times, key=times.get)
    return ev, times[ev]

def apply_departure(cfg: ModelConfig, s: State, event_type: str) -> State:
    """
    Apply a SINGLE departure event to state s.
    Removes exactly one task, chosen according to the same distribution used in MS1 departure_transitions().
    """
    S11, S12, S21, S22, S31, S32 = s

    if event_type == "dep1":
        # Total type-1 tasks
        n1 = S11 + S21 + S31
        if n1 == 0:
            return s  # no type1 tasks
        r = random.randint(1, n1)
        if r <= S11:
            return (S11-1, S12, S21, S22, S31, S32)
        elif r <= S11 + S21:
            return (S11, S12, S21-1, S22, S31, S32)
        else:
            return (S11, S12, S21, S22, S31-1, S32)

    elif event_type == "dep2":
        # Total type-2 tasks (cloud 1 & 3)
        n2 = S12 + S32
        if n2 == 0:
            return s
        r = random.randint(1, n2)
        if r <= S12:
            return (S11, S12-1, S21, S22, S31, S32)
        else:
            return (S11, S12, S21, S22, S31, S32-1)

    return s


if __name__ == "__main__":
    cfg = example_config()
    spaces = StateActionSpaces(cfg)
    print(f"Number of states: {len(spaces.state_list)}")
    V, policy = value_iteration(cfg, spaces)
    for idx, s in list(enumerate(spaces.state_list))[:20]:
        a1 = policy.get((idx, 1))
        a2 = policy.get((idx, 2))
        print(idx, s, "-> type1:", a1, " | type2:", a2)
