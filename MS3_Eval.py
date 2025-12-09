# MS3_Evaluation.py
"""
Milestone 3: Performance evaluation & comparison for MDP vs Q-Learning policies.
This file reuses ALL definitions from:
    MS1_MDP.py
    MS2_Qlearning.py
and does NOT redefine any classes or helpers.
"""

import random
import pickle
import csv
import os
import matplotlib.pyplot as plt

# Import everything needed from MS1 & MS2
from MS1_MDP import (
    example_config,
    StateActionSpaces,
    Action,
    value_iteration,
    _apply_action_on_arrival,
    _can_place,
    sample_next_event,
    apply_departure
)

from MS2_Qlearning import q_learning


# -------------------------
# Load saved policies if available
# -------------------------
def try_load_policy(fname):
    if os.path.exists(fname):
        try:
            with open(fname, "rb") as f:
                print(f"Loaded {fname}")
                return pickle.load(f)
        except:
            pass
    return None


# -------------------------
# Simulation using imported MS1 logic
# -------------------------
def simulate_policy(cfg, spaces, policy, n_arrivals=50000, seed=None):

    if seed is not None:
        random.seed(seed)

    # initial empty state
    s = (0, 0, 0, 0, 0, 0)

    arrivals_processed = 0
    total_reward = 0
    n_accept = 0
    n_reject = 0

    completions = {(1,1):0,(2,1):0,(3,1):0,(1,2):0,(3,2):0}

    util_times = []
    util_points = []

    cap1 = cfg.clouds[1].capacity
    cap2 = cfg.clouds[2].capacity
    cap3 = cfg.clouds[3].capacity

    sum_u1 = 0
    sum_u2 = 0
    sum_u3 = 0

    while arrivals_processed < n_arrivals:

        # ---- simulate until next ARRIVAL ----
        while True:
            ev, dt = sample_next_event(cfg, s)

            if ev in ("arr1", "arr2"):
                arrival_type = 1 if ev == "arr1" else 2
                break

            # ---- departure event ----
            S11,S12,S21,S22,S31,S32 = s

            if ev == "dep1":
                tot = S11 + S21 + S31
                if tot > 0:
                    r = random.randint(1, tot)
                    if r <= S11:
                        completions[(1,1)] += 1
                    elif r <= S11 + S21:
                        completions[(2,1)] += 1
                    else:
                        completions[(3,1)] += 1

            elif ev == "dep2":
                tot = S12 + S32
                if tot > 0:
                    r = random.randint(1, tot)
                    if r <= S12:
                        completions[(1,2)] += 1
                    else:
                        completions[(3,2)] += 1

            s = apply_departure(cfg, s, ev)

        # ---- arrival decision ----
        s_idx = spaces.state_index[s]
        a = policy.get((s_idx, arrival_type), Action(0, arrival_type, "reject"))

        next_s, reward = _apply_action_on_arrival(cfg, s, a)

        accepted = not (a.cloud == 0 or a.mode == "reject" or not _can_place(cfg, s, a))
        if accepted:
            n_accept += 1
        else:
            n_reject += 1

        total_reward += reward
        arrivals_processed += 1

        # utilization tracking
        S11,S12,S21,S22,S31,S32 = next_s
        u1 = S11*cfg.tasks[1].resource + S12*cfg.tasks[2].resource
        u2 = S21*cfg.tasks[1].resource
        u3 = S31*cfg.tasks[1].resource + S32*cfg.tasks[2].resource

        sum_u1 += u1
        sum_u2 += u2
        sum_u3 += u3

        util_times.append(arrivals_processed)
        util_points.append((
            u1/cap1, u2/cap2, u3/cap3
        ))

        s = next_s

    metrics = {
        "avg_reward": total_reward / arrivals_processed,
        "accept_rate": n_accept / arrivals_processed,
        "reject_rate": n_reject / arrivals_processed,
        "util1": sum_u1 / arrivals_processed / cap1,
        "util2": sum_u2 / arrivals_processed*0 if cap2==0 else sum_u2 / arrivals_processed / cap2,
        "util3": sum_u3 / arrivals_processed / cap3,
        "throughput": sum(completions.values()) / arrivals_processed,
    }

    return metrics, completions, (util_times, util_points)


# -------------------------
# Compare policies
# -------------------------
def evaluate_and_compare(cfg, spaces, policy_mdp, policy_q, n_arrivals=50000):

    print("\n=== Evaluating MDP policy ===")
    mdp_res = simulate_policy(cfg, spaces, policy_mdp, n_arrivals=n_arrivals)

    print("\n=== Evaluating Q-learning policy ===")
    q_res = simulate_policy(cfg, spaces, policy_q, n_arrivals=n_arrivals)

    mdp_metrics = mdp_res[0]
    q_metrics = q_res[0]

    print("\n=========== Summary ===========")
    print("{:25s} {:>12s} {:>12s}".format("Metric","MDP","Q-Learn"))
    for key in ["avg_reward","accept_rate","reject_rate","util1","util2","util3","throughput"]:
        print(f"{key:25s} {mdp_metrics[key]:12.6f} {q_metrics[key]:12.6f}")

    return mdp_res, q_res


# -------------------------
# Main
# -------------------------
def main():

    cfg = example_config()
    spaces = StateActionSpaces(cfg)

    print(f"State count = {len(spaces.state_list)}")

    # load policies
    policy_mdp = try_load_policy("policy_mdp.pkl")
    policy_q   = try_load_policy("policy_q.pkl")

    # if missing, recompute
    if policy_mdp is None:
        print("Computing MDP policy...")
        V, policy_mdp = value_iteration(cfg, spaces)
        pickle.dump(policy_mdp, open("policy_mdp.pkl","wb"))

    if policy_q is None:
        print("Computing Q-learning policy...")
        Q, policy_q = q_learning(cfg, spaces)
        pickle.dump(policy_q, open("policy_q.pkl","wb"))

    # evaluate
    mdp_res, q_res = evaluate_and_compare(cfg, spaces, policy_mdp, policy_q, n_arrivals=50000)

    print("\nDone — MS3 complete.")


if __name__ == "__main__":
    main()
