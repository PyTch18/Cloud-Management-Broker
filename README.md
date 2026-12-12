# Cloud Management Broker

A broker that decides where to send incoming tasks across three clouds. I solved it two ways, first with a Markov Decision Process (value iteration) and then with Q-learning, and compared how well each policy does.

## The problem

- There are 3 clouds with capacities 0.5, 0.4 and 0.4.
- Two task types arrive as Poisson processes:
  - Type 1: arrival rate 3.51, service rate 0.90, uses 0.10 of a cloud
  - Type 2: arrival rate 1.17, service rate 0.30, uses 0.20 of a cloud
- When a task arrives, the broker can place it on a cloud as a static or on-demand reservation (each pays a different reward), or reject it.
- Type 2 tasks aren't allowed on cloud 2.
- The state is how many tasks of each type are running on each cloud. Only states that fit within every cloud's capacity are kept.

Since the system runs in continuous time, I used uniformization to turn it into a discrete-time MDP. The discount factor is 0.95.

## Files

| File | What it does |
| --- | --- |
| `MS1_MDP.py` | Milestone 1. Builds the states, actions and transitions, then finds the optimal policy with value iteration. |
| `MS2_Qlearning.py` | Milestone 2. Learns a policy with Q-learning by simulating arrivals and departures, using an epsilon that decays over time. |
| `MS3_Eval.py` | Milestone 3. Runs both policies for 50,000 arrivals and prints a side-by-side summary. |
| `policy_mdp.pkl`, `policy_q.pkl` | Saved policies, so the evaluation doesn't have to retrain each time. |

## Running it

You need Python 3.8 or newer. The only package to install is `matplotlib`, which `MS3_Eval.py` imports.

```
pip install matplotlib
python MS1_MDP.py        # value iteration, prints the policy for each state
python MS2_Qlearning.py  # Q-learning, prints the learned policy
python MS3_Eval.py       # compares both policies
```

`MS3_Eval.py` loads the saved `.pkl` policies if they're there. If they're missing, it recomputes them and saves them.

The summary includes the average reward, acceptance and rejection rates, utilization of each cloud and throughput.
