"""
ppo_agent.py

Step 7c: the PPO agent of Dranowski, Kabkov & Tubbenhauer (arXiv:2603.07955,
github.com/dtubbenhauer/unknotter, public domain), run on the hard unknots
of Applebaum et al. as the unknot baseline.

The environment is a copy of theirs. An action is a pair (mode, parameter),
with the mode one of spherogram's simplify("basic"),
simplify("level", type_III_limit=k), simplify("pickup", type_III_limit=k)
or backtrack(k) followed by up to 2 random R3 moves, and k the parameter (at
least 1). A blocked mode passes to the next one; the blocks are lifted when
a step removes a crossing or takes a backtrack. Their two notebooks block
differently (--env):
  hard_unknot  a mode that removes none is blocked (hard_unknot.ipynb, which
               reports the 94.6 % on the 385 very hard unknots); the default
  uncrossing   only a mode that adds crossings is blocked (notebooks/
               uncrossing.ipynb, in which the released model was trained
               from 152 048 to 160 000 steps). There the deterministic
               policy repeats simplify("basic") for good: on the first 20
               very hard unknots it took basic in 98.6 % of the steps and
               solved none.
The observation is 6 numbers: crossings, components, the step count, whether
simplify("basic") would remove a crossing, whether the last step removed
one, and 1. The parameter runs 0..8 (cap_max = 8), which is what their
released model has: MultiDiscrete([4, 9]), the paper's 36 macro-actions.

An episode is at most --T macro steps (500, as in their evaluation) with the
model's deterministic policy. It is solved when the diagram reaches 0
crossings. Each episode reseeds Python's and numpy's random from
--base-seed + 100000 * repeat + row, the seeds of their evaluation. That
doesn't make it repeatable: spherogram's moves aren't reproducible from one
run to the next (CLAUDE.md, "Known pitfalls"), and two episodes with one
seed can part after a backtrack. So the repeats are independent episodes,
as their 10 runs are. The model is notebooks/data/best_model.zip of their repo;
its pickled learning-rate and clip schedules (Python 3.12 lambdas) crash
Python 3.13, so they are replaced by constants, which inference doesn't use.

It needs its own venv, with torch, stable-baselines3 and gymnasium, and no
module of ours:
    .venv-rl/Scripts/python -B ppo_agent.py --self-test
    .venv-rl/Scripts/python -B ppo_agent.py --run --shard 0/3 --time-limit 420
One line per (diagram, repeat) in data/unknots/ppo/; unknots.py --summary
checks them in the main venv and compares them with our methods.
"""

from __future__ import annotations
import argparse
import csv
import glob
import json
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from spherogram import Link

MODEL = "../Contexto/Repositorios/unknotter/notebooks/data/best_model.zip"
DATA = "datasets/gdm_unknotting/very_hard_unknots.csv"
MODES = ("basic", "level", "pickup", "backtrack")
INCOMPLETE = 3


# --------------------------------------------------------------------------
# their environment (hard_unknot.ipynb), with cap_max = 8
# --------------------------------------------------------------------------

def crossings(link: Link) -> int:
    return len(link.crossings)


def riii_shuffle_only_link(link: Link, k: int, tries_per_move: int = 20):
    """Up to k random type III moves, without any R1 or R2 (theirs)."""
    from spherogram.links import simplify as _simp
    list_fn = getattr(_simp, "possible_type_III_moves", None)
    apply_fn = getattr(_simp, "reidemeister_III", None)
    if list_fn is None or apply_fn is None:
        return link, 0
    L, done = link, 0
    for _ in range(k):
        moves = list_fn(L)
        if not moves:
            break
        tries = min(tries_per_move, len(moves))
        c0 = crossings(L)
        success = False
        for tri in random.sample(moves, tries):
            apply_fn(L, tri)
            if crossings(L) == c0:
                success = True
                break
        if not success:
            break
        done += 1
    return L, done


@dataclass
class EnvCfg:
    max_steps: int = 500
    step_penalty: float = 0.05
    reward_finish: float = 10.0
    allow_backtrack: bool = True
    cap_max: int = 8
    mode_rewards: tuple = (3.0, 2.0, 1.0, 0.0)
    block: str = "hard_unknot"          # or "uncrossing"


class SphKnotEnv(gym.Env):
    """Theirs, started from one given PD code instead of a random line."""

    def __init__(self, pd, cfg: EnvCfg):
        super().__init__()
        self.cfg, self.pd = cfg, [list(x) for x in pd]
        self.num_actions = 4 if cfg.allow_backtrack else 3
        self.action_space = spaces.MultiDiscrete(np.array([self.num_actions, cfg.cap_max + 1], dtype=np.int64))
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
        self.L: Optional[Link] = None
        self._steps, self._last_drop = 0, 0
        self._blocked = [False] * 4

    def _reset_blocks(self):
        self._blocked = [False] * 4

    def _map_blocked_mode(self, mode: int) -> int:
        m = mode % self.num_actions
        for _ in range(self.num_actions):
            if not self._blocked[m]:
                return m
            m = (m + 1) % self.num_actions
        return min(3, self.num_actions - 1)

    def _obs(self):
        c = crossings(self.L)
        try:
            comps = len(self.L.link_components)
        except Exception:
            comps = 1
        tmp = Link(self.L.PD_code())
        reduced = tmp.simplify(mode="basic")
        can_reduce = 1.0 if (reduced and crossings(tmp) < c) else 0.0
        recent = 1.0 if self._last_drop > 0 else 0.0
        return np.array([c, comps, self._steps, can_reduce, recent, 1.0], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._steps, self._last_drop = 0, 0
        self._reset_blocks()
        self.L = Link(self.pd)
        return self._obs(), {"crossings": crossings(self.L)}

    def step(self, action):
        self._steps += 1
        mode_req, cap = int(action[0]), int(action[1])
        cap = max(0, min(cap, self.cfg.cap_max))
        mode = self._map_blocked_mode(mode_req)
        c_before = crossings(self.L)
        steps = cap if cap > 0 else 1
        if mode == 0:
            self.L.simplify(mode="basic")
        elif mode == 1:
            self.L.simplify(mode="level", type_III_limit=steps)
        elif mode == 2:
            self.L.simplify(mode="pickup", type_III_limit=steps)
        elif mode == 3 and self.num_actions == 4:
            self.L.backtrack(steps=steps, prob_type_1=0.35, prob_type_2=0.65)
            self.L, _ = riii_shuffle_only_link(self.L, min(steps, 2))
        c_after = crossings(self.L)
        delta = c_before - c_after
        self._last_drop = max(delta, 0)
        reward = self.cfg.mode_rewards[mode] - self.cfg.step_penalty
        done = False
        if c_after == 0:
            reward += self.cfg.reward_finish
            done = True
        if self._steps >= self.cfg.max_steps:
            done = True
        if delta > 0 or mode == 3:
            self._reset_blocks()
        elif self.cfg.block == "hard_unknot" or delta < 0:
            self._blocked[mode] = True
        info = {"crossings": c_after, "delta": delta, "mode_requested": mode_req, "mode_effective": mode, "cap": cap}
        return self._obs(), reward, done, False, info


# --------------------------------------------------------------------------
# episodes
# --------------------------------------------------------------------------

def load_model(path: str):
    from stable_baselines3 import PPO
    const = lambda _: 0.0
    return PPO.load(path, device="cpu", custom_objects={"learning_rate": 0.0, "lr_schedule": const,
                                                        "clip_range": const})


def episode(model, pd, T: int, seed: int, block: str = "hard_unknot") -> dict:
    """One episode from pd: solved, the fewest crossings and the PD there,
    the macro steps taken, and the effective modes."""
    random.seed(seed)
    np.random.seed(seed)
    env = SphKnotEnv(pd, EnvCfg(max_steps=T, block=block))
    obs, info = env.reset(seed=seed)
    start = info["crossings"]
    best, best_pd, trace, modes = start, [list(x) for x in pd], [], Counter()
    t = time.time()
    for _ in range(T):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(action)
        trace.append((int(action[0]), int(action[1]), info["mode_effective"], info["crossings"]))
        modes[MODES[info["mode_effective"]]] += 1
        if info["crossings"] < best:
            best, best_pd = info["crossings"], [list(x) for x in env.L.PD_code()]
        if done:
            break
    return {"start": start, "solved": best == 0, "min_crossings": best, "best_pd": best_pd if best else [],
            "end": crossings(env.L), "steps": len(trace), "modes": dict(modes),
            "seconds": round(time.time() - t, 2), "trace": trace}


def read_rows(path: str) -> list:
    stem = os.path.splitext(os.path.basename(path))[0]
    with open(path, encoding="utf-8", newline="") as f:
        return [(f"unknots/{stem}/{i}", i, json.loads(r["pd_code"])) for i, r in enumerate(csv.DictReader(f))]


def out_path(args, stem: str) -> str:
    k, n = args.shard.split("/")
    return os.path.join(args.out, f"ppo_{stem}_{args.env}_T{args.T}_shard{k}of{n}.jsonl")


def run(args) -> int:
    t0 = time.time()
    stem = os.path.splitext(os.path.basename(args.data))[0]
    rows = read_rows(args.data)
    if args.limit:
        rows = rows[: args.limit]
    k, n = (int(v) for v in args.shard.split("/"))
    jobs = [(r, x) for r in range(args.repeats) for x in rows]
    mine = [j for i, j in enumerate(jobs) if i % n == k]
    done = set()                                    # over every shard file, so the shards can change
    for path in glob.glob(os.path.join(args.out, f"ppo_{stem}_{args.env}_T{args.T}_shard*.jsonl")):
        with open(path, encoding="utf-8") as f:
            done |= {(e["id"], e["repeat"]) for e in map(json.loads, f)}
    todo = [(r, x) for r, x in mine if (x[0], r) not in done]
    print(f"shard {k}/{n}: {len(mine)} episodes of {len(jobs)}, {len(mine) - len(todo)} done before, "
          f"{len(todo)} to go")
    model = load_model(args.model)
    os.makedirs(args.out, exist_ok=True)
    ran, solved = 0, 0
    with open(out_path(args, stem), "a", encoding="utf-8") as f:
        for r, (pid, row, pd) in todo:
            if time.time() - t0 > args.time_limit:
                break
            seed = args.base_seed + 100000 * r + row
            e = episode(model, pd, args.T, seed, args.env)
            e.pop("trace")
            f.write(json.dumps({"id": pid, "row": row, "repeat": r, "seed": seed, "T": args.T, "env": args.env,
                                **e}) + "\n")
            f.flush()
            ran += 1
            solved += e["solved"]
    left = len(todo) - ran
    print(f"  ran {ran} episodes, {solved} solved, {time.time() - t0:.0f}s"
          + (f", {left} left: run it again" if left else ""))
    return INCOMPLETE if left else 0


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------

# a tangled unknot of 9 crossings (untangle.tangle of a kink, 8 steps; unknots.py's self-test)
TANGLED = [[3, 8, 4, 18], [2, 4, 9, 2], [6, 3, 7, 16], [10, 6, 5, 14], [9, 8, 10, 1], [5, 12, 11, 11],
           [12, 13, 13, 14], [17, 15, 18, 1], [7, 15, 17, 16]]
# row 34 of very_hard_unknots.csv (Applebaum et al., CC-BY 4.0), 17 crossings
HARD17 = [[1, 11, 2, 10], [2, 27, 3, 28], [3, 31, 4, 30], [31, 5, 32, 4], [5, 25, 6, 24], [23, 7, 24, 6],
          [32, 7, 33, 8], [8, 13, 9, 14], [9, 19, 10, 18], [11, 20, 12, 21], [12, 34, 13, 33],
          [17, 14, 18, 15], [15, 28, 16, 29], [29, 16, 30, 17], [19, 34, 20, 1], [21, 26, 22, 27],
          [25, 22, 26, 23]]


def self_test(args) -> int:
    t0 = time.time()
    bad = []

    def expect(ok, what):
        print(("  ok    " if ok else "  FAIL  ") + what)
        if not ok:
            bad.append(what)

    model = load_model(args.model)
    expect(list(model.action_space.nvec) == [4, 9] and model.observation_space.shape == (6,),
           "the model acts on MultiDiscrete([4, 9]) and observes 6 numbers")
    env = SphKnotEnv(HARD17, EnvCfg())
    expect(env.action_space == model.action_space, "our copy of the environment has the model's action space")
    obs, _ = env.reset()
    expect(obs.tolist() == [17, 1, 0, 0, 0, 1], f"the first observation of the 17-crossing hard unknot ({obs.tolist()})")
    e = episode(model, TANGLED, 50, 1)
    expect(e["solved"] and e["best_pd"] == [] and e["start"] == 9,
           f"a tangled unknot of 9 crossings is solved, in {e['steps']} macro steps")
    a = episode(model, HARD17, 40, 7)
    obs = np.array([17, 1, 3, 0, 0, 1], dtype=np.float32)
    expect(len({tuple(model.predict(obs, deterministic=True)[0]) for _ in range(20)}) == 1,
           "the policy is deterministic: one action per observation")
    expect(a["steps"] == 40 and len(a["best_pd"]) == a["min_crossings"] and a["min_crossings"] <= 17,
           f"40 steps on the hard unknot keep the PD with the fewest crossings reached ({a['min_crossings']})")
    # the blocking: in hard_unknot's environment a mode that removes nothing is blocked and passes
    # to the next one; in uncrossing's only one that adds crossings is
    env = SphKnotEnv(HARD17, EnvCfg(block="hard_unknot"))
    env.reset()
    _, _, _, _, info = env.step(np.array([0, 0]))
    blocked = list(env._blocked)
    _, _, _, _, info2 = env.step(np.array([0, 0]))
    expect(info["delta"] == 0 and blocked[0] and info2["mode_effective"] == 1,
           "hard_unknot: basic removes nothing from it, is blocked, and the next request for it runs level")
    env = SphKnotEnv(HARD17, EnvCfg(block="uncrossing"))
    env.reset()
    env.step(np.array([0, 0]))
    _, _, _, _, info2 = env.step(np.array([0, 0]))
    expect(not any(env._blocked) and info2["mode_effective"] == 0, "uncrossing: basic removing nothing stays open")
    env._blocked = [True, True, False, False]
    _, _, _, _, info3 = env.step(np.array([0, 1]))
    expect(info3["mode_effective"] == 2, "a blocked mode passes to the next open one")
    print(f"\n{len(bad)} failed, {time.time() - t0:.0f}s" if bad else f"\nall passed, {time.time() - t0:.0f}s")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--run", action="store_true", help="the episodes of one --shard")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--data", default=DATA, help="a CSV file with a pd_code column")
    ap.add_argument("--out", default="data/unknots/ppo")
    ap.add_argument("--T", type=int, default=500, help="macro steps per episode")
    ap.add_argument("--env", choices=("hard_unknot", "uncrossing"), default="hard_unknot",
                    help="which of their notebooks blocks modes the way the episodes do")
    ap.add_argument("--repeats", type=int, default=3, help="episodes per diagram, with different seeds")
    ap.add_argument("--base-seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0, help="only the first rows (0: all)")
    ap.add_argument("--shard", default="0/1", metavar="K/N")
    ap.add_argument("--time-limit", type=float, default=540, help="seconds per --run, then exit 3")
    args = ap.parse_args()
    if args.self_test:
        return self_test(args)
    if args.run:
        return run(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
