"""
MSME Credit Pipeline Scheduler — Task 5 Implementation
Algorithm: Priority-Weighted Conflict-First Greedy with Resource Repacking (PWCFG-RR)
"""

import json
import time
import random
import argparse
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional


# ─────────────────────────────────────────────
# SECTION 1: Instance Generator (provided by ScoreMe — do not modify)
# ─────────────────────────────────────────────

def generate_instance(n, K, d=4, conflict_density=0.3, seed=42):
    """
    Generate a random MSME Credit Pipeline Scheduling instance.
    Provided by ScoreMe. Do not modify.

    Args:
        n               : number of tasks
        K               : number of slots
        d               : resource dimensions (fixed = 4)
        conflict_density: probability any two tasks conflict
        seed            : random seed for reproducibility

    Returns:
        dict with keys: tasks, conflicts, resources, capacities, windows, weights, K
    """
    random.seed(seed)

    tasks = [f'T{i}' for i in range(n)]

    conflicts = [
        (i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if random.random() < conflict_density
    ]

    cap = [32, 128, 8, 6.0]   # CPU cores, RAM GB, GPU units, Network Gbps

    resources = [
        [random.uniform(1, cap[dim] // (n // K + 1)) for dim in range(4)]
        for _ in range(n)
    ]

    capacities = [cap[:] for _ in range(K)]

    windows = [
        (lo := random.randint(0, K - 2), random.randint(lo + 1, K - 1))
        for _ in range(n)
    ]

    weights = [random.uniform(1, 10) for _ in range(n)]

    return dict(
        tasks=tasks,
        conflicts=conflicts,
        resources=resources,
        capacities=capacities,
        windows=windows,
        weights=weights,
        K=K
    )


# ─────────────────────────────────────────────
# SECTION 2: Data Class
# ─────────────────────────────────────────────

@dataclass
class Instance:
    """
    Holds all inputs for one scheduling problem instance.
    Maps directly to the dict returned by generate_instance().
    """
    tasks:      List[str]                  # task names e.g. ['T0','T1',...]
    conflicts:  List[Tuple[int, int]]      # pairs of conflicting task indices
    resources:  List[List[float]]          # resources[i][d] = requirement of task i on dim d
    capacities: List[List[float]]          # capacities[s][d] = capacity of slot s on dim d
    windows:    List[Tuple[int, int]]      # windows[i] = (earliest_slot, latest_slot)
    weights:    List[float]                # weights[i] = priority weight of task i
    K:          int                        # total number of slots


# ─────────────────────────────────────────────
# SECTION 3: Penalty Function
# ─────────────────────────────────────────────

def compute_penalty(
    assignment: Dict[str, int],
    inst: Instance,
    lam1: float = 0.5,
    lam2: float = 0.3
) -> float:
    """
    Computes the full penalty P(σ) = P_base + λ1×LI + λ2×SU

    P_base : weighted slot index — tasks in later slots cost more
             P_base = Σ w(ti) × σ(ti)

    LI     : Load Imbalance — penalizes schedules where one slot is
             overloaded while others are idle.
             LI = Σ_s max_d[usage_d(s)/cap_d(s)] − avg of those values

    SU     : SLA Urgency — penalizes tasks assigned close to their deadline
             SU = Σ w(ti) × max(0, σ(ti) − li) / (ui − li + 1)

    Args:
        assignment : dict mapping task_name → slot_index
        inst       : the Instance object
        lam1       : weight for load imbalance term
        lam2       : weight for SLA urgency term

    Returns:
        total penalty as a float
    """
    n = len(inst.tasks)
    K = inst.K

    # Track how much of each resource each slot is using
    slot_usage = [[0.0] * 4 for _ in range(K)]

    p_base = 0.0
    p_su   = 0.0

    for i, task_name in enumerate(inst.tasks):
        s = assignment[task_name]            # which slot this task is in
        lo, hi = inst.windows[i]

        # P_base: later slot = more delay = higher cost
        p_base += inst.weights[i] * s

        # SU: how far into the window was this task scheduled?
        # 0 if assigned at earliest slot, 1 if assigned at latest slot
        delay       = max(0, s - lo)
        window_size = (hi - lo + 1)
        p_su += inst.weights[i] * delay / window_size

        # Accumulate resource usage for this slot
        for d in range(4):
            slot_usage[s][d] += inst.resources[i][d]

    # LI: for each slot, find its most stressed resource dimension
    # i.e., the dimension closest to capacity
    slot_max_util = []
    for s in range(K):
        utilizations = []
        for d in range(4):
            cap = inst.capacities[s][d]
            if cap > 0:
                utilizations.append(slot_usage[s][d] / cap)
            else:
                utilizations.append(0.0)
        slot_max_util.append(max(utilizations))

    avg_util = sum(slot_max_util) / K if K > 0 else 0.0
    p_li = sum(slot_max_util) - avg_util   # sum minus average = measure of spread

    return p_base + lam1 * p_li + lam2 * p_su


# ─────────────────────────────────────────────
# SECTION 4: Core Scheduler — PWCFG-RR
# ─────────────────────────────────────────────

def schedule(inst: Instance) -> dict:
    """
    PWCFG-RR: Priority-Weighted Conflict-First Greedy with Resource Repacking.

    Design decisions:
    1. Sort by urgency = weight / window_size
       → High-priority tasks with tight windows get first pick of slots
       → Prevents low-priority tasks from blocking scarce early slots

    2. For each task, scan valid slots and pick lowest marginal penalty
       → Valid = within SLA window + no conflict + fits in resources
       → Marginal penalty accounts for delay AND SLA urgency

    3. If no valid slot found, attempt one-level repack:
       → Try moving a conflicting neighbor to a different slot
       → Frees up that slot for the blocked task
       → Keeps algorithm polynomial (no full backtracking)

    4. If repack fails → report INFEASIBLE with reason

    Args:
        inst: Instance object with all problem inputs

    Returns:
        dict with keys: assignment, penalty, runtime_ms, feasible, violation_reason
    """
    start_time = time.time()
    n = len(inst.tasks)
    K = inst.K

    # ── Build adjacency set for O(1) conflict lookup ──
    # adj[i] = set of task indices that conflict with task i
    adj: Dict[int, set] = {i: set() for i in range(n)}
    for (i, j) in inst.conflicts:
        adj[i].add(j)
        adj[j].add(i)

    # ── Sort tasks by urgency descending ──
    # urgency = weight / window_size
    # High urgency → scheduled first when more slots are available
    def urgency(i):
        lo, hi = inst.windows[i]
        window_size = (hi - lo + 1)
        return inst.weights[i] / window_size

    task_order = sorted(range(n), key=urgency, reverse=True)

    # ── Track current resource usage per slot ──
    # slot_usage[s][d] = total resource d used in slot s so far
    slot_usage = [[0.0] * 4 for _ in range(K)]

    # ── Track the assignment σ ──
    # sigma[i] = slot index assigned to task i (by task index, not name)
    sigma: Dict[int, int] = {}

    # ─── Helper: check if task i can go into slot s ───────────────────────
    def can_assign(task_idx: int, slot: int) -> bool:
        """
        Returns True if assigning task_idx to slot satisfies all 3 constraints:
        F1: no conflict with any already-assigned neighbor in the same slot
        F2: slot resources don't overflow in any dimension
        F3: slot is within task's SLA window
        """
        lo, hi = inst.windows[task_idx]

        # F3: SLA window check
        if not (lo <= slot <= hi):
            return False

        # F1: conflict check — no neighbor can be in the same slot
        for nb in adj[task_idx]:
            if nb in sigma and sigma[nb] == slot:
                return False

        # F2: resource capacity check — all 4 dimensions must fit
        for d in range(4):
            if slot_usage[slot][d] + inst.resources[task_idx][d] > inst.capacities[slot][d]:
                return False

        return True

    # ─── Helper: assign task i to slot s (update tracking structures) ────
    def do_assign(task_idx: int, slot: int):
        sigma[task_idx] = slot
        for d in range(4):
            slot_usage[slot][d] += inst.resources[task_idx][d]

    # ─── Helper: unassign task i (reverse the tracking) ──────────────────
    def do_unassign(task_idx: int):
        slot = sigma.pop(task_idx)
        for d in range(4):
            slot_usage[slot][d] -= inst.resources[task_idx][d]

    # ─── Helper: marginal penalty of assigning task i to slot s ──────────
    def marginal_penalty(task_idx: int, slot: int) -> float:
        """
        Estimates how much penalty this assignment contributes.
        Used to pick the best slot among valid options.
        Combines delay cost (P_base term) and urgency (SU term).
        """
        lo, hi = inst.windows[task_idx]
        delay       = max(0, slot - lo)
        window_size = (hi - lo + 1)
        su_term  = inst.weights[task_idx] * delay / window_size
        base_term = inst.weights[task_idx] * slot
        return base_term + 0.3 * su_term   # lam2=0.3 mirrors compute_penalty

    # ─────────────────────────────────────────────
    # MAIN SCHEDULING LOOP
    # ─────────────────────────────────────────────
    for task_idx in task_order:

        # Find all slots where this task can validly go
        valid_slots = [s for s in range(K) if can_assign(task_idx, s)]

        if valid_slots:
            # Pick the slot that adds the least marginal penalty
            best_slot = min(valid_slots, key=lambda s: marginal_penalty(task_idx, s))
            do_assign(task_idx, best_slot)

        else:
            # ── REPACK STEP ──────────────────────────────────────────────
            # No valid slot found. Try moving a conflicting neighbor
            # to a different slot to free up space for this task.
            repacked = False

            for nb in list(adj[task_idx]):
                if nb not in sigma:
                    continue  # neighbor not yet assigned, can't move it

                nb_current_slot = sigma[nb]

                # Temporarily remove the neighbor
                do_unassign(nb)

                # Find alternate slots for the neighbor
                nb_alt_slots = [
                    s for s in range(K)
                    if s != nb_current_slot and can_assign(nb, s)
                ]

                if nb_alt_slots:
                    # Check if the freed slot now works for our blocked task
                    if can_assign(task_idx, nb_current_slot):
                        # Move neighbor to best alternate slot
                        best_nb_slot = min(
                            nb_alt_slots,
                            key=lambda s: marginal_penalty(nb, s)
                        )
                        do_assign(nb, best_nb_slot)
                        do_assign(task_idx, nb_current_slot)
                        repacked = True
                        break
                    else:
                        # Freed slot still doesn't work — try another neighbor
                        # Also check if task fits in any of neighbor's alt slots
                        task_valid_after = [
                            s for s in range(K) if can_assign(task_idx, s)
                        ]
                        if task_valid_after:
                            best_nb_slot = min(
                                nb_alt_slots,
                                key=lambda s: marginal_penalty(nb, s)
                            )
                            do_assign(nb, best_nb_slot)
                            best_task_slot = min(
                                task_valid_after,
                                key=lambda s: marginal_penalty(task_idx, s)
                            )
                            do_assign(task_idx, best_task_slot)
                            repacked = True
                            break
                        else:
                            # Revert — this neighbor move didn't help
                            do_assign(nb, nb_current_slot)
                else:
                    # Neighbor has no alternate slot — revert
                    do_assign(nb, nb_current_slot)

            # If repack also failed → infeasible
            if not repacked:
                runtime_ms = int((time.time() - start_time) * 1000)
                return {
                    "assignment":       {},
                    "penalty":          float('inf'),
                    "runtime_ms":       runtime_ms,
                    "feasible":         False,
                    "violation_reason": (
                        f"Task {inst.tasks[task_idx]} (index {task_idx}) "
                        f"could not be assigned to any slot. "
                        f"Checked {K} slots, attempted repack on "
                        f"{len(adj[task_idx])} neighbors — all failed."
                    )
                }

    # ─────────────────────────────────────────────
    # Build final output
    # ─────────────────────────────────────────────
    final_assignment = {inst.tasks[i]: sigma[i] for i in range(n)}
    penalty          = compute_penalty(final_assignment, inst)
    runtime_ms       = int((time.time() - start_time) * 1000)

    return {
        "assignment":       final_assignment,
        "penalty":          round(penalty, 4),
        "runtime_ms":       runtime_ms,
        "feasible":         True,
        "violation_reason": ""
    }


# ─────────────────────────────────────────────
# SECTION 5: Feasibility Verifier
# ─────────────────────────────────────────────

def verify(result: dict, inst: Instance) -> List[str]:
    """
    Independently checks a result assignment against all 3 constraints.
    Used in unit tests and benchmarking to confirm correctness.

    Returns a list of violation strings (empty = all good).
    """
    violations = []
    assignment = result["assignment"]

    if not result["feasible"]:
        return []   # nothing to verify if infeasible was declared

    # Build reverse map: slot → list of task indices in that slot
    slot_to_tasks: Dict[int, List[int]] = {}
    for i, t in enumerate(inst.tasks):
        s = assignment[t]
        slot_to_tasks.setdefault(s, []).append(i)

    # F1: conflict check
    conflict_set = set(map(tuple, [tuple(sorted(e)) for e in inst.conflicts]))
    for s, task_list in slot_to_tasks.items():
        for a in range(len(task_list)):
            for b in range(a + 1, len(task_list)):
                pair = tuple(sorted((task_list[a], task_list[b])))
                if pair in conflict_set:
                    violations.append(
                        f"F1 VIOLATION: Tasks {inst.tasks[pair[0]]} and "
                        f"{inst.tasks[pair[1]]} conflict but both in slot {s}"
                    )

    # F2: resource capacity check
    for s, task_list in slot_to_tasks.items():
        for d in range(4):
            total = sum(inst.resources[i][d] for i in task_list)
            cap   = inst.capacities[s][d]
            if total > cap + 1e-9:   # small epsilon for float errors
                dim_name = ["CPU", "RAM", "GPU", "Network"][d]
                violations.append(
                    f"F2 VIOLATION: Slot {s} exceeds {dim_name} capacity "
                    f"({total:.2f} > {cap:.2f})"
                )

    # F3: SLA window check
    for i, t in enumerate(inst.tasks):
        s = assignment[t]
        lo, hi = inst.windows[i]
        if not (lo <= s <= hi):
            violations.append(
                f"F3 VIOLATION: Task {t} assigned to slot {s} "
                f"but window is [{lo}, {hi}]"
            )

    return violations


# ─────────────────────────────────────────────
# SECTION 6: Unit Tests
# ─────────────────────────────────────────────

def run_unit_tests():
    """
    Runs all unit tests. Prints PASS / FAIL for each.
    Tests cover the 4 required edge cases from the assignment spec.
    """
    passed = 0
    failed = 0

    def test(name, condition, detail=""):
        nonlocal passed, failed
        if condition:
            print(f"  ✅ PASS — {name}")
            passed += 1
        else:
            print(f"  ❌ FAIL — {name}" + (f": {detail}" if detail else ""))
            failed += 1

    print("\n" + "="*55)
    print("  UNIT TESTS — PWCFG-RR Scheduler")
    print("="*55)

    # ── TEST 1: Single task (trivial case, must always work) ──────────────
    print("\n[Test 1] Single task instance")
    raw = generate_instance(n=1, K=3, conflict_density=0.0, seed=0)
    inst = Instance(**raw)
    result = schedule(inst)
    test("Single task is feasible",    result["feasible"])
    test("Assignment has 1 entry",     len(result["assignment"]) == 1)
    test("No constraint violations",   verify(result, inst) == [],
         str(verify(result, inst)))

    # ── TEST 2: All tasks conflict with each other, K too small ───────────
    print("\n[Test 2] All-conflict graph — chromatic number > K")
    # 5 tasks all conflicting with each other need 5 slots minimum
    # With K=2, must be infeasible
    raw = generate_instance(n=5, K=2, conflict_density=1.0, seed=1)
    inst = Instance(**raw)
    result = schedule(inst)
    test("All-conflict with K=2 is infeasible", not result["feasible"])
    test("violation_reason is non-empty",       len(result["violation_reason"]) > 0)

    # ── TEST 3: Zero capacity slots (nothing can be assigned) ─────────────
    print("\n[Test 3] Zero capacity slots")
    raw = generate_instance(n=4, K=3, conflict_density=0.0, seed=2)
    raw["capacities"] = [[0.0, 0.0, 0.0, 0.0]] * 3   # all slots have 0 capacity
    inst = Instance(**raw)
    result = schedule(inst)
    test("Zero capacity is infeasible", not result["feasible"])

    # ── TEST 4: Tight SLA windows ─────────────────────────────────────────
    print("\n[Test 4] Tight SLA windows — every task has window of size 1")
    # Each task must go in exactly one specific slot
    # With 4 tasks, 4 slots, no conflicts → should be feasible
    raw = generate_instance(n=4, K=4, conflict_density=0.0, seed=3)
    # Override: task i must go in slot i exactly
    raw["windows"] = [(i, i) for i in range(4)]
    inst = Instance(**raw)
    result = schedule(inst)
    test("Tight windows, no conflict → feasible", result["feasible"])
    if result["feasible"]:
        correct_slots = all(
            result["assignment"][f"T{i}"] == i for i in range(4)
        )
        test("Each task assigned to its only valid slot", correct_slots)
    violations = verify(result, inst)
    test("No constraint violations", violations == [], str(violations))

    # ── TEST 5: Verify valid assignment passes verifier ───────────────────
    print("\n[Test 5] Constraint verifier on a valid medium instance")
    raw = generate_instance(n=20, K=5, conflict_density=0.3, seed=42)
    inst = Instance(**raw)
    result = schedule(inst)
    if result["feasible"]:
        violations = verify(result, inst)
        test("No F1/F2/F3 violations on medium instance",
             violations == [], str(violations[:2]))
    else:
        test("Medium instance scheduled (or infeasible declared cleanly)",
             result["violation_reason"] != "")

    # ── TEST 6: Toy instance from assignment spec ─────────────────────────
    print("\n[Test 6] Toy instance from assignment (T1–T6)")
    toy = Instance(
        tasks      = ["T1", "T2", "T3", "T4", "T5", "T6"],
        conflicts  = [(0,1),(0,2),(1,3),(2,4),(3,5),(4,5)],
        resources  = [
            [8,  32, 4, 1.5],
            [4,  16, 0, 3.0],
            [2,  8,  0, 2.0],
            [16, 64, 2, 0.5],
            [8,  32, 2, 1.0],
            [4,  16, 0, 1.5]
        ],
        capacities = [[32, 128, 8, 6.0]] * 4,
        windows    = [(0,2),(0,3),(0,3),(1,3),(0,3),(1,3)],
        weights    = [5.0, 4.0, 3.0, 2.0, 3.0, 2.0],
        K          = 4
    )
    result = schedule(toy)
    test("Toy instance is feasible",        result["feasible"])
    test("All 6 tasks assigned",
         len(result["assignment"]) == 6 if result["feasible"] else True)
    violations = verify(result, toy)
    test("No constraint violations on toy", violations == [], str(violations))

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print(f"  Results: {passed} passed, {failed} failed")
    print("="*55 + "\n")
    return failed == 0


# ─────────────────────────────────────────────
# SECTION 7: CLI Entry Point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MSME Credit Pipeline Scheduler (PWCFG-RR)"
    )
    parser.add_argument("--n",       type=int,   default=10,  help="Number of tasks")
    parser.add_argument("--K",       type=int,   default=4,   help="Number of slots")
    parser.add_argument("--density", type=float, default=0.3, help="Conflict density")
    parser.add_argument("--seed",    type=int,   default=42,  help="Random seed")
    parser.add_argument("--input",   type=str,   default=None,help="Path to JSON input file")
    parser.add_argument("--output",  type=str,   default=None,help="Path to write JSON output")
    parser.add_argument("--test",    action="store_true",     help="Run unit tests")
    args = parser.parse_args()

    if args.test:
        success = run_unit_tests()
        return

    # Load from file or generate fresh
    if args.input:
        with open(args.input) as f:
            raw = json.load(f)
        print(f"Loaded instance from {args.input}")
    else:
        raw = generate_instance(
            n=args.n, K=args.K,
            conflict_density=args.density,
            seed=args.seed
        )
        print(f"Generated instance: n={args.n}, K={args.K}, "
              f"density={args.density}, seed={args.seed}")

    inst   = Instance(**raw)
    result = schedule(inst)

    # Print summary
    print(f"\nFeasible   : {result['feasible']}")
    if result["feasible"]:
        print(f"Penalty    : {result['penalty']}")
        print(f"Runtime    : {result['runtime_ms']} ms")
        print(f"Assignment :")
        for task, slot in sorted(result["assignment"].items(),
                                  key=lambda x: int(x[0][1:])):
            lo, hi = inst.windows[inst.tasks.index(task)]
            print(f"  {task} → Slot {slot}  (window [{lo},{hi}])")
        # Verify correctness
        violations = verify(result, inst)
        if violations:
            print("\n⚠️  VIOLATIONS FOUND:")
            for v in violations:
                print(f"  {v}")
        else:
            print("\n✅ All constraints satisfied (F1, F2, F3)")
    else:
        print(f"Reason     : {result['violation_reason']}")

    # Save output
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nOutput written to {args.output}")
    else:
        print("\nFull JSON output:")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()