# scheduler/genetic_algorithm.py
import random
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple


# =========================================================
# DATA STRUCTURE
# =========================================================
@dataclass
class OperationSpec:
    machines: List[int]
    processing_times: List[float]


@dataclass
class JobSpec:
    operations: List[OperationSpec]


# =========================================================
# GENETIC ALGORITHM FOR FJSP-AGVs
# =========================================================
class FJSPAGVGA:
    def __init__(
        self,
        num_machines: int,
        num_agvs: int,
        jobs: List[JobSpec],
        travel_time_matrix: Dict[Tuple[int, int], float],
        population_size: int = 100,
        crossover_prob: float = 0.9,
        mutation_prob: float = 0.15,
        max_generations: int = 500,
        restart_threshold: int = 150,
        tournament_size: int = 3,
        elitism_rate: float = 0.05,
    ):
        self.num_machines = num_machines
        self.num_agvs = num_agvs
        self.jobs = jobs
        self.travel_time_matrix = travel_time_matrix

        self.population_size = population_size
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.max_generations = max_generations
        self.restart_threshold = restart_threshold
        self.tournament_size = tournament_size
        self.elitism_count = max(1, int(elitism_rate * population_size))

        self.num_jobs = len(jobs)
        self.job_operations_count = [len(j.operations) for j in jobs]
        self.total_operations = sum(self.job_operations_count)

    # =========================================================
    # CREATE INITIAL INDIVIDUAL
    # =========================================================
    def _create_random_individual(self):
        os_seq = []
        for j, count in enumerate(self.job_operations_count):
            os_seq.extend([j] * count)
        random.shuffle(os_seq)

        ms_seq = []
        job_op_counter = [0] * self.num_jobs
        for job_id in os_seq:
            op_idx = job_op_counter[job_id]
            job_op_counter[job_id] += 1
            op = self.jobs[job_id].operations[op_idx]
            ms_seq.append(random.choice(op.machines))

        makespan, schedule, agv_schedule = self._decode(os_seq, ms_seq)

        return {
            "os": os_seq,
            "ms": ms_seq,
            "makespan": makespan,
            "schedule": schedule,
            "agv_schedule": agv_schedule,
        }

    # =========================================================
    # DECODING (CORE – JOURNAL COMPLIANT)
    # =========================================================
    def _decode(self, os_seq: List[int], ms_seq: List[int]):
        job_ready = [0.0] * self.num_jobs
        machine_ready = [0.0] * (self.num_machines + 1)

        agv_ready = [0.0] * self.num_agvs
        agv_location = [0] * self.num_agvs  # 0 = LU

        job_last_machine = [0] * self.num_jobs
        job_next_op_idx = [0] * self.num_jobs

        schedule = []
        agv_schedule = []

        for gene_idx, job_id in enumerate(os_seq):
            op_idx = job_next_op_idx[job_id]
            job_next_op_idx[job_id] += 1
            op = self.jobs[job_id].operations[op_idx]

            chosen_machine = ms_seq[gene_idx]
            if chosen_machine not in op.machines:
                chosen_machine = random.choice(op.machines)

            proc_time = op.processing_times[
                op.machines.index(chosen_machine)
            ]

            from_loc = job_last_machine[job_id]
            to_loc = chosen_machine

            # ==============================
            # AGV SELECTION (MIN FINISH TIME)
            # ==============================
            best_agv = None
            best_finish = float("inf")
            best_start = 0.0

            for agv_id in range(self.num_agvs):
                t1 = self.travel_time_matrix[(agv_location[agv_id], from_loc)]
                t2 = self.travel_time_matrix[(from_loc, to_loc)]

                start = max(job_ready[job_id], agv_ready[agv_id])
                finish = start + t1 + t2

                if finish < best_finish:
                    best_finish = finish
                    best_agv = agv_id
                    best_start = start

            # update AGV
            agv_ready[best_agv] = best_finish
            agv_location[best_agv] = to_loc

            agv_schedule.append({
                "agv": best_agv,
                "job": job_id,
                "from_machine": from_loc,
                "to_machine": to_loc,
                "start": best_start,
                "end": best_finish,
            })

            # ==============================
            # MACHINE PROCESSING
            # ==============================
            start_time = max(best_finish, machine_ready[chosen_machine])
            end_time = start_time + proc_time

            schedule.append({
                "job": job_id,
                "operation": op_idx,
                "machine": chosen_machine,
                "start": start_time,
                "end": end_time,
            })

            job_ready[job_id] = end_time
            machine_ready[chosen_machine] = end_time
            job_last_machine[job_id] = chosen_machine

        makespan = max(
            max(job_ready),
            max(machine_ready),
            max(agv_ready)
        )

        return makespan, schedule, agv_schedule

    # =========================================================
    # GA OPERATORS
    # =========================================================
    def _tournament_select(self, population):
        return min(
            random.sample(population, self.tournament_size),
            key=lambda x: x["makespan"]
        )

    def _pox_crossover_os(self, p1, p2):
        jobs = list(range(self.num_jobs))
        random.shuffle(jobs)
        subset = set(jobs[: max(1, self.num_jobs // 2)])

        def build(a, b):
            child = [None] * len(a)
            for i, j in enumerate(a):
                if j in subset:
                    child[i] = j
            idx = 0
            for j in b:
                if j not in subset:
                    while child[idx] is not None:
                        idx += 1
                    child[idx] = j
            return child

        return build(p1, p2), build(p2, p1)

    def _crossover_ms(self, m1, m2, os_seq):
        c1, c2 = [], []
        job_op1 = [0] * self.num_jobs
        job_op2 = [0] * self.num_jobs

        for i, job in enumerate(os_seq):
            op1 = self.jobs[job].operations[job_op1[job]]
            op2 = self.jobs[job].operations[job_op2[job]]
            job_op1[job] += 1
            job_op2[job] += 1

            g1 = m1[i] if random.random() < 0.5 else m2[i]
            g2 = m2[i] if random.random() < 0.5 else m1[i]

            c1.append(g1 if g1 in op1.machines else random.choice(op1.machines))
            c2.append(g2 if g2 in op2.machines else random.choice(op2.machines))

        return c1, c2

    def _mutation_os(self, os_seq):
        if len(os_seq) < 2:
            return os_seq
        i, j = sorted(random.sample(range(len(os_seq)), 2))
        gene = os_seq.pop(j)
        os_seq.insert(i, gene)
        return os_seq

    def _mutation_ms(self, ms_seq, os_seq):
        ms_seq = ms_seq[:]
        job_op = [0] * self.num_jobs
        for i, job in enumerate(os_seq):
            if random.random() < self.mutation_prob:
                op = self.jobs[job].operations[job_op[job]]
                ms_seq[i] = random.choice(op.machines)
            job_op[job] += 1
        return ms_seq

    # =========================================================
    # MAIN LOOP
    # =========================================================
    def run(self) -> Dict[str, Any]:
        population = [self._create_random_individual() for _ in range(self.population_size)]
        best_ever = min(population, key=lambda x: x["makespan"])
        no_improve = 0
        history = []

        for gen in range(1, self.max_generations + 1):
            new_pop = sorted(population, key=lambda x: x["makespan"])[:self.elitism_count]

            while len(new_pop) < self.population_size:
                p1 = self._tournament_select(population)
                p2 = self._tournament_select(population)

                if random.random() < self.crossover_prob:
                    os1, os2 = self._pox_crossover_os(p1["os"][:], p2["os"][:])
                    ms1, ms2 = self._crossover_ms(p1["ms"], p2["ms"], os1)
                else:
                    os1, os2 = p1["os"][:], p2["os"][:]
                    ms1, ms2 = p1["ms"][:], p2["ms"][:]

                if random.random() < self.mutation_prob:
                    os1 = self._mutation_os(os1)
                if random.random() < self.mutation_prob:
                    os2 = self._mutation_os(os2)

                ms1 = self._mutation_ms(ms1, os1)
                ms2 = self._mutation_ms(ms2, os2)

                for os_seq, ms_seq in [(os1, ms1), (os2, ms2)]:
                    m, s, a = self._decode(os_seq, ms_seq)
                    new_pop.append({
                        "os": os_seq,
                        "ms": ms_seq,
                        "makespan": m,
                        "schedule": s,
                        "agv_schedule": a,
                    })
                    if len(new_pop) >= self.population_size:
                        break

            population = new_pop
            best = min(population, key=lambda x: x["makespan"])

            if best["makespan"] < best_ever["makespan"]:
                best_ever = best.copy()
                no_improve = 0
            else:
                no_improve += 1

            history.append({
                "generation": gen,
                "best_makespan": best["makespan"],
                "avg_makespan": sum(p["makespan"] for p in population) / len(population),
                "best_ever_makespan": best_ever["makespan"],
            })

            if no_improve >= self.restart_threshold:
                population = population[: self.population_size // 2] + \
                    [self._create_random_individual()
                     for _ in range(self.population_size // 2)]
                no_improve = 0

        return {
            "generations": self.max_generations,
            "makespan": best_ever["makespan"],
            "os": best_ever["os"],
            "ms": best_ever["ms"],
            "schedule": best_ever["schedule"],
            "agv_schedule": best_ever["agv_schedule"],
            "history": history,
        }
