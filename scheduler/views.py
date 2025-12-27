from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import json
import traceback

from .genetic_algorithm import FJSPAGVGA, JobSpec, OperationSpec


# ============================================================
# TRAVEL TIME MATRIX (TABLE 2 – JOURNAL)
# LU = 0, Machines = 1..5
# ============================================================
TRAVEL_TIME_MATRIX = {
    (0, 0): 0, (0, 1): 1, (0, 2): 2, (0, 3): 2, (0, 4): 1, (0, 5): 3,
    (1, 0): 1, (1, 1): 0, (1, 2): 3, (1, 3): 2, (1, 4): 1, (1, 5): 2,
    (2, 0): 1, (2, 1): 2, (2, 2): 0, (2, 3): 4, (2, 4): 2, (2, 5): 1,
    (3, 0): 1, (3, 1): 3, (3, 2): 1, (3, 3): 0, (3, 4): 1, (3, 5): 2,
    (4, 0): 1, (4, 1): 2, (4, 2): 1, (4, 3): 2, (4, 4): 0, (4, 5): 3,
    (5, 0): 1, (5, 1): 1, (5, 2): 1, (5, 3): 3, (5, 4): 1, (5, 5): 0,
}


def home(request):
    return render(request, "scheduler/home.html")


@csrf_exempt
def solve_fjsp_api(request):
    if request.method != "POST":
        return JsonResponse(
            {"success": False, "error": "Only POST method allowed"},
            status=405
        )

    try:
        data = json.loads(request.body)

        # -----------------------------
        # Basic parameters (JOURNAL)
        # -----------------------------
        num_machines = int(data.get("num_machines", 5))
        num_agvs = int(data.get("num_agvs", 3))

        # -----------------------------
        # Parse jobs & operations
        # -----------------------------
        jobs = []
        for job_data in data.get("jobs", []):
            operations = []
            for op_data in job_data.get("operations", []):
                operations.append(
                    OperationSpec(
                        machines=op_data["machines"],
                        processing_times=op_data["processing_times"]
                    )
                )
            jobs.append(JobSpec(operations=operations))

        if not jobs:
            return JsonResponse(
                {"success": False, "error": "Job list is empty"},
                status=400
            )

        # -----------------------------
        # GA parameters (JOURNAL)
        # -----------------------------
        params = data.get("parameters", {})

        ga = FJSPAGVGA(
            num_machines=num_machines,
            num_agvs=num_agvs,
            jobs=jobs,
            travel_time_matrix=TRAVEL_TIME_MATRIX,
            population_size=params.get("population_size", 100),
            crossover_prob=params.get("crossover_prob", 0.9),
            mutation_prob=params.get("mutation_prob", 0.15),
            max_generations=params.get("max_generations", 500),
            restart_threshold=params.get("restart_threshold", 150),
        )

        # -----------------------------
        # Run GA
        # -----------------------------
        result = ga.run()

        # -----------------------------
        # FORMAT OUTPUT (DISPLAY ONLY)
        # -----------------------------

        # Schedule: Job & Operation mulai dari 1
        schedule = [
            {
                "job": s["job"] + 1,
                "operation": s["operation"] + 1,
                "machine": s["machine"],
                "start": s["start"],
                "end": s["end"],
            }
            for s in result["schedule"]
        ]

        # AGV Schedule: AGV & Job mulai dari 1
        agv_schedule = [
            {
                "agv": a["agv"] + 1,
                "job": a["job"] + 1,
                "from_machine": a["from_machine"],
                "to_machine": a["to_machine"],
                "start": a["start"],
                "end": a["end"],
            }
            for a in result["agv_schedule"]
        ]

        # ✅ FIX UTAMA: Operation Sequence DISPLAY
        # OS ditampilkan sesuai urutan operasi di schedule
        operation_sequence = [
            s["operation"] + 1 for s in result["schedule"]
        ]

        return JsonResponse({
            "success": True,
            "result": {
                "makespan": float(result["makespan"]),

                # ✅ OS BENAR (1,2,...)
                "os": operation_sequence,

                "ms": result["ms"],
                "schedule": schedule,
                "agv_schedule": agv_schedule,
                "convergence_history": result.get("history", [])
            }
        })

    except json.JSONDecodeError as e:
        return JsonResponse(
            {"success": False, "error": f"Invalid JSON: {str(e)}"},
            status=400
        )

    except Exception as e:
        traceback.print_exc()
        return JsonResponse(
            {"success": False, "error": str(e)},
            status=500
        )


def health_check(request):
    return JsonResponse({
        "status": "ok",
        "message": "FJSP-AGVs Scheduler is running"
    })
