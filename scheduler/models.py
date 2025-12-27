from django.db import models

class ScheduleResult(models.Model):
    created_at = models.DateTimeField(auto_now_add=True)
    best_makespan = models.FloatField()
    population_size = models.IntegerField()
    generations = models.IntegerField()
    raw_solution = models.JSONField()  # simpan OS, MS, jadwal, dll

    def __str__(self):
        return f"Result {self.id} - makespan {self.best_makespan:.2f}"
