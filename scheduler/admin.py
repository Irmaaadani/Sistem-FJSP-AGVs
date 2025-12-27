from django.contrib import admin
from .models import ScheduleResult

@admin.register(ScheduleResult)
class ScheduleResultAdmin(admin.ModelAdmin):
    list_display = ("id", "best_makespan", "population_size", "generations", "created_at")
