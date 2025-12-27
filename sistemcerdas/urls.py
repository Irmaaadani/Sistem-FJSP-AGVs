from django.contrib import admin
from django.urls import path, include
from django.shortcuts import redirect

urlpatterns = [
    path("admin/", admin.site.urls),

    # langsung lempar ke /scheduler/
    path("", lambda request: redirect("/scheduler/")),

    path("scheduler/", include("scheduler.urls")),
]
