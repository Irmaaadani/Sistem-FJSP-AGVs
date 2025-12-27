# scheduler/urls.py
from django.urls import path
from . import views

app_name = 'scheduler'

urlpatterns = [
    # Home page
    path('', views.home, name='home'),
    
    # API endpoint
    path('api/solve/', views.solve_fjsp_api, name='solve_fjsp_api'),
    
    # Health check
    path('api/health/', views.health_check, name='health'),
]