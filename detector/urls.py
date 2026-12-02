"""URL routes for the detector app.

Django 5.x style: ``path()`` with typed converters instead of the removed
``url()`` helper.
"""

from django.urls import path

from . import views

app_name = "detector"

urlpatterns = [
    path("", views.index, name="index"),
    path("result/<int:pk>/", views.result, name="result"),
    path("history/", views.history, name="history"),
]
