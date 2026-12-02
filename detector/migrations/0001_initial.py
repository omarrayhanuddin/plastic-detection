# Generated for the initial PlasticVision schema.

from django.db import migrations, models


class Migration(migrations.Migration):
    initial = True

    dependencies = []

    operations = [
        migrations.CreateModel(
            name="DetectionHistory",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True,
                        primary_key=True,
                        serialize=False,
                        verbose_name="ID",
                    ),
                ),
                ("original_image", models.ImageField(upload_to="uploads/")),
                (
                    "result_image",
                    models.ImageField(blank=True, null=True, upload_to="results/"),
                ),
                ("detections_json", models.TextField(blank=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
            ],
            options={
                "verbose_name": "Detection history entry",
                "verbose_name_plural": "Detection history",
                "ordering": ["-created_at"],
            },
        ),
    ]
