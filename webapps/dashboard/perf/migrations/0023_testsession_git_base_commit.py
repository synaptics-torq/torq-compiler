from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('perf', '0022_testsession_outcome_counts'),
    ]

    operations = [
        migrations.AddField(
            model_name='testsession',
            name='git_base_commit',
            field=models.TextField(blank=True, null=True),
        ),
    ]
