from django.contrib import admin

from .models import RuntimeTarget, TestCase, TestGroup, TestMetadata, TestSession, TestRun, TestRunBatch, Metric, Measurement


@admin.register(TestCase)
class TestCaseAdmin(admin.ModelAdmin):
    list_display = ('id', 'module', 'name', 'parameters')
    search_fields = ('module', 'name', 'parameters')


@admin.register(TestSession)
class TestSessionAdmin(admin.ModelAdmin):
    list_display = ('id', 'timestamp', 'owner', 'git_commit', 'git_branch', 'git_base_commit', 'workflow_url', 'num_passed', 'num_skipped', 'num_failed', 'num_total')
    readonly_fields = ('timestamp', 'num_passed', 'num_skipped', 'num_failed', 'num_total')
    list_filter = ('git_branch', 'owner')
    search_fields = ('git_commit', 'git_branch', 'git_base_commit', 'owner')


@admin.register(TestRunBatch)
class TestRunBatchAdmin(admin.ModelAdmin):
    list_display = ('id', 'test_session', 'name', 'created_at', 'processed')
    list_filter = ('processed', 'test_session')
    search_fields = ('name', 'test_session__git_commit')
    readonly_fields = ('created_at',)


@admin.register(TestRun)
class TestRunAdmin(admin.ModelAdmin):
    list_display = ('id', 'test_case', 'test_run_batch', 'outcome', 'failure_type')
    list_filter = ('outcome', 'failure_type')
    search_fields = ('test_case__module', 'test_case__name', 'test_case__parameters')


@admin.register(Metric)
class MetricAdmin(admin.ModelAdmin):
    list_display = ('name', 'unit', 'priority', 'description')
    list_editable = ('priority',)
    ordering = ('priority', 'name')
    search_fields = ('name', 'description')


@admin.register(Measurement)
class MeasurementAdmin(admin.ModelAdmin):
    list_display = ('id', 'metric', 'test_run', 'value')
    list_filter = ('metric',)
    search_fields = ('metric__name', 'test_run__test_case__name')


class TestGroupTestCaseInline(admin.TabularInline):
    model = TestGroup.test_cases.through
    autocomplete_fields = ('testcase',)
    extra = 1
    verbose_name = 'Test case'
    verbose_name_plural = 'Test cases'

    def formfield_for_foreignkey(self, db_field, request, **kwargs):
        formfield = super().formfield_for_foreignkey(db_field, request, **kwargs)
        if db_field.name == 'testcase':
            formfield.widget.attrs.update({
                'style': 'width: 1000px;',
                'data-dropdown-auto-width': 'true',
            })
        return formfield


@admin.register(TestGroup)
class TestGroupAdmin(admin.ModelAdmin):
    inlines = (TestGroupTestCaseInline,)
    list_display = ('id', 'name')
    search_fields = ('name',)
    exclude = ('test_cases',)


@admin.register(TestMetadata)
class TestMetadataAdmin(admin.ModelAdmin):
    list_display = ('id', 'compiler_input', 'runtime', 'runtime_target', 'runtime_hw_type')
    search_fields = ('compiler_input', 'runtime', 'runtime_target')


@admin.register(RuntimeTarget)
class RuntimeTargetAdmin(admin.ModelAdmin):
    list_display = ('id', 'name', 'hw_type', 'inference_frequency', 'cache_size', 'memory_bandwidth')
    list_filter = ('hw_type',)
    search_fields = ('name', 'hw_type')
