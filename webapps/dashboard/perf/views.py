from django.shortcuts import render, get_object_or_404, redirect
from django.http import JsonResponse, FileResponse, Http404, HttpResponse
from django.db.models import Q
from django.core.paginator import Paginator

from .models import TestSession, TestRun, Metric

from . import forms
from . import queries

import os
import io
import json
import zipfile

DEFAULT_RESULTS_METRIC = "total_duration"
DEFAULT_TEST_NAME_FILTER = "full_model"
DEFAULT_RESULTS_SORT = "-change_percent"


def _get_default_results_metric():
    return Metric.objects.order_by("priority", "name").first()


def _latest_main_baseline_id(session):
    latest = queries.test_session_comparison.get_latest_main_session(session)
    return latest.id if latest is not None else None


def _baseline_selection_reason(session, baseline_session, default_baseline_session):
    """
    Why the baseline session was chosen. Compares it with the default baseline rather than looking
    at the URL: the dashboard's own links pass the default baseline in `baseline_session` too.
    """

    if baseline_session is None:
        return None
    if baseline_session != default_baseline_session:
        return 'Manually selected'
    if session.git_base_commit and baseline_session.git_commit == session.git_base_commit:
        return 'Base commit'
    if session.git_base_commit:
        return 'Fallback: no main session for the base commit, newest main before this session'
    return 'Newest main before this session'


def _sort_control(sort_by, column, label):
    if sort_by == column:
        return {
            "indicator": "↑",
            "next_sort": f"-{column}",
            "aria_label": f"Sort {label} descending",
            "button_class": "btn btn-primary btn-sm py-0 px-1 fw-semibold",
            "title": f"Sort {label} descending",
        }
    if sort_by == f"-{column}":
        return {
            "indicator": "↓",
            "next_sort": column,
            "aria_label": f"Sort {label} ascending",
            "button_class": "btn btn-primary btn-sm py-0 px-1 fw-semibold",
            "title": f"Sort {label} ascending",
        }
    return {
        "indicator": "↕",
        "next_sort": column,
        "aria_label": f"Sort {label} ascending",
        "button_class": "btn btn-outline-secondary btn-sm py-0 px-1",
        "title": f"Sort {label} ascending",
    }


def health(request):
    """Health check endpoint for Docker."""

    return JsonResponse({'status': 'healthy'}, status=200)


def home(request):
    """Home page showing recent performance sessions and test cases."""

    # Get the last session all the version branches
    head_or_versions = (Q(git_branch__startswith='refs/heads/v') | Q(git_branch='refs/heads/main')) & Q(test_plan='torq')
    version_branch_sessions = queries.test_session_statistics.get_latest_sessions_stats(head_or_versions)
        
    # Get the latest session for each of the 10 most recent PR branches    
    pull_or_local = Q(git_branch__startswith='refs/pull') | Q(git_branch__isnull=True)
    pr_branch_sessions = queries.test_session_statistics.get_latest_sessions_stats(pull_or_local, limit=10)

    # Get the latest sessions with "alt" test plan for main to use as reference for the "home" group of tests
    head_or_versions_alt = (Q(git_branch='refs/heads/main')) & Q(test_plan='alt')
    alt_sessions = queries.test_session_statistics.get_latest_sessions_stats(head_or_versions_alt)

    # Get the performance for each test case in the "home" group
    test_durations = queries.test_case_summary.get_reference_test_durations([s.id for s in version_branch_sessions] + [s.id for s in alt_sessions])

    return render(request, 'perf/home.html', {
        'version_branch_sessions': version_branch_sessions,
        'pr_branch_sessions': pr_branch_sessions,
        'test_durations': test_durations,
        'dashboard_git_commit': os.environ.get('DASHBOARD_GIT_COMMIT', 'unknown')
    })


def main_branch_test_trends(request):
    """Top-level view showing total and xfail counts over time for main sessions."""

    sessions = queries.test_session_statistics.get_main_branch_test_counts_over_time()
    latest_session = sessions[-1] if sessions else None
    chart_data = {
        'kind': 'multi_series',
        'datasets': [
            {
                'name': 'num_total',
                'label': 'Total tests',
                'unit': 'unitless',
                'borderColor': 'rgb(13, 110, 253)',
                'backgroundColor': 'rgba(13, 110, 253, 0.12)',
            },
            {
                'name': 'num_xfail',
                'label': 'XFail tests',
                'unit': 'unitless',
                'borderColor': 'rgb(255, 193, 7)',
                'backgroundColor': 'rgba(255, 193, 7, 0.16)',
            },
        ],
        'points': [
            {
                'session_id': session.id,
                'timestamp': session.timestamp.isoformat(),
                'git_branch': session.git_branch or '',
                'git_commit': session.git_commit or '',
                'workflow_url': session.workflow_url or '',
                'values': {
                    'num_total': session.num_total,
                    'num_xfail': session.num_xfail,
                },
            }
            for session in sessions
        ],
        'x_axis_label': 'Session timestamp',
        'y_axis_label': 'Number of tests',
    }

    return render(request, 'perf/main_branch_test_trends.html', {
        'latest_session': latest_session,
        'chart_data': chart_data,
    })


def test_session_metric_details(request, session_id):
    """Detailed statistic for a given metric of a given test session"""

    session = get_object_or_404(TestSession, id=session_id)

    # setup the default values if any parameter is missing
    data = request.GET.copy()

    if 'metric' not in data:
        data['metric'] = 'total_duration'
    
    if 'number_of_top' not in data:
        data['number_of_top'] = 10
        
    if 'baseline_session' not in data:
        data['baseline_session'] = _latest_main_baseline_id(session) or session_id

    # parse the parameters and validate them with the form
    form = forms.TestSessionMetricDetailsOptions(data=data)

    # if there are errors in the form, redirect back to the same page without parameters 
    # (which will trigger the default values to be used)
    if not form.is_valid():
        return redirect('test_session_metric_details', session_id=session_id)
    
    # find the significant changes for the given metric and parameters
    statistics = queries.test_session_statistics.get_metric_statistics(session, form.cleaned_data['baseline_session'], 
                                                                       form.cleaned_data['metric'].name, 
                                                                       form.cleaned_data['cutoff_threshold'], 
                                                                       form.cleaned_data['number_of_top'])

    return render(request, 'perf/test_session/metric_details.html', 
        {'session': session, 
         'baseline_session': form.cleaned_data['baseline_session'], 
         'statistics': statistics, 
         'form': form,
        })


def test_session_summary(request, session_id):
    """Summary page for a test session showing overall statistics."""

    session = get_object_or_404(TestSession, id=session_id)

    data = request.GET.copy()

    if 'baseline_session' not in data:
        baseline_id = _latest_main_baseline_id(session)
        if baseline_id is not None:
            data['baseline_session'] = baseline_id

    form = forms.TestSessionSummaryOptions(data=data)

    if not form.is_valid():                
        return redirect('test_session_summary', session_id=session_id)

    baseline_session = form.cleaned_data['baseline_session']

    SUMMARY_METRICS = ["total_duration", "total_npu_operations", "compilation_time", "model_size", "total_segments_size"]

    statistics = queries.test_session_statistics.get_session_summary_statistics(session, baseline_session, 
                                                                                metric_names=SUMMARY_METRICS)

    latest_main_session = queries.test_session_comparison.get_latest_main_session(session)

    return render(request, 'perf/test_session/summary.html', 
        {'session': session, 
         'baseline_session': baseline_session, 
         'latest_main_session': latest_main_session,
         'baseline_selection_reason': _baseline_selection_reason(session, baseline_session, latest_main_session),
         'statistics': statistics, 
         'form': form,
        })


def test_session_results(request, session_id):
    """Detailed results page for a test session showing all test case runs and their metrics with filtering and sorting."""

    session = get_object_or_404(TestSession, id=session_id)

    default_metric = _get_default_results_metric()

    options = {'baseline_session': None, 'metric': default_metric, 'nodeid': '', 'status': 'ALL', 'comparison_transition': 'ALL', 'sort_by': DEFAULT_RESULTS_SORT, 'page': 1}

    if request.GET:
        data = request.GET.copy()
        if not data.get('metric') and default_metric is not None:
            data['metric'] = default_metric.name

        if 'baseline_session' not in data:
            baseline_id = _latest_main_baseline_id(session)
            if baseline_id is not None:
                data['baseline_session'] = baseline_id

        if 'nodeid' not in data:
            data['nodeid'] = DEFAULT_TEST_NAME_FILTER

        if not data.get('sort_by'):
            data['sort_by'] = DEFAULT_RESULTS_SORT

        form = forms.TestSessionResultsOptions(data=data)

        if not form.is_valid():                
            return redirect('test_session_results', session_id=session_id)

        baseline_session = form.cleaned_data['baseline_session']
        selected_external_engine = form.cleaned_data.get('external_engine', '')
        options.update(form.cleaned_data)
        if not options["sort_by"]:
            options["sort_by"] = DEFAULT_RESULTS_SORT
    else:
        baseline_session = queries.test_session_comparison.get_latest_main_session(session)
        selected_external_engine = None
        options["nodeid"] = DEFAULT_TEST_NAME_FILTER
        options["sort_by"] = DEFAULT_RESULTS_SORT
        initial = {
            'baseline_session': baseline_session,
            'nodeid': DEFAULT_TEST_NAME_FILTER,
            'sort_by': DEFAULT_RESULTS_SORT,
        }
        if default_metric is not None:
            initial['metric'] = default_metric.name
        form = forms.TestSessionResultsOptions(initial=initial)


    alt_last_session = queries.test_session_results.get_latest_alternative_engine_session()
    alt_session_id = None

    if alt_last_session:
        alt_session_id = alt_last_session.id

    alternative_engines = queries.test_session_results.get_compiler_targets_for_session( alt_session_id )

    extra_args = {
        "metric_name": options["metric"].name if options["metric"] is not None else DEFAULT_RESULTS_METRIC,
        "nodeid": options["nodeid"],
        "status": options["status"],
        "comparison_transition": options["comparison_transition"],
        "sort_by": options["sort_by"],
        "page_number": options["page"],
        "page_size": 50,
    }

    if selected_external_engine and alt_last_session:
        results_page, total = queries.test_session_results.get_session_results_compared_to_external_engine(
            session=session,
            alt_session_id=alt_session_id,
            engine_name=selected_external_engine,
            **extra_args,
        )
    else:
        results_page, total = queries.test_session_results.get_session_results(
            session=session,
            baseline_session=baseline_session,
            **extra_args,
        )


    # paginate the results
    paginator = Paginator(range(total), 50) # since this view uses raw SQL we don't directly pass a queryset to the paginator
    page_obj = paginator.get_page(options['page'])
    page_obj.object_list = results_page # Attach the actual results to the page object for rendering
    sort_by = options["sort_by"]

    latest_main_session = queries.test_session_comparison.get_latest_main_session(session)

    return render(request, 'perf/test_session/results.html',
        {
            'session': session,
            'baseline_session': baseline_session,
            'latest_main_session': latest_main_session,
            'results': page_obj,
            'form': form,
            'selected_metric': options["metric"],
            'selected_metric_unit': options["metric"].unit if options["metric"] is not None else "ns",
            'sort_controls': {
                'nodeid': _sort_control(sort_by, 'nodeid', 'test name'),
                'current_value': _sort_control(sort_by, 'current_value', 'selected metric'),
                'baseline_value': _sort_control(sort_by, 'baseline_value', 'baseline metric'),
                'change_percent': _sort_control(sort_by, 'change_percent', 'metric change'),
            },
            'alternative_engines': {
                "list": alternative_engines,
                "sessionid": alt_session_id
            },
            'selected_external_engine': selected_external_engine
        })


def test_run(request, test_run_id):
    """Detailed page for a specific test run showing its metrics and comparison with a baseline test run."""

    test_run = get_object_or_404(
        TestRun.objects.select_related('test_case', 'test_run_batch__test_session', 'test_metadata').prefetch_related('measurement_set__metric'),
        id=test_run_id,
    )

    session = test_run.test_run_batch.test_session

    if request.GET:
        data = request.GET.copy()
        if 'baseline_session' not in data:
            baseline_id = _latest_main_baseline_id(session)
            if baseline_id is not None:
                data['baseline_session'] = baseline_id

        form = forms.TestRunOptions(data=data)

        if not form.is_valid():
            return redirect('test_run', test_run_id=test_run_id)

        baseline_session = form.cleaned_data['baseline_session']
        baseline_test_run = form.cleaned_data['baseline_test_run']
        history_options = {
            'metric': form.cleaned_data['metric'] or None,
            'start_date': form.cleaned_data['start_date'],
            'end_date': form.cleaned_data['end_date'],
        }

    else:
        baseline_session = queries.test_session_comparison.get_latest_main_session(session)
        form = forms.TestRunOptions(initial={'baseline_session': baseline_session})
        baseline_test_run = None
        history_options = {}

    if baseline_session is not None and baseline_test_run is None:
        baseline_test_run = queries.test_run_comparison.get_corresponding_test_run(test_run, baseline_session)

    metrics_with_comparison = queries.test_run_comparison.get_test_run_comparison(test_run, baseline_test_run)
    test_run_history = queries.test_run_comparison.get_test_run_history(
        test_run,
        baseline_test_run,
        history_options=history_options,
    )

    total_duration_row = next(
        (row for row in metrics_with_comparison if row['metric_name'] == 'total_duration'),
        None,
    )

    data = {
        'comparison_rows': metrics_with_comparison,
        'total_duration': total_duration_row,
    }

    return render(request, 'perf/test_run.html',
        {
            'test_run': test_run,
            'baseline_test_run': baseline_test_run,
            'baseline_session': baseline_session,
            'form': form,
            'data': data,
            'metrics_with_comparison': metrics_with_comparison,
            'test_run_history': test_run_history,
            'total_duration_row': total_duration_row,
        },
    )


def test_session(request, session_id):
    return redirect('test_session_summary', session_id=session_id)


def workflow_run(request, run_id):
    """
    The test session of a CI workflow run, found from the run ID alone, so that CI can link it
    before any job has uploaded results (the pull request comment of the Test workflow). Each
    attempt of a run uploads to a session of its own (its workflow_url ends with /attempts/<n>):
    redirects to the session if there is one, lists them if the run was re-run, and says that no
    job has uploaded results yet if there is none.
    """

    sessions = TestSession.objects.filter(
        workflow_url__contains=f'/actions/runs/{run_id}/attempts/').order_by('-id')
    if len(sessions) == 1:
        return redirect('test_session_summary', session_id=sessions[0].id)

    attempts = [(session.workflow_url.rsplit('/', 1)[-1], session) for session in sessions]
    return render(request, 'perf/workflow_run.html', {'run_id': run_id, 'attempts': attempts},
                  status=200 if attempts else 404)


def download_trace(request, test_run_id):
    """Download a perfetto trace file (.pb) for a specific test run."""

    # Use select_related to fetch test_case in the same query
    test_run = get_object_or_404(TestRun.objects.select_related('test_case'), id=test_run_id)
    
    if not test_run.profiling_data:
        raise Http404("No profiling data available for this test run")
        
    # Generate a friendly filename
    test_case = test_run.test_case
    filename = f"{test_case.name}_{test_case.parameters}.pb".replace('[', '_').replace(']', '_').replace(' ', '_')
    
    response = FileResponse(test_run.profiling_data.open('rb'), content_type='application/octet-stream')
    response['Content-Disposition'] = f'attachment; filename="{filename}"'
    return response


def compare_traces(request, test_run_id, baseline_test_run_id):
    """
    Download a zip with the perfetto traces of a test run and of its baseline, plus a manifest that makes
    the Perfetto UI open them on the same timeline (both start at 0) as the "current" and "baseline" machines.
    """

    test_runs = {
        test_run.id: test_run
        for test_run in TestRun.objects.filter(id__in=[test_run_id, baseline_test_run_id])
    }

    current = test_runs.get(test_run_id)
    baseline = test_runs.get(baseline_test_run_id)

    if current is None or baseline is None or not current.profiling_data or not baseline.profiling_data:
        raise Http404("Profiling data not available for both test runs")

    manifest = {
        'perfetto_manifest': {
            'version': 1,
            'files': [
                {'path': 'current.pb', 'machine': {'name': 'current'}},
                {
                    'path': 'baseline.pb',
                    'machine': {'name': 'baseline'},
                    'clocks': {
                        'clock': 'BOOTTIME',
                        'sync_to': {'file': 'current.pb', 'clock': 'BOOTTIME'},
                        'offset_ns': 0,
                    },
                },
            ],
        }
    }

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('perfetto_manifest.json', json.dumps(manifest))
        for name, test_run in (('current.pb', current), ('baseline.pb', baseline)):
            with test_run.profiling_data.open('rb') as trace:
                archive.writestr(name, trace.read())

    response = HttpResponse(buffer.getvalue(), content_type='application/zip')
    response['Content-Disposition'] = f'attachment; filename="compare-{test_run_id}-vs-{baseline_test_run_id}.zip"'
    return response


def download_failure_log(request, test_run_id):
    """Download a failure log file for a specific test run."""
    test_run = get_object_or_404(TestRun.objects.select_related('test_case'), id=test_run_id)

    if not test_run.failure_log:
        raise Http404("No failure log available for this test run")

    test_case = test_run.test_case
    filename = f"{test_case.name}_{test_case.parameters}.log".replace('[', '_').replace(']', '_').replace(' ', '_')

    response = FileResponse(test_run.failure_log.open('rb'), content_type='text/plain')
    response['Content-Disposition'] = f'inline; filename="{filename}"'
    return response
