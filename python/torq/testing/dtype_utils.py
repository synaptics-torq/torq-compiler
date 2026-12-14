import pytest

from torq.lab import LabError
from torq.lab.pipeline.io import ConvertIODTypesPolicy

from .versioned_fixtures import (
    versioned_hashable_object_fixture,
    versioned_unhashable_object_fixture,
)


@versioned_hashable_object_fixture
def convert_io_dtypes_args(request):
    return list(request.config.getoption("--convert-io-dtypes"))


@versioned_hashable_object_fixture
def torq_convert_dtypes(torq_compiler_options):
    """
    True if the model is compiled with --torq-convert-dtypes and --torq-convert-io-dtype, the only
    compiler options the I/O dtype policy depends on. Versioned by its value: the policy, and the
    reference inputs and outputs that depend on it, keep their version when other compiler
    options change, e.g. from one chip to another.
    """
    return {"--torq-convert-dtypes", "--torq-convert-io-dtype"}.issubset(torq_compiler_options.data)


@versioned_unhashable_object_fixture
def convert_io_dtypes_policy(request, torq_convert_dtypes, convert_io_dtypes_args) -> ConvertIODTypesPolicy:
    try:
        return ConvertIODTypesPolicy.parse_from_args(convert_io_dtypes_args, torq_convert_dtypes)
    except LabError as exc:
        raise pytest.UsageError(str(exc)) from exc
