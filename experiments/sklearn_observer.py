"""Observers for scikit-learn 1.7.2; solver arithmetic and stopping rules unchanged.

SAG's installed Cython template is compiled with an epoch snapshot callback.
Newton-CG runs the installed Python functions with wrappers and a CG-only trace.
Observers are process-global: use only sequential fits, never concurrent fits.
"""

from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
from pathlib import Path
import sys
import time
import numpy as np
import sklearn
from sklearn.linear_model import _logistic, _sag
from sklearn.utils import optimize

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / ".sklearn_observer"


def load_sag_observer():
    if sklearn.__version__ != "1.7.2":
        raise RuntimeError("Instrumentation requires scikit-learn 1.7.2")
    template = Path(_sag.__file__).with_name("_sag_fast.pyx.tp").read_text()
    digest = hashlib.sha256(template.encode()).hexdigest()
    BUILD.mkdir(exist_ok=True)
    module_name = "_cot_sag_observer"
    binaries = list(BUILD.glob(module_name + "*.so"))
    stamp = BUILD / "source.sha256"
    if not binaries or not stamp.exists() or stamp.read_text() != digest:
        from Cython import Tempita
        from Cython.Build import cythonize
        from setuptools import Extension, Distribution

        # Wheels ship the dataset declaration as a template rather than .pxd.
        include = BUILD / "include"
        package = Path(sklearn.__file__).parent
        for declaration in package.rglob("*.pxd"):
            target = include / "sklearn" / declaration.relative_to(package)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(declaration.read_bytes())
        declaration = package / "utils/_seq_dataset.pxd.tp"
        (include / "sklearn/utils/_seq_dataset.pxd").write_text(
            Tempita.sub(declaration.read_text())
        )
        source = Tempita.sub(template)
        source = source.replace(
            "from .._loss._loss cimport", "from sklearn._loss._loss cimport"
        )
        source = source.replace(
            "from ..utils._seq_dataset cimport",
            "from sklearn.utils._seq_dataset cimport",
        )
        source = source.replace(
            "import numpy as np", "import numpy as np\n\nepoch_callback = None", 1
        )
        marker = "            # check if the stopping criteria is reached"
        assert source.count(marker) == 2  # float32 and float64 specializations
        source = source.replace(
            marker,
            """            # Observation only: all weights have been materialized by scale_weights.
            with gil:
                if epoch_callback is not None:
                    epoch_callback(n_iter + 1, weights_array, intercept_array)

"""
            + marker,
        )
        pyx = BUILD / (module_name + ".pyx")
        pyx.write_text(source)
        extensions = cythonize(
            [Extension(module_name, [str(pyx)])],
            include_path=[str(include)],
            compiler_directives={
                "language_level": 3,
                "boundscheck": False,
                "wraparound": False,
                "cdivision": True,
            },
            quiet=True,
        )
        dist = Distribution({"ext_modules": extensions})
        command = dist.get_command_obj("build_ext")
        command.build_lib = str(BUILD)
        command.build_temp = str(BUILD / "temp")
        dist.run_command("build_ext")
        stamp.write_text(digest)
        binaries = list(BUILD.glob(module_name + "*.so"))
    spec = importlib.util.spec_from_file_location(module_name, binaries[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Observer:
    def __init__(self, solver):
        if sklearn.__version__ != "1.7.2":
            raise RuntimeError("Instrumentation requires scikit-learn 1.7.2")
        self.solver = solver
        self.snapshots = []
        self.cg_iterations = 0
        self.hvp_count = 0
        self.objective_evals = 0
        self.gradient_evals = 0
        self.cg_calls = 0
        self.started = None
        self.sag_module = load_sag_observer() if solver == "sag" else None

    def snapshot(self, iteration, coef, intercept=None):
        elapsed = time.perf_counter() - self.started
        self.snapshots.append(
            dict(
                iteration=iteration,
                elapsed_seconds=elapsed,
                hvp_count=self.hvp_count if self.solver != "sag" else "N/A",
                cg_iterations=self.cg_iterations if self.solver != "sag" else "N/A",
                coef=np.array(coef, copy=True),
                intercept=None if intercept is None else np.array(intercept, copy=True),
            )
        )

    @contextmanager
    def installed(self):
        if self.solver == "sag":
            original = _sag.sag64
            module = self.sag_module

            def sag(*args, **kwargs):
                self.snapshot(0, args[1], args[2])
                return module.sag64(*args, **kwargs)

            module.epoch_callback = self.snapshot
            _sag.sag64 = sag
            self.started = time.perf_counter()
            try:
                yield self
            finally:
                _sag.sag64 = original
                module.epoch_callback = None
            return
        original_newton = _logistic._newton_cg
        original_cg = optimize._cg
        # Count actual visits to the HVP-bearing CG iteration, independently
        # of the HVP callable wrapper. Includes a curvature-aborting attempt.
        lines, first = inspect.getsourcelines(original_cg)
        hvp_line = first + next(
            i for i, line in enumerate(lines) if "Ap = fhess_p(psupi)" in line
        )
        previous_trace = sys.gettrace()
        if previous_trace is not None:
            raise RuntimeError("Run instrumentation without an existing debugger/trace")

        def trace(frame, event, arg):
            if frame.f_code is original_cg.__code__:
                if event == "line" and frame.f_lineno == hvp_line:
                    self.cg_iterations += 1
                return trace
            return None

        def cg(*args, **kwargs):
            self.cg_calls += 1
            sys.settrace(trace)
            try:
                return original_cg(*args, **kwargs)
            finally:
                sys.settrace(previous_trace)

        def newton(*args, **kwargs):
            bound = inspect.signature(original_newton).bind(*args, **kwargs)
            bound.apply_defaults()
            gh, func, grad = (bound.arguments[k] for k in ("grad_hess", "func", "grad"))

            def wrapped_gh(w, *a):
                self.snapshot(self.cg_calls, w)
                self.gradient_evals += 1
                g, h = gh(w, *a)

                def hvp(v):
                    self.hvp_count += 1
                    return h(v)

                return g, hvp

            def wrapped_func(*a):
                self.objective_evals += 1
                return func(*a)

            def wrapped_grad(*a):
                self.gradient_evals += 1
                return grad(*a)

            bound.arguments.update(
                grad_hess=wrapped_gh, func=wrapped_func, grad=wrapped_grad
            )
            w, k = original_newton(*bound.args, **bound.kwargs)
            if not self.snapshots or self.snapshots[-1]["iteration"] != k:
                self.snapshot(k, w)
            return w, k

        _logistic._newton_cg = newton
        optimize._cg = cg
        self.started = time.perf_counter()
        try:
            yield self
        finally:
            _logistic._newton_cg = original_newton
            optimize._cg = original_cg
