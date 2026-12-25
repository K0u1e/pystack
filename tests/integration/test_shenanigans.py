import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from pystack.engine import NativeReportingMode
from pystack.engine import get_process_threads
from tests.utils import spawn_child_process

TEST_DUPLICATE_SYMBOLS_FILE = Path(__file__).parent / "ctypes_program.py"


def test_duplicate_pyruntime_symbol_handling(tmpdir):
    """Test that pystack correctly handles duplicate _PyRuntime symbols.

    This can occur when ctypes uses libffi to dlopen the Python binary
    in order to create a trampoline (which it only does if the Python binary
    was statically linked against libpython).
    """
    # GIVEN
    with spawn_child_process(
        sys.executable, TEST_DUPLICATE_SYMBOLS_FILE, tmpdir
    ) as child_process:
        # WHEN
        threads = list(get_process_threads(child_process.pid, stop_process=True))

    # THEN
    # We should have successfully resolved threads without "Invalid address" errors
    assert threads is not None
    assert len(threads) > 0

    # Verify we can get stack traces (which requires correct _PyRuntime)
    for thread in threads:
        # Just ensure we can get frames without crashing
        frames = list(thread.frames)
        # The main thread should have at least one frame
        if thread.tid == child_process.pid:
            assert len(frames) > 0


@pytest.mark.skipif(
    bool(sysconfig.get_config_var("Py_ENABLE_SHARED")),
    reason="Requires a statically linked Python executable",
)
@pytest.mark.parametrize(
    "native_mode",
    [NativeReportingMode.OFF, NativeReportingMode.PYTHON, NativeReportingMode.ALL],
)
def test_static_python_with_uninitialized_libpython(tmpdir, native_mode):
    """Prefer the main Python binary when an uninitialized libpython*.so is mapped.

    On distributions where python3 is statically linked (e.g. Debian/Ubuntu), a C
    extension that mistakenly links against libpython3.x.so causes an uninitialized
    libpython to be mapped alongside the active interpreter in the executable.
    """
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("C compiler not available")

    # GIVEN
    tmp_path = Path(tmpdir)
    dummy_src = tmp_path / "dummy_libpython.c"
    dummy_src.write_text("char _PyRuntime[131072];\n")
    major, minor = sys.version_info[:2]
    dummy_so = tmp_path / f"libpython{major}.{minor}.so.1.0"
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-o", str(dummy_so), str(dummy_src)],
        check=True,
    )

    program = tmp_path / "dual_libpython_program.py"
    program.write_text(
        "import ctypes\n"
        "import sys\n"
        "import time\n"
        f"lib = ctypes.CDLL({str(dummy_so)!r})\n"
        "def target_func():\n"
        "    local_msg = 'static-python-ok'\n"
        "    with open(sys.argv[1], 'w') as fifo:\n"
        "        fifo.write('ready')\n"
        "    time.sleep(1000)\n"
        "target_func()\n"
    )

    with spawn_child_process(sys.executable, program, tmpdir) as child_process:
        # WHEN
        threads = list(
            get_process_threads(
                child_process.pid,
                stop_process=True,
                native_mode=native_mode,
                locals=True,
            )
        )

    # THEN
    main_threads = [t for t in threads if t.tid == child_process.pid]
    assert len(main_threads) == 1
    frames = list(main_threads[0].frames)
    scopes = [frame.code.scope for frame in frames]
    assert "target_func" in scopes
    target_frame = next(frame for frame in frames if frame.code.scope == "target_func")
    assert target_frame.locals.get("local_msg") == '"static-python-ok"'
