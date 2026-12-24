"""Driver for long datagen runs (D-030, D-031).

  python -m enginetools.datagen --name <run name> [--resume] -- <engine datagen options>

Refuses a dirty tracked tree and battery power. Builds `build-datagen/` (Release, no tests) and
writes its BUILD_INFO as sprt/run.sh does for build-match/, unless BUILD_INFO already names HEAD.
Before every start and resume, checks the binary against BUILD_INFO: its commit must be HEAD and the
binary's SHA-256 must equal `binary_sha256`. The engine only compares the BUILD_INFO fields that
run.json records; it does not hash itself (INV-T2), so this check is the driver's.

The engine runs as `caffeinate -i -m -s build-datagen/engine datagen --dir data/runs/<name> ...`,
which holds off idle, disk and (on AC power) system sleep while it runs. `pmset -g assertions` is
recorded at start in data/runs/<name>.driver.log, beside the run directory. Power is polled; on
battery the driver sends one SIGINT, the engine stops after its current games and the run is
resumed by hand on AC power with --resume. The driver changes no system setting: it prints the
Time Machine and Spotlight exclusions for the user to run.
"""

from __future__ import annotations

import argparse
import datetime
import signal
import subprocess
import sys
from pathlib import Path

from enginetools.b2 import power_source, read_build_info
from enginetools.common import REPO, git, sha256_file
from enginetools.common import head_commit as _head_commit

# Options the driver sets itself; the user does not pass them after `--`.
DRIVER_OPTIONS = ("--dir", "--build-info", "--resume")


# Seams: every external command goes through one of these, so the tests replace them.


def head_commit() -> str:
    return _head_commit()


def tracked_changes() -> list[str]:
    return [
        line for line in git("status", "--porcelain", "--untracked-files=no").splitlines() if line
    ]


def pmset_batt() -> str:
    return _shell(["pmset", "-g", "batt"])


def pmset_assertions() -> str:
    return _shell(["pmset", "-g", "assertions"])


def launch(cmd: list[str]) -> subprocess.Popen:
    return subprocess.Popen(cmd, cwd=REPO)


def _shell(cmd: list[str]) -> str:
    done = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return (done.stdout + done.stderr).rstrip()


def relative(path: Path) -> str:
    """The path relative to the repository when it is inside it, else as given."""
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def configure_line(build_dir: Path) -> str:
    # Repository-relative, so that BUILD_INFO and run.json name no path of this machine.
    return (
        f"cmake -S . -B {relative(build_dir)} -G Ninja -DCMAKE_BUILD_TYPE=Release "
        "-DNNUE_WERROR=ON -DNNUE_BUILD_TESTS=OFF"
    )


def build_info_text(
    *, commit: str, configure: str, compiler: str, compiler_version: str, binary_sha256: str
) -> str:
    return (
        f"commit: {commit}\nconfigure: {configure}\ncompiler: {compiler}\n"
        f"compiler_version: {compiler_version}\nbinary_sha256: {binary_sha256}\n"
    )


def build(build_dir: Path, head: str) -> None:
    configure = configure_line(build_dir)
    # A cache left from an earlier configure would keep settings the configure line does not show.
    (build_dir / "CMakeCache.txt").unlink(missing_ok=True)
    subprocess.run(configure.split(), cwd=REPO, check=True)
    subprocess.run(["ninja", "-C", str(build_dir), "engine"], cwd=REPO, check=True)
    compiler = ""
    for line in (build_dir / "CMakeCache.txt").read_text().splitlines():
        if line.startswith("CMAKE_CXX_COMPILER:"):
            compiler = line.split("=", 1)[1]
    compiler_version = _shell([compiler, "--version"]).splitlines()[0] if compiler else ""
    (build_dir / "BUILD_INFO").write_text(
        build_info_text(
            commit=head,
            configure=configure,
            compiler=compiler,
            compiler_version=compiler_version,
            binary_sha256=sha256_file(build_dir / "engine"),
        )
    )


def refuse_on_battery(when: str) -> str:
    batt = pmset_batt()
    if power_source(batt) == "Battery Power":
        raise SystemExit(f"refused: pmset -g batt reports Battery Power {when}; datagen needs AC")
    return batt


def verify_binary(build_dir: Path, head: str) -> None:
    info = read_build_info(build_dir / "BUILD_INFO")
    if info.get("commit") != head:
        raise SystemExit(f"refused: BUILD_INFO commit {info.get('commit')} is not HEAD {head}")
    actual = sha256_file(build_dir / "engine")
    if info.get("binary_sha256") != actual:
        raise SystemExit(
            f"refused: engine SHA-256 {actual} differs from BUILD_INFO's "
            f"{info.get('binary_sha256')}; delete {build_dir / 'BUILD_INFO'} to rebuild"
        )


def now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--") if "--" in argv else len(argv)
    own, engine_args = argv[:split], argv[split + 1 :]
    parser = argparse.ArgumentParser(prog="enginetools.datagen")
    parser.add_argument("--name", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--build-dir", type=Path, default=REPO / "build-datagen")
    parser.add_argument("--runs-dir", type=Path, default=REPO / "data" / "runs")
    parser.add_argument("--poll-seconds", type=float, default=60)
    args = parser.parse_args(own)
    for option in DRIVER_OPTIONS:
        if option in engine_args:
            raise SystemExit(f"refused: {option} is set by the driver, not after --")

    changes = tracked_changes()
    if changes:
        raise SystemExit("refused: tracked files differ from HEAD:\n" + "\n".join(changes))
    batt = refuse_on_battery("at start")
    head = head_commit()
    run_dir = args.runs_dir / args.name
    if args.resume and not run_dir.is_dir():
        raise SystemExit(f"refused: no run at {run_dir} to resume")
    if not args.resume and run_dir.exists():
        raise SystemExit(f"refused: {run_dir} exists; resume it with --resume or choose a name")

    info_path = args.build_dir / "BUILD_INFO"
    if not info_path.exists() or read_build_info(info_path).get("commit") != head:
        build(args.build_dir, head)
    # On every start and resume, whether or not this call built it.
    verify_binary(args.build_dir, head)

    engine = args.build_dir / "engine"
    cmd = ["caffeinate", "-i", "-m", "-s", str(engine), "datagen", "--dir", str(run_dir)]
    cmd += engine_args + ["--build-info", str(info_path)]
    if args.resume:
        cmd.append("--resume")

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    print("Exclude the runs from Time Machine and Spotlight (not done by the driver):")
    print(f"  tmutil addexclusion {args.runs_dir}")
    print(f"  touch {args.runs_dir}/.metadata_never_index")
    log_path = args.runs_dir / f"{args.name}.driver.log"
    with log_path.open("a") as log:
        log.write(f"{now()} {'resume' if args.resume else 'start'} {' '.join(cmd)}\n")
        log.write(f"{now()} pmset -g batt\n{batt}\n")
        log.write(f"{now()} pmset -g assertions\n{pmset_assertions()}\n")
        log.flush()
        process = launch(cmd)
        stopping = False
        while True:
            # Ctrl-C reaches the engine as well (same process group): it stops after its current
            # games, so the driver keeps waiting for its exit status wherever the interrupt lands.
            try:
                try:
                    status = process.wait(timeout=args.poll_seconds)
                    break
                except subprocess.TimeoutExpired:
                    pass
                source = power_source(pmset_batt())
                log.write(f"{now()} power {source}\n")
                log.flush()
                # One SIGINT only: a second one makes the engine exit at once (D-031).
                if source == "Battery Power" and not stopping:
                    log.write(f"{now()} on Battery Power: stopping gracefully; resume on AC\n")
                    log.flush()
                    process.send_signal(signal.SIGINT)
                    stopping = True
            except KeyboardInterrupt:
                log.write(f"{now()} interrupted: waiting for the engine to stop\n")
                log.flush()
                stopping = True
        log.write(f"{now()} engine exit status {status}\n")
    return status


if __name__ == "__main__":
    sys.exit(main())
