from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


PIPELINE_ROOT = Path("/home/brijesh13/PIPELINE")
RTED_BENCHMARK_ROOT = PIPELINE_ROOT / "RTED" / "data" / "benchmarks" / "typebugs"
RTED_CHECKOUT_ROOT = PIPELINE_ROOT / "RTED" / "data" / "typebugs" / "checkout_projects"
BUGS_CHECKOUT_ROOT = PIPELINE_ROOT / "BUGS" / "typebugs" / "checkout_projects"
ENV_ROOT = Path("/home/brijesh13/miniconda3/envs")

TEST_GEN_ROOT = PIPELINE_ROOT / "TEST_GEN"
TEST_GEN_V2_ROOT = PIPELINE_ROOT / "TEST_GEN_V2"


def bug_number_from_variant(bug_id: str) -> str:
    tail = bug_id.split("-", 1)[1]
    return tail.split("_", 1)[0]


def benchmark_bug_id_from_variant(project: str, bug_id: str) -> str:
    return f"{project}-{bug_number_from_variant(bug_id)}"


def env_name_candidates(project: str, bug_id: str) -> List[str]:
    bug_num = bug_number_from_variant(bug_id)
    benchmark_bug_id = benchmark_bug_id_from_variant(project, bug_id)
    return [
        f"retrieval_{bug_id}_env",
        f"retrieval_{benchmark_bug_id}_env",
        f"{project}-{bug_num}_env",
        f"{benchmark_bug_id}_env",
        f"{bug_id}_env",
    ]


def existing_env_python(project: str, bug_id: str, env_root: Path = ENV_ROOT) -> Optional[Path]:
    for env_name in env_name_candidates(project, bug_id):
        candidate = env_root / env_name / "bin" / "python"
        if candidate.exists():
            return candidate
    return None


def benchmark_commands(project: str, bug_id: str, benchmark_root: Path = RTED_BENCHMARK_ROOT) -> List[str]:
    benchmark_bug_id = benchmark_bug_id_from_variant(project, bug_id)
    test_sh = benchmark_root / project / benchmark_bug_id / "test.sh"
    if not test_sh.exists():
        return []
    commands: List[str] = []
    for line in test_sh.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            commands.append(stripped)
    return commands


def benchmark_selector(project: str, bug_id: str, benchmark_root: Path = RTED_BENCHMARK_ROOT) -> Optional[str]:
    for command in benchmark_commands(project, bug_id, benchmark_root):
        if command.startswith("pytest "):
            parts = command.split()
            for part in parts[1:]:
                if not part.startswith("-"):
                    return part
        if command.startswith("poetry run pytest "):
            parts = command.split()
            for part in parts[3:]:
                if not part.startswith("-"):
                    return part
    return None


def first_existing(candidates: List[Path], default: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return default


def focal_method_candidates(project: str, bug_id: str, test_gen_root: Path) -> List[Path]:
    variant_slug = f"{project}_{bug_id}"
    bug_num = bug_number_from_variant(bug_id)
    candidates = [
        test_gen_root / "focal_method" / f"{variant_slug}_focal_method.json",
    ]
    if project == "requests":
        candidates.append(test_gen_root / "focal_method" / f"requests_{bug_num}_step1.json")
    return candidates


def call_chain_candidates(project: str, bug_id: str, test_gen_root: Path) -> List[Path]:
    variant_slug = f"{project}_{bug_id}"
    bug_num = bug_number_from_variant(bug_id)
    candidates = [
        test_gen_root / "call_chain" / f"{variant_slug}_call_chain.json",
    ]
    if project == "requests":
        candidates.append(test_gen_root / "call_chain" / f"requests_{bug_num}_call_chain.json")
    return candidates


def metadata_candidates(project: str, bug_id: str, test_gen_v2_root: Path) -> List[Path]:
    variant_slug = f"{project}_{bug_id}"
    bug_num = bug_number_from_variant(bug_id)
    candidates = [
        test_gen_v2_root / "benchmark_metadata" / f"{variant_slug}_benchmark_metadata.json",
    ]
    if project == "requests":
        candidates.append(test_gen_v2_root / "benchmark_metadata" / f"requests_{bug_num}_benchmark_metadata.json")
    elif project == "rich":
        candidates.extend(
            [
                test_gen_v2_root / "benchmark_metadata" / f"rich_{bug_num}_benchmark_metadata.json",
                test_gen_v2_root / "benchmark_metadata" / f"rich_{bug_num}_benchmark_metadata_92.json",
                test_gen_v2_root / "benchmark_metadata" / f"rich_{bug_num.replace('__', '_')}_benchmark_metadata.json",
            ]
        )
        if bug_id.endswith("-92"):
            candidates.append(test_gen_v2_root / "benchmark_metadata" / "rich_919_92_benchmark_metadata.json")
    return candidates


@dataclass(frozen=True)
class BugContext:
    project: str
    bug_id: str
    benchmark_bug_id: str
    benchmark_root: Path
    benchmark_dir: Path
    benchmark_selector: Optional[str]
    benchmark_commands: List[str]
    checkout_root: Path
    variant_dir: Path
    focal_checkout: Path
    fixed_checkout: Path
    env_root: Path
    env_python: Path
    env_name: str
    focal_method_path: Path
    call_chain_path: Path
    benchmark_metadata_path: Path
    positive_record_path: Path
    negative_record_path: Path
    positive_test_path: Path
    negative_test_path: Path

    @property
    def variant_slug(self) -> str:
        return f"{self.project}_{self.bug_id}"


def resolve_bug_context(
    project: str,
    bug_id: str,
    *,
    benchmark_root: Path = RTED_BENCHMARK_ROOT,
    checkout_roots: Optional[List[Path]] = None,
    env_root: Path = ENV_ROOT,
    test_gen_root: Path = TEST_GEN_ROOT,
    test_gen_v2_root: Path = TEST_GEN_V2_ROOT,
) -> BugContext:
    benchmark_bug_id = benchmark_bug_id_from_variant(project, bug_id)
    benchmark_dir = benchmark_root / project / benchmark_bug_id
    commands = benchmark_commands(project, bug_id, benchmark_root)
    selector = benchmark_selector(project, bug_id, benchmark_root)

    roots = checkout_roots or [BUGS_CHECKOUT_ROOT, RTED_CHECKOUT_ROOT]
    variant_dir = None
    checkout_root = None
    for root in roots:
        candidate = root / project / bug_id
        if candidate.exists():
            variant_dir = candidate
            checkout_root = root
            break
    if variant_dir is None or checkout_root is None:
        raise FileNotFoundError(f"Unable to resolve checkout for {project}/{bug_id} in {[str(root) for root in roots]}")

    env_python = existing_env_python(project, bug_id, env_root)
    if env_python is None:
        candidate_names = env_name_candidates(project, bug_id)
        env_python = env_root / candidate_names[0] / "bin" / "python"
        env_name = candidate_names[0]
    else:
        env_name = env_python.parent.parent.name

    variant_slug = f"{project}_{bug_id}"
    canonical_focal_method_path = test_gen_root / "focal_method" / f"{variant_slug}_focal_method.json"
    canonical_call_chain_path = test_gen_root / "call_chain" / f"{variant_slug}_call_chain.json"
    canonical_benchmark_metadata_path = test_gen_v2_root / "benchmark_metadata" / f"{variant_slug}_benchmark_metadata.json"
    focal_method_path = first_existing(
        focal_method_candidates(project, bug_id, test_gen_root),
        canonical_focal_method_path,
    )
    call_chain_path = first_existing(
        call_chain_candidates(project, bug_id, test_gen_root),
        canonical_call_chain_path,
    )
    benchmark_metadata_path = first_existing(
        metadata_candidates(project, bug_id, test_gen_v2_root),
        canonical_benchmark_metadata_path,
    )

    safe_test_slug = variant_slug.replace("-", "_")
    positive_record_path = test_gen_v2_root / "positive_test" / f"{variant_slug}_chain_1.jsonl"
    negative_record_path = test_gen_v2_root / "negative_test" / f"{variant_slug}_chain_1.jsonl"
    positive_test_path = test_gen_v2_root / "positive_test" / "tests" / f"test_{safe_test_slug}_chain_1_positive_v2.py"
    negative_test_path = test_gen_v2_root / "negative_test" / "tests" / f"test_{safe_test_slug}_chain_1_negative_v2.py"

    return BugContext(
        project=project,
        bug_id=bug_id,
        benchmark_bug_id=benchmark_bug_id,
        benchmark_root=benchmark_root,
        benchmark_dir=benchmark_dir,
        benchmark_selector=selector,
        benchmark_commands=commands,
        checkout_root=checkout_root,
        variant_dir=variant_dir,
        focal_checkout=variant_dir / "focal",
        fixed_checkout=variant_dir / "fixed",
        env_root=env_root,
        env_python=env_python,
        env_name=env_name,
        focal_method_path=focal_method_path,
        call_chain_path=call_chain_path,
        benchmark_metadata_path=benchmark_metadata_path,
        positive_record_path=positive_record_path,
        negative_record_path=negative_record_path,
        positive_test_path=positive_test_path,
        negative_test_path=negative_test_path,
    )
