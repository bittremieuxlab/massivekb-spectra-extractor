"""Public-release packaging, schema parity, and portability checks."""

from __future__ import annotations

import json
import re
from pathlib import Path

import massivekb_extractor

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_site_specific_slurm_artifacts() -> None:
    assert not (REPO_ROOT / "scripts" / "run_slurm.sbatch").exists()
    nf_cfg = (REPO_ROOT / "nextflow.config").read_text(encoding="utf-8")
    assert "executor = 'slurm'" not in nf_cfg
    assert "slurm {" not in nf_cfg
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "run_slurm.sbatch" not in readme


def test_nextflow_config_schema_and_help_parameter_parity() -> None:
    schema = json.loads(
        (REPO_ROOT / "nextflow_schema.json").read_text(encoding="utf-8")
    )
    schema_params: dict[str, object] = {}
    for section in schema["$defs"].values():
        for name, spec in section["properties"].items():
            schema_params[name] = spec.get("default")

    nf_cfg = (REPO_ROOT / "nextflow.config").read_text(encoding="utf-8")
    params_match = re.search(r"params\s*\{(.*?)\n\}", nf_cfg, re.DOTALL)
    assert params_match is not None
    cfg_params: dict[str, str] = {}
    for line in params_match.group(1).splitlines():
        m = re.match(r"\s*([a-zA-Z0-9_]+)\s*=\s*(.+)", line)
        if m:
            cfg_params[m.group(1)] = m.group(2).strip()

    assert set(cfg_params) == set(schema_params)
    for name, raw_val in cfg_params.items():
        cfg_norm = raw_val.strip("'\"")
        sval = schema_params[name]
        if isinstance(sval, bool):
            sch_norm = str(sval).lower()
        elif sval is None:
            sch_norm = "null"
        else:
            sch_norm = str(sval)
        assert cfg_norm == sch_norm, (
            f"Default mismatch for {name}: config={raw_val} schema={sval!r}"
        )

    help_text = (REPO_ROOT / "main.nf").read_text(encoding="utf-8")
    help_section = help_text.split("def logCompletionSummary")[0]
    help_params = set(re.findall(r"--([a-z0-9_]+)", help_section))
    assert set(cfg_params) - {"help"} == help_params


def test_package_typing_marker_and_public_exports() -> None:
    pkg_dir = Path(massivekb_extractor.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()
    for name in massivekb_extractor.__all__:
        assert hasattr(massivekb_extractor, name)


def test_base_config_enables_default_retry_strategy() -> None:
    base_cfg = (REPO_ROOT / "conf" / "base.config").read_text(encoding="utf-8")
    assert "errorStrategy" in base_cfg
    assert "maxRetries" in base_cfg


def test_dockerfile_copy_from_has_no_arg_expansion_and_valid_stages() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    defined_stages: set[str] = set()
    copy_from_refs: list[str] = []

    for raw_line in dockerfile.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        from_match = re.match(
            r"(?i)^FROM\s+\S+(?:\s+AS\s+([A-Za-z0-9_.-]+))?\s*$",
            line,
        )
        if from_match and from_match.group(1):
            defined_stages.add(from_match.group(1).lower())
            continue
        copy_match = re.match(r"(?i)^COPY\b.*--from=(\S+)", line)
        if copy_match:
            ref = copy_match.group(1)
            assert "$" not in ref, (
                f"Docker COPY --from does not expand build ARGs: {line!r}"
            )
            copy_from_refs.append(ref)

    assert copy_from_refs, "Expected multi-stage COPY --from in Dockerfile"
    for ref in copy_from_refs:
        if "/" not in ref and ":" not in ref and "@" not in ref:
            assert ref.lower() in defined_stages, (
                f"COPY --from={ref!r} references undefined stage "
                f"(defined: {sorted(defined_stages)})"
            )


def test_task_id_schema_pattern_accepts_single_and_multi_and_rejects_bad() -> (
    None
):
    schema = json.loads(
        (REPO_ROOT / "nextflow_schema.json").read_text(encoding="utf-8")
    )
    tid_spec = schema["$defs"]["input_output_options"]["properties"]["task_id"]
    pattern = re.compile(tid_spec["pattern"])
    for valid in ("abc123", "id1,id2", "id1, id2, id3", "a_1-2.3, b_4"):
        assert pattern.fullmatch(valid), f"Expected valid match for {valid!r}"
    for invalid in (
        "",
        "   ",
        "id1,",
        ",id1",
        "id1,,id2",
        "../bad",
        "id1,../bad",
        "id1, has space",
    ):
        assert not pattern.fullmatch(invalid), (
            f"Expected rejection for {invalid!r}"
        )
    assert set(tid_spec["type"]) == {"string", "array", "null"}
    assert "items" in tid_spec


def test_publish_dir_default_stem_consistent_across_nextflow_files() -> None:
    modules_cfg = (REPO_ROOT / "conf" / "modules.config").read_text(
        encoding="utf-8"
    )
    assert "results_${params.task_id ?: 'local'}" not in modules_cfg
    assert "COMBINE_METADATA" in modules_cfg
    assert "combine_metadata_stats.json" in modules_cfg

    main_nf = (REPO_ROOT / "main.nf").read_text(encoding="utf-8")
    assert "resolveDefaultTaskStem" in main_nf

    wf_nf = (REPO_ROOT / "workflows" / "massivekb_extract.nf").read_text(
        encoding="utf-8"
    )
    assert "def resolveDefaultTaskStem(" in wf_nf
    assert "def parseTaskIds(" in wf_nf
    assert "def parseMetadataTsvs(" in wf_nf
    # Integer CLI/YAML task IDs (e.g. --task_id 12345) must be accepted, and
    # literal metadata paths must use glob: false + isFile().
    assert "instanceof Long" in wf_nf
    assert "glob: false" in wf_nf
    assert "isFile()" in wf_nf

    combine_nf = (
        REPO_ROOT / "modules" / "local" / "combine_metadata" / "main.nf"
    ).read_text(encoding="utf-8")
    # Safe printf format string (prevents % in filenames breaking stub) and
    # --source-label= (prevents leading-dash filenames breaking argparse).
    assert "printf '%s\\\\n'" in combine_nf
    assert "--source-label=" in combine_nf
