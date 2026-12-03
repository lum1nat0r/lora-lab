import json
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lora_lab.analyze.agreement import calibration
from lora_lab.analyze.report import build_report, samples_from_store
from lora_lab.analyze.stats import paired_difference
from lora_lab.db import Store
from lora_lab.experiment import load_api, manifest
from lora_lab.grid import expand
from lora_lab.runner import build_prompt
from lora_lab.scorers.identity import Calibration, IdentityScorer, SubjectReferences
from lora_lab.scorers.run import score_selection
from lora_lab.scorers.vlm import VLMJudge, VLMSettings
from lora_lab.web.app import create_app


def _add_image(store, project, run_id, job, api):
    prompt, digest = build_prompt(job, project, api)
    job_id = store.add_job(run_id, digest, job, prompt)
    path = f"images/{run_id}/frame.png"
    target = project.data_dir / path
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32)).save(target)
    store.add_image(job_id, 0, "frame.png", "", "output", path, None, 32, 32, 1)
    store.set_status(job_id, "done")
    store.commit()
    return store.images_for_run(run_id)[0]["id"]


def test_runs_freeze_scenarios_and_reject_incompatible_render_pairs(project, tmp_path):
    original = project.model_copy(deep=True, update={"data_dir": tmp_path, "db_path": tmp_path / "db"})
    _, api = load_api(original, None)
    job = expand(original.grid, original.scenario_list(), original.subjects)[0]
    scenario = original.scenarios[job.scenario]
    changed = original.model_copy(deep=True)
    changed.scenarios[job.scenario].prompt += " Purple background."
    changed.scenarios[job.scenario].attributes[0].question = "Changed question?"
    snapshot = manifest(original, api)
    with Store(original.db_path) as store:
        legacy = store.upsert_run("legacy", "unknown", "fast", {})
        assert store.run_manifest(legacy) is None
        old = store.open_experiment("experiment", snapshot)
        assert store.open_experiment("experiment", snapshot) == old
        new_snapshot = manifest(changed, api)
        new = store.open_experiment("experiment", new_snapshot)
        assert new != old and store.open_experiment("experiment", new_snapshot) == new
        with pytest.raises(ValueError, match="different or unknown inputs"):
            store.open_experiment("experiment", new_snapshot, explicit=True)
        assert store.run_manifest(old) == snapshot
        old_image = _add_image(store, original, old, job, api)
        new_image = _add_image(store, changed, new, replace(job, lora_id="another"), api)
        for image in (old_image, new_image):
            store.add_score(image, "health", "v1", "quality", 0.5)
        assert paired_difference(samples_from_store(store, old), samples_from_store(store, new)) is None
        assert build_report(store, bootstrap=10)["legacy_scores"] == 2
    page = TestClient(create_app(changed)).get("/label", params={"run": "experiment"})
    assert scenario.attributes[0].question in page.text
    assert "Changed question?" not in page.text


def test_frozen_checklist_judge_retry_and_latest_value_matches_metadata(project, tmp_path):
    original = project.model_copy(deep=True, update={"data_dir": tmp_path, "db_path": tmp_path / "db"})
    _, api = load_api(original, None)
    job = expand(original.grid, original.scenario_list(), original.subjects)[0]
    attr = original.scenarios[job.scenario].attributes[0]
    calls = []
    snapshot = manifest(original, api)

    def reply(request):
        body = json.loads(request.content)
        text = body["messages"][-1]["content"][0]["text"]
        if attr.id in text and attr.question in text:
            calls.append(body["model"])
            if len(calls) == 1:
                return httpx.Response(200, json={"choices": []})
            content = json.dumps({a.id: body["model"] == "A" for a in original.scenarios[job.scenario].attributes})
        else:
            content = "{}"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with Store(original.db_path) as store, httpx.Client(transport=httpx.MockTransport(reply)) as client:
        run = store.open_experiment("experiment", snapshot)
        image_id = _add_image(store, original, run, job, api)
        store.set_labels(image_id, {attr.id: True})
        changed = original.model_copy(deep=True)
        changed.scenarios[job.scenario].attributes[0].question = "Ignore this newer question?"
        for model, expected in (("A", None), ("A", 1.0), ("A", 1.0), ("B", 0.0), ("A", 1.0)):
            judge = VLMJudge(VLMSettings("http://fake/v1", model, api_key="do-not-persist"), client)
            score_selection(changed, store, store.images_for_run(run), judge=judge, identity=False,
                            skip_existing=True)
            row = store.scored_images(run)[0]
            meta = json.loads(row["adherence_meta"])
            assert row["adherence"] == expected
            assert meta["provenance"]["inputs"]["judge"]["model"] == model
            assert "do-not-persist" not in row["adherence_meta"]
            if expected is not None:
                assert bool(meta["passed"]) == bool(expected)
                assert calibration(store)["adherence"]["agreement"] == expected
        assert calls == ["A", "A", "B", "A"]


def test_identity_provenance_changes_with_reference_stand():
    earlier = SubjectReferences({"subject": [[1.0, 0.0]]})
    later = SubjectReferences({"subject": [[0.0, 1.0]]})
    assert (IdentityScorer(earlier, Calibration(), object()).provenance["references"]
            != IdentityScorer(later, Calibration(), object()).provenance["references"])
