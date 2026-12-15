"""Isolated smoke test: no PaddleOCR or Ollama required."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import async_batches as module


def test_batch_responses(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "STORE", tmp_path)
    monkeypatch.setattr(module, "DB", tmp_path / "jobs.sqlite3")
    module.init_store()
    certificate = {
        "typeName": "Gambia Flag", "qualificationName": "(GM) Certificate Of Endorsement",
        "expiration": "DateLimit", "category": "CERTIFICATE", "traningDate": "2025-08-01",
        "expireDate": "2028-12-07", "licenseNumber": "EXAMPLE-ONLY",
    }
    monkeypatch.setattr(module, "_processor", lambda name, blob: {
        "success": True, "data": [certificate], "processing": {"page_count": 2},
    })
    app = FastAPI()
    app.include_router(module.router)
    client = TestClient(app)
    base = module.router.prefix
    create = client.post(base + "/batches", files=[
        ("files", ("GAMBIA COE.pdf", b"%PDF-\n")),
        ("files", ("GAMBIA GMDSS.pdf", b"%PDF-\n")),
    ])
    assert create.status_code == 202, create.text
    batch = create.json()
    bid = batch["batchId"]
    names = ["GAMBIA COE.pdf", "GAMBIA GMDSS.pdf"]
    ids = [item["fileId"] for item in batch["files"]]
    assert bid and len(set(ids)) == 2 and all(ids)
    assert batch == {
        "success": True, "batchId": bid, "status": "QUEUED", "totalFiles": 2,
        "message": "Certificates accepted for processing",
        "files": [{"fileId": i, "filename": n, "status": "QUEUED"} for i, n in zip(ids, names)],
    }
    url = base + f"/batches/{bid}/results"
    queued = client.get(url).json()
    assert queued["summary"]["queued"] == 2 and queued["data"] == []
    assert module.run_next_job()
    partial = client.get(url).json()
    assert partial["status"] == "PROCESSING" and partial["summary"]["progress"] == 50
    assert partial["data"][0]["fileId"] == ids[0]
    assert module.run_next_job()
    completed = client.get(base + f"/batches/{bid}").json()
    assert completed["status"] == "COMPLETED" and completed["completed_documents"] == 2
    for row in completed["documents"]:
        response = client.get(base + "/results/" + row["result_id"])
        assert response.status_code == 200
        payload = response.json()
        assert payload["extractedData"]["filename"] == row["filename"]
        assert payload["extractedData"]["data"][0]["qualificationName"]
    assert client.get(base + "/batches/not-found").status_code == 404
    assert client.get(url).json() == {
        "success": True, "batchId": bid, "status": "COMPLETED",
        "summary": {"total": 2, "queued": 0, "processing": 0, "completed": 2,
                    "failed": 0, "progress": 100},
        "data": [{"fileId": i, "filename": n, **certificate} for i, n in zip(ids, names)],
    }
    assert client.get(base + "/batches/not-found/results").status_code == 404

    failed = client.post(base + "/batches", files={"files": ("bad.pdf", b"%PDF-")}).json()
    job = module._claim_job()
    failure_url = base + "/batches/" + failed["batchId"] + "/results"
    assert client.get(failure_url).json()["summary"]["processing"] == 1
    module._finish_job(job, {"success": False, "error": "Unreadable"})
    result = client.get(failure_url).json()
    assert result["status"] == "FINISHED_WITH_ERRORS" and not result["success"]
    assert result["summary"]["failed"] == 1 and result["summary"]["progress"] == 100
    assert result["errors"][0]["fileId"] == failed["files"][0]["fileId"]
