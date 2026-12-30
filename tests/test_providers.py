import json
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import grace
from grace.cli import main
from grace.demo import DOLLARS, fixtures
from grace.menu import MATCH, Menu, normalize_menu
from grace.store import dump

SENTINEL = "not-an-actual-key-48922"
PRIVATE = "private-input-never-print-49371"


@pytest.fixture
def server():
    calls = []
    responses = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            content = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers["Authorization"], content))
            status, response = responses.pop(0)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = threading.Thread(
            target=http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}/custom/v1/", calls, responses
        finally:
            http.shutdown()
            thread.join()


def response(value, finish="stop", refusal=None):
    return (
        200,
        json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": finish,
                        "message": {"content": json.dumps(value), "refusal": refusal},
                    }
                ]
            }
        ).encode(),
    )


def test_live_adapter_wire_contract_against_stub(server, monkeypatch, capsys, tmp_path):
    root, calls, responses = server
    pairs = fixtures()
    responses.extend(response(expected) for _, expected in pairs)
    monkeypatch.setenv("OPENAI_API_KEY", SENTINEL)
    monkeypatch.setenv("GRACE_MODEL", "synthetic-stub")
    monkeypatch.setenv("OPENAI_BASE_URL", root)
    db = tmp_path / "http.db"
    assert main(["demo", "--provider", "live", "--db", str(db)]) == 0
    assert len(calls) == len(pairs) == 8
    for (path, auth, request), (raw, _) in zip(calls, pairs, strict=True):
        assert path == "/custom/v1/chat/completions" and auth == "Bearer " + SENTINEL
        assert request["model"] == "synthetic-stub"
        assert request["response_format"] == {"type": "json_object"}
        system, user = request["messages"]
        assert normalize_menu.contract.instructions in system["content"]
        assert dump(Menu.model_json_schema()) in system["content"]
        assert json.loads(user["content"]) == raw
        assert SENTINEL not in dump(request)
    assert SENTINEL.encode() not in db.read_bytes()
    output = capsys.readouterr()
    assert SENTINEL not in output.out + output.err
    assert "model_calls=8" in output.out
    assert "fixture" not in output.out
    monkeypatch.delenv("OPENAI_API_KEY")
    with closing(normalize_menu.bind(db=db, match=MATCH)) as fn:
        assert fn(DOLLARS.probe[0]).model_dump() == DOLLARS.probe[1]
        assert fn.last.provider_calls == 0


@pytest.mark.parametrize(
    "reply",
    [
        (401, (SENTINEL + PRIVATE).encode()),
        (307, b"redirect"),
        (200, b"[invalid JSON"),
        (200, b'{"choices":[]}'),
        response(DOLLARS.probe[1], "length"),
        response(DOLLARS.probe[1], refusal=PRIVATE),
        response({"__rejected__": True}),
        response({"items": [{"name": PRIVATE, "id": "0", "price_cents": "5"}]}),
        response({"items": [{"name": PRIVATE, "id": "0", "price_cents": True}]}),
        response({"items": [], "extra": PRIVATE}),
        response({"items": [{"name": PRIVATE, "id": "0", "price_cents": 5, "unknown": False}]}),
    ],
)
def test_provider_errors_are_sanitized_and_do_not_train(server, reply, tmp_path, caplog, capsys):
    root, calls, responses = server
    responses.append(reply)
    provider = grace.OpenAICompatible(model="stub", base_url=root, api_key=SENTINEL)
    db = tmp_path / "bad.db"
    with closing(normalize_menu.bind(db=db, match=MATCH, provider=provider, retries=0)) as fn:
        with pytest.raises(grace.TeacherError) as exc:
            fn(
                {
                    "currency": "USD",
                    "unit": "dollars",
                    "items": [{"sku": PRIVATE, "title": "item", "price": "0"}],
                }
            )
        assert fn.last.model_calls == 1 and fn.last.route == "error"
        assert len(calls) == 1 and fn.inspect()["formats"] == []
        output = capsys.readouterr()
        for secret in (PRIVATE, SENTINEL):
            assert secret not in (
                str(exc.value)
                + repr(provider)
                + caplog.text
                + output.out
                + output.err
                + repr(fn.last)
            )
            assert secret.encode() not in db.read_bytes()


def test_live_requires_configuration(monkeypatch, tmp_path, capsys):
    for var in ("GRACE_MODEL", "OPENAI_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    assert main(["demo", "--provider", "live", "--db", str(tmp_path / "test.db")]) == 2
    assert "GRACE_MODEL" in capsys.readouterr().err
    with pytest.raises(ValueError):
        grace.OpenAICompatible(model="never")
    with pytest.raises(ValueError):
        grace.OpenAICompatible(model="never", base_url="http://server.invalid", api_key=SENTINEL)


def test_custom_throwing_teacher_has_no_diagnostic_leak():
    class Throws:
        def infer(self, task, raw):
            raise RuntimeError(SENTINEL, raw)

    with closing(normalize_menu.bind(db=":memory:", provider=Throws())) as fn:
        with pytest.raises(grace.TeacherError) as exc:
            fn({"field": PRIVATE})
        assert SENTINEL not in str(exc.value) and PRIVATE not in str(exc.value)


def test_native_scalar_contract_uses_a_json_envelope(server):
    from tests.test_generic import key

    url, calls, replies = server
    replies.extend([response({"value": "east"}), response({"value": "bad", "extra": 1})])
    with closing(
        key.bind(
            db=":memory:", provider=grace.OpenAICompatible(base_url=url, model="test"), retries=0
        )
    ) as fn:
        assert fn(" EAST ") == "east"
        assert calls[0][1] is None
        assert json.loads(calls[0][2]["messages"][1]["content"]) == " EAST "
        assert '"value"' in calls[0][2]["messages"][0]["content"]
        with pytest.raises(grace.TeacherError):
            fn(" Bad ")


@pytest.mark.parametrize(
    "bad",
    [
        (408, b"timeout"),
        (429, b"slow down"),
        (503, b"internal"),
        (200, b"[invalid"),
        response({"wrong": True}),
        response({"value": "bad"}, "length"),
        response({"label": 9}),
        response({"label": "x", "surprise": True}),
    ],
)
def test_parameterized_prompt_retries_one_time_and_records_only_valid_result(
    bad, server, monkeypatch, caplog
):
    from grace.report import stats

    monkeypatch.setattr("grace.providers.sleep", lambda delay: None)
    url, calls, replies = server
    replies.extend([bad, response({"label": "good"})])
    with closing(
        grace.prompt(
            "Trim the name.",
            name="clean",
            inputs={"record": dict, "region": str},
            output={"label": str},
            match=("region",),
            db=":memory:",
            provider=grace.OpenAICompatible(model="test", base_url=url, api_key=SENTINEL),
        )
    ) as fn:
        assert fn(record={"title": " good "}, region="en") == {"label": "good"}
        assert fn.last.model_calls == fn.last.provider_calls == len(calls) == 2
        assert fn.last.retries == 1 and fn.last.route == "teacher"
        assert fn.inspect()["formats"][0]["samples"] == {"live/discovery": 1}
        assert "Retry the original task" in calls[1][2]["messages"][0]["content"]
        assert "Retry" not in fn.contract.instructions
        for _, _, request in calls:
            system, user = request["messages"]
            assert dump(fn.contract.input_schema) in system["content"]
            assert dump(fn.contract.schema) in system["content"]
            assert json.loads(user["content"]) == {"record": {"title": " good "}, "region": "en"}
        with fn.store.transaction() as db:
            row = stats(db)[0]
            assert (row["requests"], row["retries"], row["model_calls"], row["errors"]) == (
                1,
                1,
                2,
                0,
            )
        assert SENTINEL not in caplog.text + repr(fn.last)


@pytest.mark.parametrize(
    "bad",
    [
        (401, b"bad credentials"),
        (403, b"forbidden"),
        (400, b"bad parameters"),
        (307, b"redirect"),
        response({"__rejected__": True}),
        response({}, refusal="refused"),
        response({}, "content_filter"),
    ],
)
def test_rejections_are_terminal_even_with_retry_budget(bad, server):
    url, calls, replies = server
    replies.extend([bad, response(DOLLARS.probe[1])])
    with closing(
        normalize_menu.bind(
            db=":memory:", provider=grace.OpenAICompatible(model="test", base_url=url), retries=3
        )
    ) as fn:
        with pytest.raises(grace.TeacherError):
            fn(DOLLARS.probe[0])
        assert len(calls) == fn.last.provider_calls == 1
        assert fn.inspect()["formats"] == []


def test_retry_budget_is_bounded_and_attempts_cannot_mutate_one_another(monkeypatch):
    from grace.report import stats

    delays = []
    monkeypatch.setattr("grace.providers.sleep", delays.append)
    seen = []

    class Broken:
        def infer(self, task, raw):
            seen.append((raw.copy(), bool(task.schema)))
            raw.clear()
            task.schema.clear()
            raise TimeoutError(SENTINEL)

    with closing(normalize_menu.bind(db=":memory:", provider=Broken(), retries=3)) as fn:
        with pytest.raises(grace.TeacherError) as err:
            fn({"name": PRIVATE})
        assert seen == [({"name": PRIVATE}, True)] * 4
        assert fn.last.provider_calls == 4 and fn.last.retries == 3
        assert delays == [0.1, 0.2, 0.4]
        assert SENTINEL not in str(err.value) + repr(fn.last)
        with fn.store.transaction() as db:
            row = stats(db)[0]
            assert row["errors"] == 1 and row["provider_calls"] == 4 and row["retries"] == 3
        assert fn.inspect()["formats"] == []
