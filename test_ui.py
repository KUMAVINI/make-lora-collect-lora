"""Exercise each view without accessing training files or starting a worker."""

import ast
import tempfile
from pathlib import Path
from unittest.mock import patch

import app
import i18n
from project import MODES, read


def test_ui():
    for values in i18n.MESSAGES.values():
        assert len(values) == len(i18n.LANGS) and all(values)
        assert len({v.count("{}") for v in values}) == 1
    for name in ("app", "project", "train", "anima", "models"):
        tree = ast.parse(Path(__file__).with_name(name + ".py").read_text("utf8"))
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "tr":
                key = call.args[0]
                if isinstance(key, ast.Constant):
                    assert i18n.MESSAGES[key.value][0].count("{}") == len(call.args) - 1, key.value

    with tempfile.TemporaryDirectory() as td, patch.object(app, "SETTINGS", Path(td) / "settings.json"):
        r = app.App()
        r.withdraw()
        try:
            for code in i18n.LANGS:
                r.translate(code)
                for mode in MODES:
                    r.switch(mode)
                    r.update_idletasks()
                    assert r.start_btn["text"].startswith(i18n.tr("start"))
                    assert r.length["text"] == i18n.tr("length" if mode == "llm" else "size")
                    assert r.tabs[mode]["fg"] == app.MINT
                    if mode == "llm":
                        before = r.vars["model"].get()
                        r.hub()
                        r.update_idletasks()
                        r.grab_current().destroy()
                        assert r.vars["model"].get() == before
                    r.vars["rank"].set("19")
                    r.toggle()
                    r.update_idletasks()
                    assert r.advanced and r.extras.winfo_manager() == "pack"
                    r.toggle()
                    assert not r.advanced and r.vars["rank"].get() == "19"
                    assert not r.extras.winfo_manager()
                    r.vars["name"].set(mode + " Alpha")
                    assert r.start_btn.winfo_reqwidth() + r.check_btn.winfo_reqwidth() < 420
                r.aux_settings()
                r.update_idletasks()
                r.grab_current().destroy()
            r.active = True
            r.messages.put("STEP 1/3 · epoch 1 · loss 1.25000")
            r.messages.put("STEP 2/3 · epoch 1 · loss 0.80000")
            r.poll()
            r.translate("en")
            assert r.metrics[-1]["text"] == "0.80000" and r.percent["text"] == "67%"
            assert r.vars["name"].get() == "anima Alpha"
            assert r.start_btn["state"] == "disabled"
            assert read(app.SETTINGS)["language"] == "en"
            r.messages.put(0)
            r.poll()
            assert r.state["text"] == "Saved"
        finally:
            r.destroy()


if __name__ == "__main__":
    test_ui()
    print("UI OK")
