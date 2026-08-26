from __future__ import annotations

import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tui
from source import parse_source


class FakeWindow:
    def __init__(self, *keys: int) -> None:
        self.keys = list(keys)

    def erase(self) -> None:
        pass

    def getmaxyx(self) -> tuple[int, int]:
        return (40, 200)

    def addnstr(self, *args) -> None:
        pass

    def refresh(self) -> None:
        pass

    def getch(self) -> int:
        return self.keys.pop(0)


class TuiKnowledgeTests(unittest.TestCase):
    def make_state(self) -> tui.State:
        state = tui.State()
        tui.select_source(state, "https://example.com/video?id=abc")
        return state

    def test_include_choice_is_kept_on_current_task(self) -> None:
        state = self.make_state()
        with patch("tui.put"):
            self.assertTrue(tui.choose_knowledge(FakeWindow(ord("y")), state))
        self.assertEqual(state.knowledge, "include")
        self.assertEqual(state.source.kind, "url")

    def test_exclude_choice_is_kept_on_current_task(self) -> None:
        state = self.make_state()
        with patch("tui.put"):
            self.assertTrue(tui.choose_knowledge(FakeWindow(ord("n")), state))
        self.assertEqual(state.knowledge, "exclude")

    def test_cancel_clears_task_without_running_pipeline(self) -> None:
        state = self.make_state()
        with patch("tui.put"), patch("tui.run_pipeline") as run_pipeline:
            self.assertFalse(tui.choose_knowledge(FakeWindow(ord("c")), state))
            run_pipeline.assert_not_called()
        self.assertIsNone(state.source)
        self.assertEqual(state.view, "home")

    def test_url_selection_does_not_probe_before_knowledge_choice(self) -> None:
        state = tui.State()
        with patch("tui.probe_video") as probe:
            tui.select_source(state, "https://example.com/video?id=abc")
        probe.assert_not_called()
        self.assertEqual(state.source, parse_source("https://example.com/video?id=abc"))

    def test_native_picker_uses_osascript_arguments_and_returns_unicode_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            selected_path = Path(temp) / "中文 video.mkv"
            selected_path.write_bytes(b"fixture")
            completed = subprocess.CompletedProcess(
                ["osascript"], 0, f"{selected_path}\n", ""
            )
            with patch("tui.shutil.which", return_value="/usr/bin/osascript"), patch(
                "tui.subprocess.run", return_value=completed
            ) as run:
                selected, error = tui.choose_video_file()
            self.assertEqual(selected, selected_path.resolve())
            self.assertIsNone(error)
            command = run.call_args.args[0]
            self.assertEqual(command[:2], ["/usr/bin/osascript", "-e"])
            self.assertIn("POSIX path", command[2])

    def test_native_picker_cancel_returns_home_safe_result(self) -> None:
        completed = subprocess.CompletedProcess(
            ["osascript"], 1, "", "User canceled.\n"
        )
        with patch("tui.shutil.which", return_value="/usr/bin/osascript"), patch(
            "tui.subprocess.run", return_value=completed
        ):
            selected, error = tui.choose_video_file()
        self.assertIsNone(selected)
        self.assertIsNone(error)

    def test_stop_process_targets_pipeline_process_group(self) -> None:
        class Process:
            pid = 1234

            def terminate(self) -> None:
                raise AssertionError("process-group stop should be used")

            def kill(self) -> None:
                raise AssertionError("process-group stop should be used")

        with patch("tui.os.killpg") as killpg:
            tui._stop_process(Process())
        killpg.assert_called_once_with(1234, signal.SIGTERM)

    def test_cli_knowledge_argument_is_strictly_parsed(self) -> None:
        args = tui.parse_args(["https://example.com/video", "--knowledge", "include"])
        self.assertEqual(args.knowledge, "include")
        with self.assertRaises(SystemExit):
            tui.parse_args(["https://example.com/video", "--knowledge", "maybe"])


if __name__ == "__main__":
    unittest.main()
