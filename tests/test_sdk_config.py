"""海康 MVS SDK 路径解析、跨平台配置与优先级回归测试。"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.sdk_config import (
    MVS_SDK_ENV,
    inspect_mvs_sdk_path,
    load_saved_mvs_sdk_path,
    resolve_mvs_sdk_status,
    save_mvs_sdk_path,
    set_runtime_mvs_sdk_path,
)


def _create_fake_windows_sdk(root: Path) -> tuple[Path, Path]:
    py_dir = root / "Development" / "Samples" / "Python" / "MvImport"
    lib_dir = root / "Development" / "Libraries" / "win64"
    py_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)
    (py_dir / "MvCameraControl_class.py").write_text("# stub\n", encoding="utf-8")
    lib_file = lib_dir / "MvCameraControl.dll"
    lib_file.write_bytes(b"MZ")
    return py_dir, lib_file


def _create_fake_macos_sdk(root: Path) -> tuple[Path, Path]:
    py_dir = root / "Samples" / "Python" / "MvImport"
    lib_dir = root / "lib"
    py_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)
    (py_dir / "MvCameraControl_class.py").write_text("# stub\n", encoding="utf-8")
    lib_file = lib_dir / "libMvCameraControl.dylib"
    lib_file.write_bytes(b"macho")
    return py_dir, lib_file


class SdkConfigTests(unittest.TestCase):
    def tearDown(self) -> None:
        set_runtime_mvs_sdk_path(None)

    def test_inspect_windows_root_and_mvimport_subdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdk_root = Path(tmp) / "MVS"
            py_dir, lib_file = _create_fake_windows_sdk(sdk_root)

            status_root = inspect_mvs_sdk_path(sdk_root, system="Windows")
            self.assertTrue(status_root.available)
            self.assertEqual(Path(status_root.python_path), py_dir.resolve())
            self.assertEqual(Path(status_root.library_path), lib_file.resolve())

            # 用户直接选到 MvImport 目录时也应能向上回溯找到 DLL
            status_sub = inspect_mvs_sdk_path(py_dir, system="Windows")
            self.assertTrue(status_sub.available)
            self.assertEqual(Path(status_sub.python_path), py_dir.resolve())
            self.assertEqual(Path(status_sub.library_path), lib_file.resolve())

    def test_per_os_persistence_isolates_macos_and_windows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "local_settings.json"
            save_mvs_sdk_path("/Library/MVS_SDK", settings_path=settings_file, system="Darwin")
            save_mvs_sdk_path(r"E:\Custom\MVS", settings_path=settings_file, system="Windows")

            self.assertEqual(
                load_saved_mvs_sdk_path(settings_path=settings_file, system="Darwin"),
                "/Library/MVS_SDK",
            )
            self.assertEqual(
                load_saved_mvs_sdk_path(settings_path=settings_file, system="Windows"),
                r"E:\Custom\MVS",
            )
            self.assertIsNone(load_saved_mvs_sdk_path(settings_path=settings_file, system="Linux"))

    def test_priority_order_runtime_over_env_over_local_over_auto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            auto_sdk = base / "auto_mvs"
            local_sdk = base / "local_mvs"
            env_sdk = base / "env_mvs"
            runtime_sdk = base / "runtime_mvs"
            for folder in (auto_sdk, local_sdk, env_sdk, runtime_sdk):
                _create_fake_macos_sdk(folder)

            settings_file = base / "local_settings.json"

            # 4) 默认自动搜索
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(MVS_SDK_ENV, None)
                os.environ.pop("MVCAM_COMMON_RUNENV", None)
                st = resolve_mvs_sdk_status(
                    settings_path=settings_file,
                    system="Darwin",
                    candidates=[str(auto_sdk)],
                )
                self.assertTrue(st.available)
                self.assertEqual(st.source, "auto_detect")
                self.assertEqual(Path(st.resolved_root), auto_sdk.resolve())

                # 3) 本地配置覆盖自动搜索
                save_mvs_sdk_path(str(local_sdk), settings_path=settings_file, system="Darwin")
                st = resolve_mvs_sdk_status(
                    settings_path=settings_file,
                    system="Darwin",
                    candidates=[str(auto_sdk)],
                )
                self.assertEqual(st.source, "local_settings")
                self.assertEqual(Path(st.resolved_root), local_sdk.resolve())

                # 2) 环境变量覆盖本地配置
                os.environ[MVS_SDK_ENV] = str(env_sdk)
                st = resolve_mvs_sdk_status(
                    settings_path=settings_file,
                    system="Darwin",
                    candidates=[str(auto_sdk)],
                )
                self.assertEqual(st.source, "env")
                self.assertEqual(Path(st.resolved_root), env_sdk.resolve())

                # 1) 运行时显式路径最高优先级
                set_runtime_mvs_sdk_path(str(runtime_sdk))
                st = resolve_mvs_sdk_status(
                    settings_path=settings_file,
                    system="Darwin",
                    candidates=[str(auto_sdk)],
                )
                self.assertEqual(st.source, "runtime")
                self.assertEqual(Path(st.resolved_root), runtime_sdk.resolve())

    def test_invalid_saved_path_falls_back_to_auto_detect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            auto_sdk = base / "win_mvs"
            _create_fake_windows_sdk(auto_sdk)
            settings_file = base / "local_settings.json"
            save_mvs_sdk_path(str(base / "nonexistent"), settings_path=settings_file, system="Windows")

            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(MVS_SDK_ENV, None)
                os.environ.pop("MVCAM_COMMON_RUNENV", None)
                st = resolve_mvs_sdk_status(
                    settings_path=settings_file,
                    system="Windows",
                    candidates=[str(auto_sdk)],
                )
                self.assertTrue(st.available)
                self.assertEqual(st.source, "auto_detect")
                self.assertEqual(Path(st.resolved_root), auto_sdk.resolve())

    def test_default_candidates_cover_major_macos_and_windows_paths(self) -> None:
        from app.sdk_config import default_mvs_root_candidates

        mac_paths = default_mvs_root_candidates("Darwin")
        self.assertIn("/Library/MVS_SDK", mac_paths)
        self.assertIn("/Library/MVS", mac_paths)
        self.assertIn("/opt/MVS", mac_paths)

        win_paths = default_mvs_root_candidates("Windows")
        self.assertIn(r"C:\Program Files (x86)\MVS", win_paths)
        self.assertIn(r"C:\Program Files\MVS", win_paths)
        self.assertIn(r"D:\MVS", win_paths)
        self.assertIn(r"E:\MVS", win_paths)


if __name__ == "__main__":
    unittest.main()
