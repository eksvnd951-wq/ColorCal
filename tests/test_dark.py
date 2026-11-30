"""밤 사진(너무 어두운 사진) 가려내기·건너뛰기(dark.py)와 사진 폴더 정리(organize.py)를 가상 사진으로 검증."""
import csv
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from chartcal import dark, organize
from chartcal.pipeline import Settings, analyze, export, finalize

DEMO = Path(__file__).resolve().parents[1] / "samples" / "demo_timelapse"


def _save(path, value, when=None, size=(640, 480), bright_spot=False):
    """밝기 value(0–255)인 사진. bright_spot이면 한 귀퉁이에 밝은 점(밤의 조명)."""
    rng = np.random.default_rng(0)
    a = np.clip(rng.normal(value, max(value * 0.3, 0.5), (size[1], size[0], 3)), 0, 255).astype(np.uint8)
    if bright_spot:
        a[:20, :20] = 230
    im = Image.fromarray(a)
    ex = Image.Exif()
    if when:
        ex[306] = when
    im.save(path, quality=92, exif=ex.tobytes())


def test_brightness_separates_night_from_day(tmp_path):
    """밤(평균 0–5, 조명 점이 있어도)과 낮(−2 EV로 어둡게 찍은 평균 30 포함)을 가른다."""
    for name, v, spot in (("night", 0.5, False), ("dusk", 4.5, True), ("day_dim", 30, False), ("day", 110, False)):
        _save(tmp_path / f"{name}.jpg", v, bright_spot=spot)
    b = {p.stem: dark.brightness(dark.preview(p)) for p in tmp_path.glob("*.jpg")}
    assert b["night"] < 2 and b["dusk"] < dark.DARK_MEAN < b["day_dim"] < b["day"]
    assert dark.is_dark(tmp_path / "dusk.jpg") and not dark.is_dark(tmp_path / "day_dim.jpg")


def _folder(tmp_path):
    """낮 1장 + 밤 2장, 사진마다 JPG와 RAW(가짜)가 한 쌍 + 사진이 아닌 파일."""
    _save(tmp_path / "a1.jpg", 80, "2026:11:10 12:00:00")
    _save(tmp_path / "a2.jpg", 0.5, "2026:11:10 22:00:00")
    _save(tmp_path / "a3.jpg", 0.3, "2026:11:11 02:00:00")
    for stem in ("a1", "a2", "a3"):
        (tmp_path / f"{stem}.ORF").write_bytes(b"raw sensor data")       # 밝기는 JPG로 잰다 (RAW를 열지 않음)
    (tmp_path / "notes.txt").write_text("keep")
    return sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))


def _tree(root):
    return sorted(str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*") if p.is_file())


def test_night_only_moves_pairs_and_undo_restores(tmp_path):
    """밤 사진만 옮길 때(--no-split): 같은 이름의 RAW까지 _night로 (먼저 보여 주기만 할 수 있음), 되돌리면 원래대로."""
    before = _folder(tmp_path)
    msgs = []
    info, moved = organize.organize(tmp_path, apply=False, split=False, log=msgs.append)
    assert (info["night"], info["photos"], moved) == (2, 3, 0)
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == before      # 보여 주기만
    assert "밤 사진 2장 / 전체 3장" in msgs[0] and "22~2시대" in msgs[0]
    assert organize.organize(tmp_path, apply=True, split=False, log=msgs.append)[1] == 4
    assert _tree(tmp_path) == ["_night/a2.ORF", "_night/a2.jpg", "_night/a3.ORF", "_night/a3.jpg", "_sorted.csv",
                               "a1.ORF", "a1.jpg", "notes.txt"]
    with open(tmp_path / "_sorted.csv", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["file"] for r in rows} == {"a2.ORF", "a2.jpg", "a3.ORF", "a3.jpg"} and {r["moved_to"] for r in rows} == {"_night"}
    assert organize.organize(tmp_path, apply=True, split=False, log=msgs.append)[1] == 0     # 다시 돌려도 그대로
    assert organize.undo(tmp_path, log=msgs.append) == 4
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == before


def test_night_and_type_split_and_undo(tmp_path):
    """한 번에 정리: 낮 사진은 ORF·JPG 폴더로, 밤 사진은 _night/ORF·_night/JPG로. 잎높이.csv는 RAW 폴더로 함께.
    사진이 아닌 파일은 그대로. 되돌리면 원래대로이고 빈 폴더·기록은 지운다."""
    before = _folder(tmp_path)
    (tmp_path / "잎높이.csv").write_text("x")
    before = sorted(before + ["잎높이.csv"])
    msgs = []
    info, moved = organize.organize(tmp_path, apply=True, log=msgs.append)
    assert info["split"] and info["kinds"] == ["JPG", "ORF"] and moved == 7
    assert _tree(tmp_path) == ["JPG/a1.jpg", "ORF/a1.ORF", "ORF/잎높이.csv", "_night/JPG/a2.jpg", "_night/JPG/a3.jpg",
                               "_night/ORF/a2.ORF", "_night/ORF/a3.ORF", "_sorted.csv", "notes.txt"]
    assert organize.organize(tmp_path, apply=True, log=msgs.append)[1] == 0                 # 다시 돌려도 그대로
    _save(tmp_path / "a4.jpg", 70, "2026:11:11 12:00:00")                                   # 나중에 더한 사진도 같은 자리로
    (tmp_path / "a4.ORF").write_bytes(b"raw")
    assert organize.organize(tmp_path, apply=True, log=msgs.append)[1] == 2
    assert (tmp_path / "JPG" / "a4.jpg").exists() and (tmp_path / "ORF" / "a4.ORF").exists()
    (tmp_path / "ORF" / "_calibrated").mkdir()                                              # 보정 결과 폴더는 건드리지 않음
    (tmp_path / "ORF" / "_calibrated" / "report.csv").write_text("r")
    assert organize.undo(tmp_path, log=msgs.append) == 9
    assert {p.name for p in tmp_path.iterdir()} == {"a1.jpg", "a1.ORF", "a2.jpg", "a2.ORF", "a3.jpg", "a3.ORF", "a4.jpg",
                                                    "a4.ORF", "notes.txt", "잎높이.csv", "ORF"}
    assert (tmp_path / "ORF" / "_calibrated" / "report.csv").exists()


def test_existing_mixed_night_folder_is_split_by_type(tmp_path):
    """예전에 밤 사진만 옮겨 _night에 ORF·JPG가 섞여 있는 폴더: 종류별로 나누고, 예전 기록(_moved.csv)은 그대로."""
    _folder(tmp_path)
    organize.organize(tmp_path, apply=True, split=False, log=lambda m: None)
    (tmp_path / "_night" / "_moved.csv").write_text("old log")
    info, moved = organize.organize(tmp_path, apply=True, log=lambda m: None)
    assert info["night"] == 0 and moved == 6
    assert _tree(tmp_path) == ["JPG/a1.jpg", "ORF/a1.ORF", "_night/JPG/a2.jpg", "_night/JPG/a3.jpg", "_night/ORF/a2.ORF",
                               "_night/ORF/a3.ORF", "_night/_moved.csv", "_sorted.csv", "notes.txt"]


def test_single_type_folder_is_not_split(tmp_path):
    """JPG만 있는 폴더는 종류별로 나누지 않는다 (밤 사진은 옮김)."""
    _save(tmp_path / "d.jpg", 90)
    _save(tmp_path / "n.jpg", 0.4)
    msgs = []
    info, moved = organize.organize(tmp_path, apply=True, log=msgs.append)
    assert not info["split"] and moved == 1 and any("종류가 하나뿐" in m for m in msgs)
    assert _tree(tmp_path) == ["_night/n.jpg", "_sorted.csv", "d.jpg"]


def test_never_overwrites(tmp_path):
    _save(tmp_path / "n1.jpg", 0.5)
    (tmp_path / dark.NIGHT_DIR).mkdir()
    (tmp_path / dark.NIGHT_DIR / "n1.jpg").write_bytes(b"older copy")
    msgs = []
    assert organize.organize(tmp_path, apply=True, log=msgs.append)[1] == 0
    assert (tmp_path / "n1.jpg").exists() and (tmp_path / dark.NIGHT_DIR / "n1.jpg").read_bytes() == b"older copy"
    assert any("이미 있음" in m for m in msgs)


def test_photo_folder_finds_the_type_subfolder(tmp_path):
    """종류별로 정리한 폴더를 보정에 넣으면 그 안의 RAW 폴더(JPG를 쓰라고 하면 JPG 폴더)를 읽는다.
    사진이 바로 들어 있는 폴더는 그대로."""
    from chartcal.pipeline import list_images
    _folder(tmp_path)
    assert organize.photo_folder(tmp_path) == tmp_path
    organize.organize(tmp_path, apply=True, log=lambda m: None)
    assert organize.photo_folder(tmp_path) == tmp_path / "ORF"
    assert organize.photo_folder(tmp_path, prefer_raw=False) == tmp_path / "JPG"
    assert [p.name for p in list_images(organize.photo_folder(tmp_path, prefer_raw=False))] == ["a1.jpg"]
    assert organize.photo_folder(tmp_path / "ORF") == tmp_path / "ORF"
    assert organize.photo_folder(tmp_path / "없는폴더") == tmp_path / "없는폴더"


def test_pipeline_skips_night_photos(tmp_path):
    """밤 사진은 읽지 않고 건너뛴다: 보정값을 빌리지 않고, 저장하지 않고, 표에는 status = dark로 남는다.
    --keep-dark(skip_dark=False)면 예전처럼 차트 미검출 → 이웃 보정."""
    for i in (0, 1, 2):
        shutil.copy(DEMO / f"demo_0{i}.jpg", tmp_path / f"day_{i}.jpg")
    _save(tmp_path / "night_a.jpg", 0.4, "2026:11:10 23:00:00", size=(800, 600))
    _save(tmp_path / "night_b.jpg", 0.4, "2026:11:11 02:00:00", size=(800, 600))
    s = Settings(plant=True, n_plants=3)
    frames = analyze(tmp_path, s)
    kind, _ = finalize(frames, s)
    night = [f for f in frames if f.name.startswith("night")]
    day = [f for f in frames if f.name.startswith("day")]
    assert len(night) == 2 and all(f.status == "dark" and f.model is None and f.det is None for f in night)
    assert all(f.flags == [dark.DARK_FLAG] and f.thumb_before and not f.plants for f in night)
    assert all(f.model is not None and f.plants for f in day)
    kind2, _ = finalize(frames, s)                                        # 다시 계산해도 그대로
    assert kind2 == kind and all(f.status == "dark" and f.flags == [dark.DARK_FLAG] for f in night)
    out = tmp_path / "out"
    export(frames, kind, s, out)
    assert sorted(p.name for p in (out / "corrected").iterdir()) == ["day_0_cal.jpg", "day_1_cal.jpg", "day_2_cal.jpg"]
    with open(out / "report.csv", encoding="utf-8-sig", newline="") as fh:
        rows = {r["file"]: r for r in csv.DictReader(fh)}
    assert rows["night_a.jpg"]["status"] == "dark" and "밤 사진" in rows["night_a.jpg"]["flags"]
    with open(out / "plants.csv", encoding="utf-8-sig", newline="") as fh:
        assert {r["file"] for r in csv.DictReader(fh)} == {"day_0.jpg", "day_1.jpg", "day_2.jpg"}
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "밤 사진 2장" in html and "night_a.jpg" not in html
    keep = Settings(plant=True, n_plants=3, skip_dark=False)
    frames2 = analyze(tmp_path, keep)
    finalize(frames2, keep)
    assert all(f.status == "neighbor" for f in frames2 if f.name.startswith("night"))


def test_one_drop_tidies_then_calibrates(tmp_path, monkeypatch):
    """보정하기.bat 하나로: --organize면 폴더를 먼저 정리하고(밤 사진 → _night, 종류별 → ORF·JPG) 낮 사진 폴더를 보정한다.
    보정 결과 폴더·정리해 둔 _night를 넣으면 정리하지 않는다."""
    import sys
    from chartcal import __main__ as cli
    _folder(tmp_path)
    seen = []
    monkeypatch.setattr(cli, "run", lambda folder, a, out_dir=None: seen.append(Path(folder)))
    monkeypatch.setattr(sys, "argv", ["chartcal", str(tmp_path), "--plant", "--organize"])
    cli.main()
    assert seen == [tmp_path / "ORF"]
    assert _tree(tmp_path) == ["JPG/a1.jpg", "ORF/a1.ORF", "_night/JPG/a2.jpg", "_night/JPG/a3.jpg",
                               "_night/ORF/a2.ORF", "_night/ORF/a3.ORF", "_sorted.csv", "notes.txt"]
    monkeypatch.setattr(sys, "argv", ["chartcal", str(tmp_path), "--organize", "--jpg"])      # 다시 넣어도 그대로
    cli.main()
    assert seen[-1] == tmp_path / "JPG" and len(_tree(tmp_path)) == 8
    _save(tmp_path / "_night" / "JPG" / "late.jpg", 0.2)
    monkeypatch.setattr(sys, "argv", ["chartcal", str(tmp_path / "_night" / "JPG"), "--organize"])
    cli.main()
    assert (tmp_path / "_night" / "JPG" / "late.jpg").exists() and not (tmp_path / "_night" / "JPG" / "_night").exists()
