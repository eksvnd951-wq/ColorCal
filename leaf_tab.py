"""앱 '잎 스캔' 탭 — 바닥에 펼쳐 놓은 잎 사진을 잎마다 떼어 번호를 매기고 잰다 (계산은 chartcal/leafscan.py).

타임랩스 분석과 따로 돈다: 폴더도 이 탭에서 고르고, 결과는 session_state["leafscan"]에 둔다.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from chartcal import leafscan as ls
from chartcal.correct import MODELS

LEAF_SHOW = ["leaf", "compound", "use", "note", "area_cm2", "length_cm", "width_max_cm", "width_mean_cm", "aspect", "solidity",
             "crinkle", "ruffle", "bend", "L", "a", "b", "C", "h", "dgci", "glare_frac", "base_cm"]
PHOTO_SHOW = ["file", "n_picked", "picked_area_cm2", "not_leaf", "n_leaves", "n_compound", "root", "total_area_cm2",
              "mean_area_cm2", "calibrated", "model", "dE00_LOOCV", "px_per_cm", "scale_src", "n_dropped", "flags"]
FMT = {"area_cm2": "%.2f", "length_cm": "%.2f", "width_max_cm": "%.2f", "width_mean_cm": "%.2f", "aspect": "%.3f",
       "solidity": "%.3f", "crinkle": "%.3f", "ruffle": "%.3f", "bend": "%.3f", "L": "%.1f", "a": "%.1f",
       "b": "%.1f", "C": "%.1f", "h": "%.1f", "dgci": "%.3f", "glare_frac": "%.2f", "total_area_cm2": "%.1f",
       "mean_area_cm2": "%.2f", "dE00_LOOCV": "%.2f", "px_per_cm": "%.1f", "n_leaves": "%d", "n_dropped": "%d",
       "use": "%d", "calibrated": "%d", "base_cm": "%.1f", "n_compound": "%d", "root": "%d", "leaf": "%d",
       "compound": "%d", "n_picked": "%d", "picked_area_cm2": "%.1f"}


def _config(cols):
    out = {}
    for c in cols:
        label, desc = ls.COLUMN_HELP.get(c, (c, ""))
        out[c] = (st.column_config.NumberColumn(label, help=desc, format=FMT[c]) if c in FMT
                  else st.column_config.TextColumn(label, help=desc))
    return out


def render(pick_folder):
    ss = st.session_state
    st.caption("잎(또는 뿌리째 뽑은 식물)을 검은 매트·종이 같은 평평한 바닥에 펼쳐 놓고 위에서 찍은 사진에서 잎(소엽) 한 장마다 "
               "번호를 매겨 면적·길이·폭·모양·색을 재고, 같은 잎자루에 달린 잎을 분지로 묶어 셉니다. 매트 밖(콘크리트·통·상자)과 "
               "잎 색이 아닌 것(뿌리·가위·라벨·테이프)은 보지 않고, 줄기·잎자루는 잘라 냅니다. 차트가 찍힌 사진은 차트로 색과 크기를 "
               "맞추고, 차트가 없는 사진은 아래 **px/cm**로 크기만 맞춥니다. 폴더는 이 탭에서 따로 고릅니다 (사이드바는 타임랩스용).")
    ss.setdefault("leaf_folder", "")
    c1, c2 = st.columns([6, 1], vertical_alignment="bottom")
    if c2.button("찾기", key="leaf_pick", help="폴더 선택 창 열기", width="stretch"):
        p = pick_folder("잎 사진 폴더 선택")
        if p:
            ss.leaf_folder = p
            st.rerun()
    folder = c1.text_input("잎 사진 폴더", key="leaf_folder", placeholder="잎 사진(JPG·HEIC·ORF)이 든 폴더 경로")

    with st.expander("설정"):
        a, b, c = st.columns(3)
        method = a.selectbox("보정 모델 (차트가 있는 사진)", ["auto", *ls.PER_FRAME], key="leaf_method",
                             format_func=lambda k: "자동 추천 (사진마다 LOOCV 최소)" if k == "auto" else MODELS[k])
        ppc = b.number_input("차트 없는 사진의 px/cm", 0.0, 2000.0, 0.0, 1.0, key="leaf_ppc",
                             help="원본 사진 기준. 자를 같이 찍고 이미지 뷰어에서 1 cm가 몇 픽셀인지 재서 넣으세요 "
                                  "(같은 높이에서 찍은 사진끼리만 같은 값). 0이면 그 사진의 면적·길이·폭은 비웁니다.")
        thr = c.number_input("바닥 구분 임계값 (0 = 자동)", 0.0, 60.0, 0.0, 1.0, key="leaf_thr",
                             help="바닥 색과 이만큼(ΔE, 밝기 차는 절반 무게) 넘게 다르면 잎. 자동은 사진마다 Otsu로 고릅니다. "
                                  "잎 가장자리가 덜 잡히면 낮추고, 그림자·바닥 얼룩이 잡히면 올리세요.")
        a, b, c = st.columns(3)
        min_area = a.number_input("최소 잎 면적 (cm²)", 0.0, 50.0, ls.MIN_AREA_CM2, 0.05, key="leaf_min_area",
                                  help="이보다 작은 덩어리는 부스러기로 보고 뺍니다.")
        min_chroma = b.number_input("무채색 물체 빼기 (C*)", 0.0, 40.0, ls.MIN_CHROMA, 1.0,
                                    key="leaf_min_chroma",
                                    help="자·라벨·펜처럼 색이 거의 없는 물체를 뺍니다. 하얗게 마른 잎이 빠지면 낮추세요.")
        side = c.selectbox("처리 크기", [ls.WORK_SIDE, 3600, 0], key="leaf_side",
                           format_func=lambda v: f"긴 변 {v} px" if v else "원본 (느림)",
                           help="잎 면적은 2400 px에서도 충분히 정확합니다. 아주 작은 잎이 많을 때만 키우세요.")
        a, b, c = st.columns(3)
        hues = a.selectbox("잎 색", list(ls.LEAF_HUES), key="leaf_hues", format_func=ls.HUE_NAMES.get,
                           help="이 색의 픽셀만 잎으로 봅니다. 붉게 물든 잎(아이스플랜트 염 스트레스)은 '초록 + 붉은 잎', "
                                "마른·노란 잎까지 다 잡으려면 '색 무관'.")
        stem = b.number_input("줄기 떼기 굵기 (cm, 0 = 끔)", 0.0, 3.0, ls.STEM_CM, 0.1, key="leaf_stem",
                              help="이보다 가는 부분(줄기·잎자루)을 잘라 소엽을 한 장씩 나눕니다. 원줄기보다 굵고 가장 좁은 잎보다 "
                                   "가늘게 (콩 0.8 cm). 잎만 떼어 놓았으면 0.")
        floor_only = c.checkbox("가장 넓은 바닥 판 안만 보기", True, key="leaf_floor_only",
                                help="매트·종이 밖(콘크리트·통·상자·신발)은 안 봅니다. 바닥이 여러 장이면 끄세요.")
        group = c.checkbox("분지로 묶어 세기", True, key="leaf_group",
                           help="뿌리(갈색)가 찍혔으면 뿌리에서 줄기를 따라가며 같은 잎자루 끝에서 갈라지는 잎을 한 분지로 묶고 "
                                "(표 compound 열), 잎 번호를 뿌리에서 가까운 분지부터 매깁니다. 뿌리가 없으면 붙어 있는 덩어리마다.")
        drop_edge = c.checkbox("사진 밖으로 이어진 식물 빼기", True, key="leaf_drop_edge",
                               help="사진 테두리에 닿은 잎과, 줄기로 이어져 테두리에 닿은 식물(옆에 놓인 다른 포기)의 잎을 "
                                    "모두 뺍니다 (회색). 잘려서 온전하지 않기 때문입니다.")

    ok = bool(folder) and Path(folder).is_dir()
    if folder and not ok:
        st.error("폴더를 찾을 수 없습니다.")
    if st.button("잎 스캔 실행", type="primary", disabled=not ok, key="leaf_run"):
        bar = st.progress(0.0, text="준비 중…")
        scans, out = ls.run(folder, progress=lambda p, m: bar.progress(min(1.0, p), text=m), method=method,
                            manual_ppc=ppc, thr=thr or None, min_area_cm2=min_area, min_chroma=min_chroma,
                            work_side=side, hues=hues, stem_cm=stem, floor_only=floor_only, group=group,
                            drop_edge=drop_edge)
        bar.empty()
        ss.leafscan = {"folder": folder, "out": out, "scans": scans, "run": ss.get("leafscan", {}).get("run", 0) + 1}
        ss.leaf_not = {}                                # 사진 → 잎이 아니라고 뺀 번호 (잎 표의 '잎' 칸)

    res = ss.get("leafscan")
    if not res:
        st.info("폴더를 고르고 **잎 스캔 실행**을 누르세요. 결과는 사진 폴더 안 `_leaves`에 "
                "`leaves.csv`(잎마다 한 줄), `leaves_summary.csv`(사진마다 한 줄), `overlays`(번호 그림)로 저장됩니다.",
                title="사용법")
        return
    scans = res["scans"]
    if not scans:
        st.warning("폴더에 사진이 없습니다.")
        return
    not_leaf = ss.setdefault("leaf_not", {})
    leaves, picked = ls.picked(scans, not_leaf)          # leaves에 pick 열 (1 = 잎으로 셈)
    photos = ls.tables(scans)[1].merge(picked[["file", "n_picked", "picked_area_cm2", "not_leaf"]], on="file", how="left")

    k = st.columns(5)
    k[0].metric("사진", len(scans))
    k[1].metric("잎", f"{int(photos['n_picked'].sum())} / {len(leaves)}",
                help="잎으로 고른 수 / 찾은 수. 잎이 아닌 번호는 아래 잎 표의 '잎' 칸을 끄세요")
    nc = photos["n_compound"].sum() if "n_compound" in photos and photos["n_compound"].notna().any() else None
    k[2].metric("분지", "-" if nc is None else int(nc), help="같은 잎자루 끝에 달린 잎 묶음 수 (콩은 분지 하나에 잎 3장)")
    k[3].metric("차트로 색 보정", f"{int(photos['calibrated'].sum())} / {len(photos)}")
    med = leaves.loc[leaves["pick"] == 1, "area_cm2"].median()
    k[4].metric("잎 면적 중앙값", f"{med:.2f} cm²" if pd.notna(med) else "-", help="잎으로 고른 잎만")
    st.success(f"`{res['out']}`", title="저장 완료")
    flagged = photos[photos["flags"].fillna("") != ""]
    if len(flagged):
        with st.expander(f"확인이 필요한 사진 {len(flagged)}장", expanded=len(flagged) <= 3):
            for _, r in flagged.iterrows():
                st.markdown(f"- **{r['file']}** — {r['flags']}")
    show = [c for c in PHOTO_SHOW if c in photos]          # 예전 버전으로 돌린 결과에는 없는 열이 있음
    st.dataframe(photos[show], hide_index=True, column_config=_config(show), alt="사진별 요약")

    names = [s.name for s in scans]
    if ss.get("leaf_sel") not in names:
        ss.leaf_sel = names[0]
    sel = st.selectbox("사진", names, key="leaf_sel")
    s = scans[names.index(sel)]
    a, b = st.columns([3, 2])
    a.image(ls.mark_not_leaf(s, not_leaf.get(s.name, ())), width="stretch", alt=f"{s.name} 잎 번호 그림",
            caption="숫자 = 잎(소엽) 번호, 표 한 줄 (뿌리가 찍혔으면 뿌리에서 가까운 분지부터, 같은 분지 잎끼리 이어짐) · "
                    "흰 가는 선 = 길이를 잰 중심선 · 회색 = 뺀 것(줄기 토막·사진 밖으로 이어진 식물·종이 라벨)·생장점 · "
                    "회색 칠 = 잎 표에서 '잎'을 끈 번호 · 번호 뒤 ? = 확인 필요 (표 note 열) · "
                    "흰 사각형 = 차트 · 어두운 곳 = 보지 않은 곳(바닥 판 밖)")
    one = leaves[leaves["file"] == s.name].reset_index(drop=True)
    if len(one):
        pick_table(b, s.name, one, not_leaf, photos.set_index("file").loc[s.name], res.get("run", 0))
    else:
        b.warning("이 사진에서 잎을 찾지 못했습니다. 설정에서 '잎 색'을 넓히거나(색 무관), 임계값·최소 면적을 낮춰 보세요.")

    out = Path(res["out"])
    row = st.container(horizontal=True, vertical_alignment="center")
    row.download_button("엑셀로 내보내기 (고른 잎 총 면적)", lambda: xlsx(scans, dict(not_leaf), out), ls.XLSX_NAME,
                        XLSX_MIME, key="dl_xlsx", type="primary", icon=":material/table_view:", on_click="ignore",
                        help=f"사진마다 고른 잎 수·총 면적('요약' 시트)과 잎별 표('잎별' 시트). 누르면 `{out / ls.XLSX_NAME}`에도 "
                             "저장됩니다. 엑셀에서 '잎으로 셈'을 1/0으로 바꿔도 요약이 다시 계산됩니다.")
    for name, label in (("leaves.csv", "잎별 표"), ("leaves_summary.csv", "사진별 표")):
        f = latest_csv(out, name)
        if f is not None:
            row.download_button(f"{label} ({f.name})", f.read_bytes(), f.name, "text/csv", key=f"dl_{name}",
                                icon=":material/download:")
    with st.expander("열 설명"):
        st.dataframe(pd.DataFrame([(c, *ls.COLUMN_HELP[c]) for c in dict.fromkeys(ls.LEAF_COLS + PHOTO_SHOW) if c in ls.COLUMN_HELP],
                                  columns=["열", "이름", "뜻"]), hide_index=True, width="stretch", alt="열 설명")


XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def xlsx(scans, not_leaf, out):
    """내보내기 버튼을 눌렀을 때만 만듦: 엑셀 bytes를 돌려주고 결과 폴더(_leaves)에도 저장."""
    data = ls.to_xlsx(scans, not_leaf)
    ls.save_xlsx(data, out)
    return data


def _toggle(name, nums, key):
    """잎 표의 '잎' 칸을 바꾸면 바로 반영 (위쪽 요약 표·지표가 한 번 늦게 바뀌지 않게 스크립트보다 먼저)."""
    ss = st.session_state
    cur = set(ss.leaf_not.get(name, ()))
    for i, ch in ss[key]["edited_rows"].items():
        if "pick" in ch:
            (cur.discard if ch["pick"] else cur.add)(nums[int(i)])
    ss.leaf_not[name] = cur


def pick_table(box, name, one, not_leaf, info, run=0):
    """사진 한 장의 잎 표 + 맨 앞 '잎' 체크 칸: 잎이 아닌 번호(줄기·라벨·흙덩이 등)를 끄면 총 면적에서 빠진다."""
    nums = one["leaf"].astype(int).tolist()
    off = set(not_leaf.get(name, ()))
    show = [c for c in LEAF_SHOW if c in one]
    df = one[show].copy()
    df.insert(0, "pick", [n not in off for n in nums])
    cfg = _config(show)
    cfg["pick"] = st.column_config.CheckboxColumn("잎", help="잎이면 켜 둠. 잎이 아닌 것(줄기·라벨·흙·부스러기)을 끄면 "
                                                            "총 면적에서 빠지고 번호 그림에서 회색으로 칠해집니다.",
                                                  width="small")
    area = info["picked_area_cm2"]
    m = box.columns(2)
    m[0].metric("고른 잎", f"{int(info['n_picked'])} / {len(nums)}장")
    m[1].metric("고른 잎 총 면적", f"{area:.1f} cm²" if pd.notna(area) else "-", help="'잎' 칸이 켜진 잎 면적 합")
    key = f"leaf_pick_{run}_{name}"                     # 다시 스캔하면 새 표 (지난 스캔에서 끈 칸이 남지 않게)
    box.data_editor(df, hide_index=True, column_config=cfg, disabled=show, key=key, num_rows="fixed",
                    on_change=_toggle, args=(name, nums, key))


def latest_csv(out, name):
    """엑셀에서 열려 있어 새 이름으로 저장했을 수도 있으니 가장 최근 파일."""
    stem, suffix = Path(name).stem, Path(name).suffix
    files = sorted((p for p in out.glob(f"{stem}*{suffix}") if p.stem == stem or p.stem[len(stem):len(stem) + 2] == "_2"),
                   key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None
