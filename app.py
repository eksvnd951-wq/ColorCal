"""ColorCal — 미니 컬러체커 기반 타임랩스 색·크기 보정 (로컬 앱).

실행:  streamlit run app.py   (또는 run_app.bat 더블클릭)
"""
import base64
import io
from pathlib import Path
from types import SimpleNamespace

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from chartcal import height
from chartcal import reference as ref
from chartcal.color import linear_srgb_to_lab_d50, srgb_to_lab_d50, srgb_to_linear
from chartcal.terms import glossary, plain_unit
from chartcal.correct import AUTO_CANDIDATES, MODELS, Model
from chartcal.detect import to_uint8
from chartcal.pipeline import (LIGHT_FLAG, Settings, analyze, corrected, export, finalize, frame_scale,
                               light_flagged, load_rgb, no_chart_hint, rawpy)
from chartcal.plant import overlay as plant_overlay
from chartcal.plant import plant_metrics
from chartcal.render import draw_overlay, rectified, swatches
from chartcal.report import AFTER, BEFORE, frame_rows, latest, plant_key
import chartcal
import leaf_tab

APP_DIR = Path(__file__).resolve().parent
DEMO_DIR = APP_DIR / "samples" / "demo_timelapse"
STATUS_KO = {"ok": "검출", "tracked": "이전 위치", "fixed": "고정 좌표", "neighbor": "이웃 보정", "fail": "실패",
             "dark": "밤 사진"}

st.set_page_config(page_title="ColorCal", page_icon="🎨", layout="wide")
st.markdown("""<style>
.block-container{padding-top:3.2rem}
div[data-testid="stMetricValue"]{font-size:1.5rem}
</style>""", unsafe_allow_html=True)
ss = st.session_state


# ---------- 도움 함수 ----------

def pick_folder(title="타임랩스 이미지 폴더 선택"):
    """로컬 실행이므로 서버(=내 PC)에서 폴더 선택 창을 띄운다."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askdirectory(title=title)
        root.destroy()
        return path or None
    except Exception:
        return None


@st.cache_data(max_entries=48, show_spinner=False)
def _preview(path, mtime, kind, w_bytes, w_shape, max_side, ppc=None, quad=None):
    before = load_rgb(path, max_side=max_side)
    if not kind:
        return before, None, None, None
    model = Model(kind, np.frombuffer(w_bytes).reshape(w_shape))
    q = None if quad is None else np.asarray(quad, float).reshape(4, 2)
    cor, clip, rec = corrected(path, model, max_side, ppc, q)   # RAW: 잎 포화는 되살리거나 채우고, 차트 칸은 남은 채널로 채움
    return before, to_uint8(cor), clip, rec


@st.cache_data(max_entries=3, show_spinner=False)
def _full(path, mtime):
    return load_rgb(path)


def preview(frame, max_side=1400, masks=False):
    """→ (보정 전, 보정 후) 또는 masks=True면 (보정 전, 보정 후, 알 수 없는 포화, 되살린 픽셀)."""
    m = frame.model
    ppc, quad = frame_scale(frame, ss.get("frames"))
    out = _preview(str(frame.path), frame.path.stat().st_mtime, m.kind if m else "",
                   m.W.tobytes() if m else b"", m.W.shape if m else (0,), max_side,
                   float(ppc) if ppc is not None and np.isfinite(ppc) else None,
                   None if quad is None else tuple(np.asarray(quad, float).ravel()))
    return out if masks else out[:2]


def full(frame):
    return _full(str(frame.path), frame.path.stat().st_mtime)


def b64jpeg(arr, q=88):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=q)
    return base64.b64encode(buf.getvalue()).decode()


def compare_slider(before, after, height=480):
    """보정 전/후 겹쳐 보기 — 이미지 위를 끌거나 슬라이더로 경계를 옮긴다 (Lightroom 전후 보기 방식)."""
    h, w = before.shape[:2]
    maxw = int(height * w / h)
    html = f"""
<div id="wrap" style="position:relative;max-width:{maxw}px;margin:0 auto;user-select:none;touch-action:none;cursor:ew-resize">
  <img src="data:image/jpeg;base64,{b64jpeg(after)}" style="width:100%;display:block;border-radius:6px">
  <img id="b" src="data:image/jpeg;base64,{b64jpeg(before)}"
       style="position:absolute;inset:0;width:100%;border-radius:6px;clip-path:inset(0 50% 0 0)">
  <div id="ln" style="position:absolute;top:0;bottom:0;left:50%;width:2px;background:#fff;box-shadow:0 0 4px #0009"></div>
  <span style="position:absolute;top:8px;left:10px;background:#eb6834;color:#fff;padding:2px 8px;border-radius:4px;font:13px sans-serif">보정 전</span>
  <span style="position:absolute;top:8px;right:10px;background:#2a78d6;color:#fff;padding:2px 8px;border-radius:4px;font:13px sans-serif">보정 후</span>
</div>
<input id="r" type="range" min="0" max="100" value="50" style="display:block;width:{maxw}px;max-width:100%;margin:8px auto 0">
<script>
const r=document.getElementById('r'),b=document.getElementById('b'),ln=document.getElementById('ln'),wr=document.getElementById('wrap');
function set(v){{v=Math.max(0,Math.min(100,v));r.value=v;b.style.clipPath=`inset(0 ${{100-v}}% 0 0)`;ln.style.left=v+'%';}}
r.oninput=()=>set(+r.value);
wr.addEventListener('pointerdown',e=>{{wr.setPointerCapture(e.pointerId);move(e)}});
wr.addEventListener('pointermove',e=>{{if(e.buttons)move(e)}});
function move(e){{const k=wr.getBoundingClientRect();set((e.clientX-k.left)/k.width*100)}}
</script>"""
    components.html(html, height=height + 50)


def frames_df(frames):
    df = pd.DataFrame(frame_rows(frames))
    for c in df.columns[df.dtypes == object]:   # report.csv용 빈칸("")이 섞인 숫자 열 → 숫자 (표가 글자 열로 바꾸지 않게)
        num, filled = pd.to_numeric(df[c], errors="coerce"), df[c].notna() & (df[c] != "")
        if num.notna().any() and (num.notna() == filled).all():
            df[c] = num
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["x"] = df["time"] if df["time"].notna().all() else pd.Series(range(len(df)))
    return df


def x_enc(x):
    x = pd.Series(x)
    if np.issubdtype(x.dtype, np.datetime64):
        short = (x.max() - x.min()) < pd.Timedelta(days=1)          # 하루 안에 찍은 사진이면 초까지 표시
        return alt.X("x:T", title="촬영 시각",
                     axis=alt.Axis(format="%H:%M:%S" if short else "%m/%d %H:%M", labelAngle=-30))
    return alt.X("x:Q", title="프레임")


def line_chart(df, cols, title, ytitle, colors=None, zero=False):
    d = df[["x", "file", *[c for c, _ in cols]]].melt(["x", "file"], var_name="key", value_name="value")
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    names = dict(cols)
    d["series"] = d["key"].map(names)
    domain = [n for _, n in cols]
    rng = colors or [AFTER, BEFORE, "#1baf7a", "#eda100"][:len(domain)]
    xenc = x_enc(df["x"])
    ch = (alt.Chart(d.dropna(subset=["value"]), title=title)
          .mark_line(point=alt.OverlayMarkDef(size=36), strokeWidth=2)
          .encode(xenc, alt.Y("value:Q", title=ytitle, scale=alt.Scale(zero=zero)),
                  alt.Color("series:N", scale=alt.Scale(domain=domain, range=rng), legend=alt.Legend(title=None, orient="top")),
                  tooltip=[alt.Tooltip("file:N", title="파일"), alt.Tooltip("series:N", title="항목"),
                           alt.Tooltip("value:Q", title="값", format=".3f")])
          .properties(height=320))   # 제목·범례·축 포함 전체 높이 (Streamlit이 fit-y로 맞춤)
    st.altair_chart(ch, width="stretch")


def light_chart(df, tol):
    """차트 조명 일관성: 1이면 앞뒤 사진과 같은 빛, 회색 띠 밖이면 그늘·반사 의심 (빨간 ▼)."""
    d = df[["x", "file", "chart_light", "flags"]].copy()
    d["chart_light"] = pd.to_numeric(d["chart_light"], errors="coerce")
    d = d.dropna(subset=["chart_light"])
    if d.empty:
        return
    d["상태"] = np.where(d["flags"].str.contains(LIGHT_FLAG, na=False), "그늘·반사 의심", "정상")
    dom, col, shp = ["정상", "그늘·반사 의심"], [AFTER, "#d03b3b"], ["circle", "triangle-down"]
    leg = alt.Legend(title=None, orient="top")
    band = (alt.Chart(pd.DataFrame({"lo": [1 / (1 + tol)], "hi": [1 + tol]}))
            .mark_rect(color="#c3c2b7", opacity=0.3).encode(y="lo:Q", y2="hi:Q"))
    base = alt.Chart(d).encode(x_enc(d["x"]))
    line = base.mark_line(color="#8a8984", strokeWidth=1.5).encode(
        alt.Y("chart_light:Q", title="차트 밝기 ÷ 장면 밝기 (상대값)", scale=alt.Scale(zero=False)))
    pts = base.mark_point(size=90, filled=True, opacity=1).encode(
        y="chart_light:Q",
        color=alt.Color("상태:N", scale=alt.Scale(domain=dom, range=col), legend=leg),
        shape=alt.Shape("상태:N", scale=alt.Scale(domain=dom, range=shp), legend=leg),
        tooltip=[alt.Tooltip("file:N", title="파일"), alt.Tooltip("chart_light:Q", title="비율", format=".2f"),
                 alt.Tooltip("상태:N")])
    ch = alt.layer(band, line, pts).properties(
        height=300, title=f"차트 조명 일관성 — 1 = 앞뒤 사진과 같은 빛 · 회색 띠(±{tol * 100:.0f}%) 밖 = 그늘·반사 의심")
    st.altair_chart(ch, width="stretch")


def run_analysis(folder, settings):
    from chartcal.organize import photo_folder
    folder = str(photo_folder(folder, settings.prefer_raw))     # 종류별로 정리한 폴더면 그 안의 ORF(또는 JPG) 폴더
    bar = st.progress(0.0, text="준비 중…")
    cb = lambda p, msg: bar.progress(min(1.0, p), text=msg)
    frames = analyze(folder, settings, cb)
    if settings.detect_mode == "fixed" and settings.fixed_quad is None:   # 고정 모드: 첫 검출 위치를 고정
        first = next((f for f in frames if f.det is not None), None)
        if first is not None:
            settings.fixed_quad = first.det.quad.tolist()
            frames = analyze(folder, settings, cb)
    kind, med = finalize(frames, settings, cb)
    bar.empty()
    ss.update(frames=frames, kind=kind, med=med, settings=settings, folder_done=folder, exported=None)


def heights_for(folder):
    """폴더가 바뀌면 그 폴더의 잎높이.csv를 불러온다 (없으면 빈 표). 종류별로 정리한 폴더면 그 안의 사진 폴더에서 찾는다."""
    if ss.get("heights_cfg", {}).get("folder") != folder:
        from chartcal.organize import photo_folder
        csv = photo_folder(folder) / height.CSV_NAME
        rows, cam, chart = height.read_csv(csv) if csv.is_file() else ([], 0.0, 0.0)
        ss.heights_cfg = {"folder": folder, "camera": cam, "chart": chart, "rows": rows}
    return ss.heights_cfg


@st.dialog("잎 높이 보정", width="large")
def height_dialog(folder):
    H = heights_for(folder)
    st.caption("모두 작업대 윗면에서 잰 높이(cm)입니다. 분지별 잎 높이 평균을 넣으면 다섯 값(빈칸 제외)의 평균으로 "
               "면적을 보정합니다. 며칠 뒤 다시 재면 날짜를 넣어 줄을 추가하세요. 그 사이 사진은 날짜에 따라 이어서 계산합니다.")
    c1, c2 = st.columns(2)
    cam = c1.number_input("카메라 렌즈 높이", 0.0, 500.0, float(H["camera"]), 0.5, help="0이면 보정하지 않습니다.")
    chart = c2.number_input("차트 면 높이", 0.0, 500.0, float(H["chart"]), 0.5)
    df = pd.DataFrame(H["rows"]).reindex(columns=height.COLUMNS) if H["rows"] else height.template()
    df["날짜"] = pd.to_datetime(df["날짜"], errors="coerce", format="mixed")
    df[height.BRANCHES] = df[height.BRANCHES].apply(pd.to_numeric, errors="coerce")
    df = st.data_editor(
        df, num_rows="dynamic", hide_index=True, width="stretch",
        column_config={"날짜": st.column_config.DateColumn("측정일", help="비우면 항상 적용", format="YYYY-MM-DD"),
                       "식물": st.column_config.TextColumn("식물", help="'전체' 또는 P1 같은 개체 ID (그 개체만 따로)"),
                       **{b: st.column_config.NumberColumn(b, format="%.1f", min_value=0.0) for b in height.BRANCHES}})
    rows = df.astype(object).where(df.notna(), None).to_dict("records")
    msg = height.describe(cam, chart, rows)
    if msg:
        st.info(msg)
    if st.button("저장", type="primary"):
        ss.heights_cfg = {"folder": folder, "camera": cam, "chart": chart, "rows": rows}
        if Path(folder).is_dir():
            from chartcal.organize import photo_folder
            height.write_csv(photo_folder(folder) / height.CSV_NAME, rows, cam, chart)
        st.rerun()


# ---------- 사이드바 ----------

with st.sidebar:
    st.title("🎨 ColorCal")
    st.caption("CHARTTU 미니 컬러체커(24색, 패드 4.5×4.0 cm)로 타임랩스 사진의 색·크기를 보정합니다.")
    st.caption(f"버전 {chartcal.__version__}")

    st.subheader("1. 이미지 폴더")
    ss.setdefault("folder", str(DEMO_DIR))
    c1, c2 = st.columns([3, 1])
    if c2.button("찾기", help="폴더 선택 창 열기", width="stretch"):
        p = pick_folder()
        if p:
            ss.folder = p
            st.rerun()
    folder = c1.text_input("폴더 경로", key="folder", label_visibility="collapsed")
    if st.button("데모 폴더로 시험", type="tertiary"):
        ss.folder = str(DEMO_DIR)
        st.rerun()

    st.subheader("2. 설정")
    method = st.selectbox("보정 모델", ["auto", *MODELS],
                          format_func=lambda k: "자동 추천 (LOOCV 최소)" if k == "auto" else MODELS[k])
    detect_mode = st.radio("차트 찾기", ["auto", "fixed"], horizontal=True,
                           format_func=lambda k: {"auto": "프레임마다 자동", "fixed": "첫 위치 고정"}[k],
                           help="카메라와 카드가 절대 안 움직이면 '첫 위치 고정'이 더 빠르고 안정적입니다.")
    missing = st.radio("차트를 못 찾은 사진", ["neighbor", "skip"], horizontal=True,
                       format_func=lambda k: {"neighbor": "이웃 프레임 보정 사용", "skip": "건너뛰기"}[k])
    skip_dark = st.checkbox("밤 사진(너무 어두운 사진) 건너뛰기", value=True,
                            help="카메라 사진의 평균 밝기가 12/255보다 낮으면 읽지 않고 건너뜁니다. 표에는 '밤 사진'으로 남습니다. "
                                 "'보정하기.bat'에 폴더를 끌어다 놓으면 밤 사진을 _night로, ORF·JPG를 종류별 폴더로 정리한 뒤 보정합니다.")
    with st.expander("식물 지표 (베타)"):
        plant = st.checkbox("식물 면적·색 계산", value=False,
                            help="보정된 사진에서 초록 영역을 찾아 개체별 면적(cm²)과 L*a*b*, DGCI를 구합니다.")
        exg_thr = st.slider("초록 판정 임계값 (ExG)", 0.0, 0.3, 0.08, 0.01)
        n_plants = st.number_input("개체 수 (0 = 전부)", 0, 50, 0)
        H = heights_for(folder)
        cam_h, chart_h, h_rows = H["camera"], H["chart"], H["rows"]
        h_msg = height.describe(cam_h, chart_h, h_rows)
        st.caption(f"잎 높이 보정: {h_msg}" if h_msg else
                   "잎 높이 보정: 잎이 차트보다 높거나 낮으면 높이를 넣어 면적을 바로잡습니다.")
        if st.button("잎 높이 입력·수정", width="stretch",
                     help=f"사진 폴더에 {height.CSV_NAME}로 저장되어 끌어다 놓기·명령줄 실행에도 쓰입니다."):
            height_dialog(folder)
    with st.expander("품질 경고"):
        light_tol = st.slider("차트 조명 불일치 허용 범위 (±%)", 10, 60, 25, 5,
                              help="‘차트 밝기 ÷ 장면 밝기’가 앞뒤 사진(±6장) 중앙값에서 이만큼 넘게 벗어나면 "
                                   "차트에 그늘이나 반사가 생긴 것으로 보고 경고합니다. 카메라가 고정돼 있을 때 의미가 있습니다.") / 100
    prefer_raw = False
    if rawpy is not None:
        prefer_raw = st.checkbox("같은 이름의 RAW(.orf)가 있으면 RAW 사용", value=True,
                                 help="현상하지 않은 센서 값(빛의 양에 정비례)으로 보정합니다. JPEG보다 하이라이트가 덜 날아가고, "
                                      "카메라의 자동 색·톤 처리가 섞이지 않습니다.")

    settings = Settings(method=method, detect_mode=detect_mode, missing=missing, skip_dark=skip_dark, plant=plant,
                        exg_thr=exg_thr, n_plants=int(n_plants), prefer_raw=prefer_raw, light_tol=light_tol,
                        camera_height=cam_h, chart_height=chart_h, heights=h_rows)
    folder_ok = Path(folder).is_dir()
    if not folder_ok:
        st.error("폴더를 찾을 수 없습니다.")
    if st.button("분석 실행", type="primary", disabled=not folder_ok, width="stretch"):
        run_analysis(folder, settings)

    if "frames" in ss and ss.get("kind"):
        prev_s = ss.settings
        changed = (method, plant, exg_thr, int(n_plants), missing, light_tol, cam_h, chart_h, str(h_rows)) != (
            prev_s.method, prev_s.plant, prev_s.exg_thr, prev_s.n_plants, prev_s.missing, prev_s.light_tol,
            getattr(prev_s, "camera_height", 0.0), getattr(prev_s, "chart_height", 0.0),
            str(getattr(prev_s, "heights", None)))
        if changed and st.button("바뀐 설정으로 다시 계산 (검출 유지)", width="stretch"):
            settings.fixed_quad = prev_s.fixed_quad
            settings.detect_mode = prev_s.detect_mode
            bar = st.progress(0.0)
            kind, med = finalize(ss.frames, settings, lambda p, m: bar.progress(min(1.0, p), text=m))
            bar.empty()
            ss.update(kind=kind, med=med, settings=settings)
            st.rerun()

        st.subheader("3. 저장")
        out_dir = st.text_input("출력 폴더", value=str(Path(ss.folder_done) / "_calibrated"))
        fmt = st.selectbox("형식", ["jpg", "png", "tif16", "tif16lin"],
                           format_func=lambda k: {"jpg": "JPEG (EXIF 유지)", "png": "PNG (무손실 8비트)",
                                                  "tif16": "TIFF 16비트",
                                                  "tif16lin": "TIFF 16비트 선형 (색 분석용, 감마 없음)"}[k])
        overlay_on = st.checkbox("차트 검출 오버레이도 저장", value=True)
        look_on = st.checkbox("식물 색을 같은 날 빛이 고른 사진에 맞춤", value=True, disabled=not ss.settings.plant,
                              help="햇빛·반사·그늘로 사진마다 달라 보이는 식물을, 같은 날 포화가 적고 차트 경고가 없는 "
                                   "사진의 같은 식물 색에 맞춰 저장합니다 (날짜마다 따로 맞추므로 날이 바뀌며 생긴 변화는 "
                                   "남음). 저장 그림에만 적용되고 표(CSV)의 색 지표는 잰 값 그대로입니다. "
                                   "'식물 면적·색 계산'을 켜고 분석해야 쓸 수 있습니다.")
        dl_on = st.checkbox("딥러닝용 묶음(zip)도 만들기", value=False,
                            help="보정 사진을 같은 px/cm로 맞춰 frames.csv와 함께 zip 하나로 저장합니다. "
                                 "구글 드라이브 Iceplants_DL/data/에 올려 Colab(leafseg)에서 씁니다.")
        dl_ppc = st.number_input("묶음 해상도 (px/cm)", 10.0, 200.0, 40.0, 5.0, disabled=not dl_on,
                                 help="잎 크기가 사진마다 같게 보이도록 이 값으로 맞춥니다. 잎 라벨도 이 사진에 그립니다.")
        if st.button("보정 이미지 · 보고서 저장", width="stretch"):
            s2 = ss.settings
            s2.out_format, s2.save_overlay, s2.dl_pack, s2.dl_ppc = fmt, overlay_on, dl_on, dl_ppc
            s2.plant_look = look_on
            bar = st.progress(0.0)
            ss.exported = export(ss.frames, ss.kind, s2, out_dir, lambda p, m: bar.progress(min(1.0, p), text=m))
            bar.empty()
        if ss.get("exported"):
            out = Path(ss.exported)
            st.success(f"저장 완료\n\n`{out}`")
            for z in out.glob("*_dl.zip"):
                st.caption(f"딥러닝용 묶음: `{z.name}` → 구글 드라이브 `Iceplants_DL/data/`에 올리세요.")
            st.download_button("report.html 받기", (out / "report.html").read_bytes(), "report.html", "text/html")
            rep = latest(out, "report", ".csv")
            if rep is not None:
                if rep.name != "report.csv":
                    st.info(f"report.csv가 열려 있어 **{rep.name}**으로 저장했습니다.")
                st.download_button("report.csv 받기", rep.read_bytes(), rep.name, "text/csv")


# ---------- 본문 ----------

if "frames" not in ss or not ss.get("kind"):
    tab_start, tab_leaf = st.tabs(["타임랩스 보정", "잎 스캔"])
    with tab_leaf:
        leaf_tab.render(pick_folder)
    tab_start.header("타임랩스 색·크기 보정")
    if "frames" in ss and not ss.get("kind"):
        tab_start.error("차트를 찾은 사진이 없습니다. 카드가 화면 안에 있는지, 너무 작거나(색칸 한 변 15 px 미만) "
                 "하얗게 날아가지 않았는지 확인하세요. " + no_chart_hint(ss["frames"]))
    tab_start.markdown("""
**순서**: 왼쪽에서 폴더 선택 → **분석 실행** → 결과 확인 → **저장**

| 단계 | 하는 일 |
|---|---|
| 차트 찾기 | 검은 패드 속 24색 창을 자동으로 찾고, 어느 방향으로 놓였는지 판정 |
| 색 보정 | 24칸을 제조사 기준값(L\\*a\\*b\\*, D50)에 맞추는 보정식을 사진마다 계산 |
| 크기 기준 | 패드 4.5 × 4.0 cm로 px/cm 계산 → 식물 면적을 cm²로 |
| 품질 점검 | ΔE00(색 오차), 포화된 칸, 카메라 이동, 차트 미검출을 프레임별로 표시 |

처음이라면 **데모 폴더로 시험**을 눌러 가상 온실 타임랩스(조명이 매번 바뀌는 10장)로 먼저 확인해 보세요.
떼어 낸 잎을 바닥에 펼쳐 찍은 사진은 **잎 스캔** 탭에서 잎마다 나눠 잽니다.
""")
    st.stop()

frames, kind, med, S = ss.frames, ss.kind, ss.med, ss.settings
df = frames_df(frames)
good = [f for f in frames if f.de_loo is not None and f.status not in ("neighbor", "fail")]   # 자기 차트로 보정한 사진

tab_sum, tab_cmp, tab_ts, tab_model, tab_plant, tab_leaf, tab_help = st.tabs(
    ["개요", "전후 비교", "시간에 따른 변화", "모델 비교", "식물 지표 (베타)", "잎 스캔", "도움말"])

with tab_leaf:
    leaf_tab.render(pick_folder)

# ----- 개요 -----
with tab_sum:
    mb = np.nanmean([np.nanmean(f.de_before) for f in good])
    ma = np.nanmean([np.nanmean(f.de_loo) for f in good])
    ppc = np.array([f.props["px_per_cm"] for f in good])
    k = st.columns(5)
    n_day = sum(f.status != "dark" for f in frames)
    k[0].metric("사진", len(frames), None if n_day == len(frames) else f"밤 사진 {len(frames) - n_day}장 제외",
                delta_color="off")
    k[1].metric("차트 검출", f"{sum(f.det is not None for f in frames)} / {n_day}")
    k[2].metric("ΔE00 전→후", f"{mb:.1f}→{ma:.1f}", f"{ma - mb:+.1f}", delta_color="inverse",
                help="차트 24칸의 평균 색 오차. 보정 후 값은 LOOCV(한 칸씩 빼고 맞춘 뒤 그 칸을 예측) — 실제 성능에 가까운 값")
    k[3].metric("보정 모델", MODELS[kind].split(" (")[0], help=MODELS[kind])
    k[4].metric("px/cm", f"{np.median(ppc):.1f}", f"변동 ±{ppc.std() / np.median(ppc) * 100:.1f}%",
                delta_color="off", help="패드 4.5×4.0 cm로 구한 크기 기준 (전체 사진 중앙값)")

    n_light = sum(light_flagged(f) for f in frames)
    if n_light:
        st.error(f"**차트 조명 불일치 {n_light}장** — 차트가 식물과 다른 빛(그늘·반사)을 받아, 이 사진들은 보정이 "
                 "사진 전체를 과하게 밝히거나 어둡게 만들었을 수 있습니다. 그래프에서는 기본으로 빠지고, "
                 "분석에서도 빼는 것을 권합니다. 많이 나오면 차트를 잎 높이·그늘 없는 곳으로 옮기세요.")
    n_dark = sum(f.status == "dark" for f in frames)
    if n_dark:
        st.info(f"밤 사진 {n_dark}장은 너무 어두워 건너뛰었습니다 (표에는 '밤 사진'으로 남고, 그래프와 저장에서는 빠집니다).")
    flagged = [f for f in frames if f.flags and f.status != "dark"]
    if flagged:
        with st.expander(f"⚠️ 확인이 필요한 사진 {len(flagged)}장", expanded=len(flagged) <= 5):
            for f in flagged:
                st.markdown(f"- **{f.name}** — {' · '.join(f.flags)}")
    else:
        st.success("경고가 있는 사진이 없습니다.")

    show = df[["file", "time", "status", "dE00_before", "dE00_after_LOOCV", "exposure_gain", "chart_light",
               "cct_before", "cct_after", "L_before", "L_after", "px_per_cm", "flags"]].copy()
    show["status"] = show["status"].map(STATUS_KO)
    st.dataframe(show, hide_index=True, column_config={
        "file": "파일", "time": st.column_config.DatetimeColumn("촬영 시각", format="YYYY-MM-DD HH:mm"),
        "status": "차트", "dE00_before": st.column_config.NumberColumn("ΔE00 전", format="%.2f"),
        "dE00_after_LOOCV": st.column_config.NumberColumn("ΔE00 후", format="%.2f"),
        "exposure_gain": st.column_config.NumberColumn("밝기 배율", format="%.2f"),
        "chart_light": st.column_config.NumberColumn("차트 조명", format="×%.2f",
                                                     help="차트 밝기÷장면 밝기를 앞뒤 사진과 비교한 값. 1이면 정상, "
                                                          "작으면 차트가 그늘, 크면 반사·직사광"),
        "cct_before": st.column_config.NumberColumn("색온도 전(K)", format="%.0f"),
        "cct_after": st.column_config.NumberColumn("색온도 후(K)", format="%.0f"),
        "L_before": st.column_config.NumberColumn("밝기 L* 전", format="%.1f"),
        "L_after": st.column_config.NumberColumn("밝기 L* 후", format="%.1f"),
        "px_per_cm": st.column_config.NumberColumn("px/cm", format="%.1f"), "flags": "경고"})

    st.markdown("##### 보정 후 미리보기")
    cols = st.columns(5)
    for i, f in enumerate([f for f in frames if f.thumb_after][:20]):
        cols[i % 5].image(f.thumb_after, caption=f.name, width="stretch")

# ----- 전후 비교 -----
with tab_cmp:
    names = [f.name for f in frames]
    ss.setdefault("sel", names[0])
    if ss.sel not in names:
        ss.sel = names[0]
    c1, c2, c3 = st.columns([1, 6, 1])
    i = names.index(ss.sel)
    if c1.button("◀", help="이전 사진", disabled=i == 0, width="stretch"):
        ss.sel = names[i - 1]
        st.rerun()
    if c3.button("▶", help="다음 사진", disabled=i == len(names) - 1, width="stretch"):
        ss.sel = names[i + 1]
        st.rerun()
    c2.selectbox("사진", names, key="sel", label_visibility="collapsed",
                 format_func=lambda n: f"{n}  ·  {STATUS_KO[frames[names.index(n)].status]}")
    f = frames[names.index(ss.sel)]
    before, after = preview(f)
    if after is None:
        st.warning("밤 사진이라 건너뛰었습니다 (너무 어두워 차트와 식물이 안 보임)." if f.status == "dark"
                   else "이 사진은 보정값이 없습니다 (차트 미검출 + '건너뛰기').")
        st.image(before, width="stretch")
    else:
        compare_slider(before, after)
        if f.status == "neighbor":
            why = next((x.split(" — ")[0] for x in f.flags if x.endswith("보정 안 함")), "차트를 못 찾음")
            st.warning(f"이 사진은 자기 차트로 보정하지 못했습니다 — {why}. **{f.model_from}**의 보정값을 "
                       "빌려 썼으니, 조명이 달랐다면 색이 틀릴 수 있습니다. 분석에서 빼는 것을 권합니다.")
        if light_flagged(f):
            r = f.props.get("chart_light", np.nan)
            st.error(f"차트 조명 불일치 ×{r:.2f}: 차트가 앞뒤 사진보다 "
                     f"{'어둡게(그늘)' if r < 1 else '밝게(반사·직사광)'} 찍혔습니다. 보정이 사진 전체를 "
                     f"{'과하게 밝혔' if r < 1 else '과하게 어둡게 했'}을 수 있으니 분석에서 빼세요.")

    if f.det is not None:
        img = full(f)
        st.markdown("##### 차트 검출과 색칸 비교")
        a, b, c = st.columns([1.1, 1, 1.5])
        a.image(draw_overlay(img, f.det, crop=True, max_side=600), width="stretch",
                caption="노란 선: 패드 외곽(크기 기준) · 하늘색: 색칸 창 · 흰 사각형: 샘플링 영역 · 분홍 점: A1")
        rb, ra = rectified(img, f.det, f.model, corrected=preview(f, max(img.shape[:2]))[1] if f.is_raw else None)
        b.image(rb, caption="정면으로 편 차트 — 보정 전", width="stretch")
        if ra is not None:
            b.image(ra, caption="보정 후", width="stretch")
        after_rgb = None if f.model is None else f.model.apply_srgb(f.det.rgb)
        c.image(swatches(f.det.rgb, after_rgb, f.de_after), width="stretch",
                caption="칸마다 [보정 전 | 보정 후 | 기준색] · 숫자는 보정 후 ΔE00")

        pdf = pd.DataFrame({"칸": ref.NAMES, "이름": ref.LABELS, "보정 전": f.de_before,
                            "보정 후 (LOOCV)": f.de_loo})
        long_ = pdf.melt(["칸", "이름"], var_name="구분", value_name="ΔE00")
        bar = (alt.Chart(long_, title="칸별 색 오차 ΔE00 (낮을수록 좋음 · 2 이하면 눈으로 거의 구분 불가)")
               .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
               .encode(alt.X("칸:N", sort=ref.NAMES, title=None), alt.XOffset("구분:N"),
                       alt.Y("ΔE00:Q"), alt.Color("구분:N", scale=alt.Scale(domain=["보정 전", "보정 후 (LOOCV)"],
                                                                          range=[BEFORE, AFTER]),
                                                legend=alt.Legend(title=None, orient="top")),
                       tooltip=["칸", "이름", "구분", alt.Tooltip("ΔE00:Q", format=".2f")])
               .properties(height=320))
        st.altair_chart(bar, width="stretch")

    st.markdown("##### 속성 변화 (보정 전 → 후)")
    p = f.props

    def fmt(v, d=1):
        return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"

    rows = [
        ("이미지 평균 밝기 L*", fmt(p.get("L_before")), fmt(p.get("L_after")), "사진 전체의 밝기"),
        ("차트 평균 색 오차 ΔE00", fmt(np.nanmean(f.de_before)) if f.de_before is not None else "—",
         fmt(np.nanmean(f.de_loo)) if f.de_loo is not None else "—", "보정 후는 LOOCV"),
        ("회색 칸 겉보기 색온도 (K)", fmt(p.get("cct_before"), 0), fmt(p.get("cct_after"), 0),
         "보정 후 ≈ 6500 K(sRGB 기준 백색)이면 색 틀어짐이 잡힌 것"),
        ("채널별 이득 R / G / B", "1 / 1 / 1",
         " / ".join(fmt(p.get(k), 2) for k in ("gain_R", "gain_G", "gain_B")), "보정이 각 채널을 몇 배 했는지"),
        ("크기 기준 (px/cm)", fmt(p.get("px_per_cm")), fmt(p.get("px_per_cm")), f"측정: {p.get('scale_src', '—')}"),
        ("노출 (EXIF)", f"{f.exif.get('exposure_s', '—')} s · F{f.exif.get('fnumber', '—')} · ISO {f.exif.get('iso', '—')}",
         "", "카메라가 기록한 촬영 조건"),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["항목", "보정 전", "보정 후", "설명"]), hide_index=True)

# ----- 시간에 따른 변화 -----
with tab_ts:
    st.caption("보정이 잘 됐다면 ‘보정 후’ 선은 평평해야 합니다. 보정 전 선이 출렁이는 만큼이 조명 변화입니다.")
    light_chart(df, S.light_tol)
    df = df[df["status"] != "dark"].copy()                  # 밤 사진은 값이 없음
    is_light = df["flags"].str.contains(LIGHT_FLAG, na=False)
    c1, c2 = st.columns(2)
    if (df["status"] == "neighbor").any() and c1.checkbox(
            "이웃 보정 사진 제외 (권장)", value=True, key="ex_ts",
            help="차트를 못 찾아 다른 사진의 보정값을 빌린 사진은 색이 틀릴 수 있습니다."):
        df = df[df["status"] != "neighbor"].copy()
        is_light = df["flags"].str.contains(LIGHT_FLAG, na=False)
    if is_light.any() and c2.checkbox("조명 불일치 사진 제외 (권장)", value=True, key="ex_ts_light",
                                      help="차트가 그늘·반사를 받은 사진은 보정 자체가 틀렸을 수 있습니다."):
        df = df[~is_light].copy()
    df["dE_b"] = pd.to_numeric(df["dE00_before"], errors="coerce")
    df["dE_a"] = pd.to_numeric(df["dE00_after_LOOCV"], errors="coerce")
    a, b = st.columns(2)
    with a:
        line_chart(df, [("dE_b", "보정 전"), ("dE_a", "보정 후 (LOOCV)")], "차트 색 오차", "평균 ΔE00",
                   [BEFORE, AFTER], zero=True)
        line_chart(df, [("cct_before", "보정 전"), ("cct_after", "보정 후")], "회색 칸 기준 겉보기 색온도",
                   "K", [BEFORE, AFTER])
        line_chart(df, [("px_per_cm", "px/cm")], "크기 기준 (바뀌면 카메라·카드가 움직인 것)", "px/cm", [AFTER])
    with b:
        line_chart(df, [("L_before", "보정 전"), ("L_after", "보정 후")], "이미지 평균 밝기", "L*", [BEFORE, AFTER])
        line_chart(df, [("exposure_gain", "밝기 배율")], "보정이 적용한 밝기 배율 (1 = 그대로)", "배", [AFTER])
        df["shift"] = np.hypot(pd.to_numeric(df["card_x"], errors="coerce") - pd.to_numeric(df["card_x"], errors="coerce").median(),
                               pd.to_numeric(df["card_y"], errors="coerce") - pd.to_numeric(df["card_y"], errors="coerce").median())
        line_chart(df, [("shift", "차트 위치 이동")], "차트 위치 변화 (중앙값 대비)", "px", [AFTER], zero=True)
    line_chart(df, [("wb_RG", "빨강/초록 이득비"), ("wb_BG", "파랑/초록 이득비")],
               "화이트밸런스 보정량 (1보다 크면 그 색을 더함 → 원래 그 색이 부족했던 조명)", "비율",
               ["#e34948", AFTER])

# ----- 모델 비교 -----
with tab_model:
    st.markdown("사진마다 24칸 중 **한 칸씩 빼고 보정식을 만든 뒤 그 칸을 맞혀 보는(LOOCV)** 방식으로 "
                "모델별 실제 성능을 비교했습니다. 값은 전체 사진의 중앙값입니다.")
    mdf = pd.DataFrame([{"모델": MODELS[k], "key": k, "LOOCV ΔE00 (중앙값)": v,
                         "자동 후보": "예" if k in AUTO_CANDIDATES else "수동만", "선택": "✅" if k == kind else ""}
                        for k, v in med.items()])
    a, b = st.columns([1, 1])
    a.dataframe(mdf.drop(columns="key"), hide_index=True,
                column_config={"LOOCV ΔE00 (중앙값)": st.column_config.NumberColumn(format="%.2f")})
    ch = (alt.Chart(mdf).mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
          .encode(alt.Y("모델:N", sort=None, title=None), alt.X("LOOCV ΔE00 (중앙값):Q"),
                  color=alt.condition(alt.datum.key == kind, alt.value(AFTER), alt.value("#c3c2b7")),
                  tooltip=["모델", alt.Tooltip("LOOCV ΔE00 (중앙값):Q", format=".2f")])
          .properties(height=260))
    b.altair_chart(ch, width="stretch")
    st.info("자동 추천은 성능 차이가 0.25 ΔE00 이내면 더 단순한 모델을 고릅니다. "
            "2차 다항식은 24칸 안에서는 잘 맞아도 차트에 없는 색(반짝이는 잎, 하이라이트)에서 튈 수 있어 "
            "자동 후보에서 뺐습니다. 한 실험 안에서는 모델을 바꾸지 말고 같은 모델을 쓰세요.")

# ----- 식물 지표 -----
with tab_plant:
    st.caption("보정된 사진에서 초록 영역(ExG)을 찾아 식물마다 나눕니다. 첫 사진은 0.8 cm 안의 잎을 한 개체로 묶고, "
               "그다음 사진부터는 앞 사진에서 그 식물이 있던 자리를 따라 나눠서 자라서 서로 닿아도 번호와 면적이 이어집니다. "
               "면적은 차트 높이 기준이라, 잎이 차트보다 높거나 낮으면 사이드바 **식물 지표 → 잎 높이 보정**에 "
               "높이를 넣으세요.")
    names = [f.name for f in frames]
    sel = st.selectbox("미리 볼 사진", names, key="plant_sel")
    f = frames[names.index(sel)]
    thr = st.slider("초록 판정 임계값 미리보기", 0.0, 0.3, S.exg_thr, 0.01, key="thr_live")
    before, after, clip, rec = preview(f, 1200, masks=True)
    if after is not None:
        kx = after.shape[1] / f.props["img_w"]
        quad = None if f.det is None else f.det.quad * kx
        ppc_f = (f.props.get("px_per_cm") or np.median([g.props["px_per_cm"] for g in good])) * kx
        prior = None
        if getattr(f, "plant_split", None) is not None and thr == S.exg_thr:   # 표·그래프와 같은 번호: 분석 때 나눈 자리 (track.py)
            from chartcal.track import load_snapshot
            prior = load_snapshot(f.plant_split)
        plants, mask = plant_metrics(after / 255.0, ppc_f, quad, thr, S.n_plants, clip=clip, recovered=rec, prior=prior)
        height.apply([SimpleNamespace(plants=plants, time=f.time)], getattr(S, "camera_height", 0.0),
                     getattr(S, "chart_height", 0.0), getattr(S, "heights", None))
        a, b = st.columns([3, 2])
        a.image(plant_overlay(after, mask, plants), width="stretch", caption="분홍 윤곽: 식물로 판정된 영역")
        if plants:
            num = lambda label, f="%.1f": st.column_config.NumberColumn(label, format=f)
            b.dataframe(pd.DataFrame(plants)[["id", "area_cm2", "glare_frac", "recon_frac", "L", "a", "b", "C", "h",
                                              "R", "G", "B", "dgci", "solidity", "fractal_dim",
                                              "n_tips", "tip_width", "tip_reach"]],
                        hide_index=True,
                        column_config={"id": "개체", "area_cm2": num("투영면적 cm²"),
                                       "glare_frac": num("반사 비율", "%.2f"),
                                       "recon_frac": num("복원 비율", "%.2f"), "L": num("명도 L*"), "a": num("적색도 a*"),
                                       "b": num("황색도 b*"), "C": num("채도 C*"), "h": num("색상각 h°"),
                                       "R": num("R", "%.0f"), "G": num("G", "%.0f"),
                                       "B": num("B", "%.0f"), "dgci": num("암녹색지수 DGCI", "%.3f"),
                                       "solidity": num("Solidity", "%.3f"), "fractal_dim": num("윤곽 복잡도 (D)", "%.3f"),
                                       "n_tips": num("측정 잎끝 수", "%d"), "tip_width": num("잎끝 폭 cm", "%.2f"),
                                       "tip_reach": num("잎끝 돌출 길이 cm", "%.2f")})
            b.caption("반사 비율: 센서가 포화됐거나 보정 뒤 흰색을 넘은 픽셀 비율 · 복원 비율: 그중 남은 채널과 주변 잎 색으로 되살리거나 색상을 지켜 눌러 담은 비율"
                      "(면적·그림에만 씀, 색은 포화 안 된 픽셀로만) · RGB는 보정된 sRGB 평균(0–255)")
            with b.expander("용어 설명"):
                st.dataframe(pd.DataFrame(
                    [(t.name, t.english, t.symbol, plain_unit(t.unit), t.definition, t.ref) for t in glossary(
                        ["area_cm2", "L", "a", "b", "C", "h", "dgci", "solidity", "fractal_dim", "tip_width",
                         "tip_reach", "n_tips"], extra=())],
                    columns=["형질", "영문", "기호", "단위", "정의", "출처"]), hide_index=True, width="stretch")
    if not S.plant:
        st.info("시계열 그래프를 보려면 사이드바의 **식물 지표 → 식물 면적·색 계산**을 켜고 "
                "**바뀐 설정으로 다시 계산**을 누르세요.")
    else:
        use = frames
        c1, c2 = st.columns(2)
        if any(g.status == "neighbor" for g in use) and c1.checkbox("이웃 보정 사진 제외 (권장)", value=True,
                                                                    key="ex_plant"):
            use = [g for g in use if g.status != "neighbor"]
        if any(light_flagged(g) for g in use) and c2.checkbox("조명 불일치 사진 제외 (권장)", value=True,
                                                              key="ex_plant_light"):
            use = [g for g in use if not light_flagged(g)]
        pids = sorted({p["id"] for g in use for p in g.plants}, key=plant_key)
        if pids:
            recs = [{"x": (g.time or i), "file": g.name, "개체": p["id"], "투영면적 cm²": p["area_cm2"],
                     "반사 비율": p.get("glare_frac", np.nan), "명도 L*": p["L"],
                     "적색도 a*": p.get("a", np.nan), "황색도 b*": p.get("b", np.nan), "채도 C*": p.get("C", np.nan),
                     "색상각 h°": p.get("h", np.nan), "암녹색지수 DGCI": p["dgci"],
                     "Solidity": p.get("solidity", np.nan), "윤곽 복잡도 (D)": p.get("fractal_dim", np.nan),
                     "잎끝 폭": p.get("tip_width", np.nan), "잎끝 돌출 길이": p.get("tip_reach", np.nan)}
                    for i, g in enumerate(use) for p in g.plants]
            pdf = pd.DataFrame(recs)
            if all(g.time for g in use):
                pdf["x"] = pd.to_datetime(pdf["x"])
            for metric, desc in (("투영면적 cm²", "생장이 멈추면 평평해짐"),
                                 ("반사 비율", "높은 사진은 L*·DGCI를 덜 믿을 것"), ("명도 L*", "낮아지면 어두워진 것"),
                                 ("적색도 a*", "음수일수록 초록 · 0 쪽이면 빨강·갈색 기운"), ("황색도 b*", "클수록 노랑"),
                                 ("채도 C*", "클수록 선명한 색"), ("색상각 h°", "90° 노랑 – 180° 초록"),
                                 ("암녹색지수 DGCI", "높아지면 진한 녹색"),
                                 ("Solidity", "투영면적 ÷ 볼록껍질 · 잎이 좁아지거나 말리면 줄어듦"),
                                 ("윤곽 복잡도 (D)", "가장자리가 잘게 꼬불꼬불할수록 커짐 (매끈하면 1)"),
                                 ("잎끝 폭", "잎끝 0.5 cm 평균 폭 · 위로 말리면 좁아짐"),
                                 ("잎끝 돌출 길이", "잎 사이 틈에서 튀어나온 길이 · 처지거나 말리면 짧아짐")):
                ch = (alt.Chart(pdf, title=f"{metric} — {desc}").mark_line(point=True, strokeWidth=2)
                      .encode(x_enc(pdf["x"]), alt.Y(f"{metric}:Q", scale=alt.Scale(zero=False)),
                              alt.Color("개체:N", legend=alt.Legend(orient="top")),
                              tooltip=["file", "개체", alt.Tooltip(f"{metric}:Q", format=".2f")])
                      .properties(height=320))
                st.altair_chart(ch, width="stretch")

# ----- 도움말 -----
with tab_help:
    st.markdown(f"""
### 이 앱이 하는 일
1. **차트 찾기** — 어두운 픽셀 속 사각형 구멍(검은 패드 안 색칸 창)을 후보로 잡고, 꼭짓점 배정 8가지(회전·뒤집기)마다
   24칸을 기준값에 맞춰 봐서 오차가 가장 작은 방향을 고릅니다. 카드가 기울어 있거나 어두운 흙 위에 있어도 찾습니다.
2. **색 보정** — 선형광 sRGB 공간에서 측정 24칸 → 기준 24칸 최소제곱 맞춤. 포화된 칸(0 또는 255 픽셀 20% 이상)은 제외.
3. **크기 기준** — 패드 외곽을 ‘패드 밝기와 배경 밝기의 중간값’ 경계로 재서 노출이 바뀌어도 같은 경계를 씁니다.
   패드가 배경과 붙어 안 보이면, 같은 폴더에서 패드로 잰 사진들로 색칸 창 크기를 역산해 씁니다.
4. **RAW** — 같은 이름의 RAW(.orf)가 있으면 현상하지 않은 센서 값(빛의 양에 정비례)으로 보정합니다. 고정 카메라는
   **joint** 모델(카메라 행렬 하나 + 사진별 빛 세기·색)이 칸이 여럿 포화된 사진도 보정합니다.
5. **햇빛 반사** — 잎에 붙은 반사(포화된 곳)는 면적에 넣습니다. 잎에서 초록만(또는 두 채널만) 포화된 픽셀은 남은 채널과
   주변 잎 색으로 날아간 채널을 계산해 **되살리고**, 세 채널이 다 포화된 잎 위 반사는 보정 사진에서 주변 잎 색으로 채웁니다.
   차트의 포화된 칸은 살아 있는 채널로 날아간 채널만 채우고, 펄라이트·반짝임은 센서 값과 맞는 가장 무채색에 가까운
   색으로 그립니다. 되살리거나 채운 픽셀은 면적·그림에만 쓰고, 색 지표는 센서가 직접 잰 픽셀로만 냅니다.
   **색상(hue)**은 반사·그늘에 흔들리지 않는 색 지표입니다(60 노랑 · 120 초록).
6. **식물 색 맞춤** (식물 지표를 켰을 때, 저장 그림만) — 햇빛·반사·그늘로 사진마다 달라 보이는 식물을, 같은 날 빛이
   고르게 퍼진 사진의 같은 식물 색에 맞춰 저장합니다. 잎 크기의 굵은 밝기·색만 맞추고 잎맥 같은 잔결은 그대로 둡니다.
   날짜마다 따로 맞추므로 날이 바뀌며 생긴 색 변화는 남습니다. 표(CSV)의 색 지표는 잰 값 그대로입니다.

### 잎 스캔 탭
떼어 낸 잎을 평평한 바닥에 서로 닿지 않게 펼쳐 찍은 사진을 잎마다 나눠 번호(위 줄부터 왼쪽→오른쪽)를 매기고 잽니다.
바닥 색을 위치마다 추정해 그보다 색이 다른 덩어리를 잎으로 보고, 자·라벨 같은 무채색 물체와 차트는 뺍니다.
차트가 있으면 색·크기를 차트로 맞추고, 없으면 입력한 px/cm로 크기만 맞춥니다 (색은 카메라 그대로).

### 지표 읽는 법
| 지표 | 뜻 |
|---|---|
| ΔE00 | 사람 눈 기준 색 차이. ≤1 거의 구분 불가, 2–3 자세히 보면 보임, ≥5 뚜렷함 |
| LOOCV | 한 칸씩 빼고 맞춘 뒤 그 칸을 예측한 오차 → 과적합을 걸러낸 실제 성능 |
| 겉보기 색온도 | 회색 칸 색으로 추정한 조명 색. 보정 후 약 6500 K면 중립 |
| 색상 (hue) | 잎 색의 방향(0 빨강 · 60 노랑 · 120 초록). 반사광·그늘·노출이 바뀌어도 거의 그대로 → 시계열에서 가장 믿을 만한 색 지표 |
| 반사 비율 | 식물 중 햇빛 반사로 센서가 포화된 비율 |
| 복원 비율 | 그중 남은 채널과 주변 잎 색으로 되살린 비율(면적·그림용). 색 지표는 포화 안 된 픽셀로만 내므로 반사 비율이 큰 사진의 L*·DGCI는 그늘진 부분 위주라 덜 믿을 것 |
| 밝기 배율 | 보정이 사진을 몇 배 밝게(>1) 또는 어둡게(<1) 했는지 |
| 차트 조명 | ‘차트 밝기 ÷ 장면 밝기’를 앞뒤 ±6장의 중앙값과 비교한 값. 1이면 차트가 식물과 같은 빛을 받은 것, 작으면 그늘, 크면 반사·직사광. 허용 범위(기본 ±25%)를 넘으면 경고 |

### 촬영 팁 (온실 타임랩스)
- 차트는 **잎과 같은 높이**, 화면 가장자리보다 **중앙 쪽**, 그늘·직사광 경계에 걸치지 않게.
- 색칸 한 변이 **최소 15 px** 이상 찍히게 (TG-7 4000 px 폭, 높이 50 cm 정도면 충분).
- 화이트밸런스·ISO·노출 보정 고정, 노출 평활화 끔, 손떨림 보정 끔.
- 흰 칸(A4)이 하얗게 날아가면 그 칸은 자동으로 빠지지만, 여러 칸이 날아가면 보정이 부정확해집니다.

### 비슷한 도구와 비교 (벤치마킹)
| 도구 | 하는 일 | 이 앱에서 가져온 것 |
|---|---|---|
| Calibrite(구 X-Rite) ColorChecker Camera Calibration | 차트 사진으로 RAW용 카메라 프로파일(DCP/ICC) 생성 | 기준값 기반 보정, 칸별 비교 |
| PlantCV | 식물 영상 파이썬 라이브러리: 컬러카드 검출·색 보정·크기 마커 | 색 보정 + 크기 환산 + 식물 지표 흐름 |
| colour-checker-detection | 컬러체커 자동 검출(분할/딥러닝) | 자동 검출 (이 카드처럼 칸 사이 틈이 없는 미니 차트용으로 따로 구현) |
| Imatest (상용) | 차트 ΔE 보고서, 색 정확도 분석 | ΔE00 칸별 막대, 모델별 오차 비교 |
| Lightroom | 전후 비교 보기 | 끌어서 보는 전후 비교 슬라이더 |
| — | (타임랩스 전용 기능) | 프레임별 조명·크기·위치 변화 추적, 차트 미검출 프레임 보정 대체, 카메라 이동 경고 |

### 한계
- 차트를 못 찾은 사진의 ‘이웃 보정’은 조명이 비슷할 때만 맞습니다.
- 식물 지표는 초록 임계값 기반의 단순 분할(베타)입니다. 붉어진 잎·흙 위 그림자에서는 임계값 조정이 필요합니다.
- 색칸 창 크기(기본 {ref.WINDOW_LONG_CM}×{ref.WINDOW_SHORT_CM} cm)는 사진에서 추정한 값입니다. 자로 재서
  `chartcal/reference.py`에 넣으면 패드가 안 보이는 사진의 크기 기준이 더 정확해집니다.

---
ColorCal 버전 **{chartcal.__version__}**
""")
