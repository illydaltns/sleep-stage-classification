"""EEG ile uyku evresi sınıflandırma — ders sunumu ve canlı demo (Aşama 08).

Çalıştırma (proje kökünde):  streamlit run app/streamlit_app.py
Renk kuralı: yalnız açık zeminler ve canlı açık tonlar; koyu dolgu yok, yazı siyah.
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import inference

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["W", "N1", "N2", "N3", "REM"]
NAMES = {"W": "Uyanıklık", "N1": "N1 · hafif uyku", "N2": "N2 · uyku", "N3": "N3 · derin uyku", "REM": "REM"}
STAGE_COLORS = {"W": "#FFB000", "N1": "#FE6100", "N2": "#22A884", "N3": "#3FA9F5", "REM": "#DC267F"}
ORANGE, GREEN, SKY, MAGENTA, AMBER, GREY = "#FF8C42", "#22A884", "#7FC8F8", "#DC267F", "#FFB000", "#C9C9C9"

st.set_page_config(page_title="EEG ile uyku evresi sınıflandırma", page_icon="🌙", layout="wide")
st.markdown("""
<style>
html, body, [class*="css"], .stMarkdown, p, li, label { font-size: 21px !important; color: #000000; }
h1 { font-size: 46px !important; } h2 { font-size: 36px !important; } h3 { font-size: 28px !important; }
.block-container { padding-top: 1.6rem; max-width: 1500px; }
.card { background: #FFF4E8; border: 3px solid #FF8C42; border-radius: 16px; padding: 18px 22px; margin-bottom: 10px; }
.card.green { background: #E9F8F2; border-color: #22A884; }
.card.sky { background: #EAF6FE; border-color: #3FA9F5; }
.card.pink { background: #FDEAF3; border-color: #DC267F; }
.card .big { font-size: 44px; font-weight: 700; line-height: 1.1; }
.card .small { font-size: 19px; }
.pill { display: inline-block; padding: 4px 14px; border-radius: 999px; font-weight: 600; margin: 2px 4px; }
[data-testid="stMetricValue"] { font-size: 42px !important; }
[data-testid="stMetricLabel"] p { font-size: 20px !important; }
table td, table th { font-size: 19px !important; }
button[data-baseweb="tab"] p { font-size: 21px !important; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


def card(value, label, tone=""):
    st.markdown(f'<div class="card {tone}"><div class="big">{value}</div><div class="small">{label}</div></div>',
                unsafe_allow_html=True)


def stage_pills():
    st.markdown(" ".join(f'<span class="pill" style="background:{STAGE_COLORS[k]}33;border:2px solid {STAGE_COLORS[k]}">'
                         f'{NAMES[k]}</span>' for k in LABELS), unsafe_allow_html=True)


def chart(c, height=380):
    if height is not None:
        c = c.properties(height=height)
    return (c
            .configure(background="#FFFFFF", padding={"left": 16, "right": 8, "top": 8, "bottom": 8})
            .configure_axis(labelFontSize=17, titleFontSize=18, labelColor="#000000", titleColor="#000000",
                            gridColor="#EEEEEE", domainColor="#BBBBBB", tickColor="#BBBBBB")
            .configure_legend(labelFontSize=17, titleFontSize=17, labelColor="#000000", titleColor="#000000")
            .configure_title(fontSize=21, color="#000000", anchor="start")
            .configure_view(stroke=None))


def stage_scale():
    return alt.Scale(domain=LABELS, range=[STAGE_COLORS[k] for k in LABELS])


def fmt(x, digits=3):
    return f"{x:.{digits}f}".replace(".", ",")


@st.cache_data
def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


@st.cache_data
def read_csv(path):
    return pd.read_csv(ROOT / path)


@st.cache_data
def eeg_examples():
    if not inference.available():
        return None
    meta = inference.metadata()
    pick = meta[meta.valid & meta.final_role.eq("train") & meta.recording.eq(meta.recording.iloc[0])]
    rows = []
    for k, label in enumerate(LABELS):
        sel = pick[pick.label_id.eq(k)]
        if sel.empty:
            continue
        r = int(sel.row.iloc[len(sel) // 2])
        x = inference.raw_epoch(r)
        rows.append(pd.DataFrame({"saniye": np.arange(3000) / 100, "µV": x, "evre": label}))
    return pd.concat(rows)


# ---------------------------------------------------------------- bölümler
def problem():
    st.title("🌙 EEG ile uyku evresi sınıflandırma")
    st.subheader("Yapay sinir ağları dersi · proje sunumu")
    st.markdown("""
**Problem.** Uyku uzmanları bir gecelik kaydı **30 saniyelik bölümlere** ayırıp her bölüme elle bir evre verir.
Bir gece ≈ 1.000 bölüm demektir; saatler süren, yorucu ve kişiden kişiye değişen bir iş.

**Amaç.** Tek bir EEG kanalından her 30 saniyelik bölümün evresini **otomatik** tahmin eden bir sinir ağı kurmak
ve bunu **hiç görmediği kişiler** üzerinde dürüstçe ölçmek.
""")
    stage_pills()
    st.markdown(" ")
    res = read_json("experiments/stage07_final_test/test_results.json")["final_test"]
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("5", "uyku evresi (W, N1, N2, N3, REM)")
    with c2: card("78", "katılımcı · 153 gece", "sky")
    with c3: card("15.605", "parametreli CNN–LSTM", "green")
    with c4: card(fmt(res["macro_f1"]), "bağımsız test Macro-F1", "pink")


def dataset():
    st.header("Veri seti: Sleep-EDF Expanded (Sleep Cassette)")
    st.markdown("""
- PhysioNet'te açık veri: **78 kişi, 153 gece, 306 EDF dosyası** (≈ 3.470 saat kayıt).
- Kullandığımız kanal: **EEG Fpz–Cz, 100 Hz** → her 30 sn'lik bölüm **3.000 örnek**.
- Uzman etiketleri: W, N1, N2, N3/N4 (→ **N3** olarak birleştirildi), REM. Hareket ve puanlanmamış bölümler çıkarıldı.
""")
    dist = read_csv("reports/eda/full_sleep_cassette/class_distribution.csv")
    dist = dist[dist.scenario.isin(["Beş sınıf", "Beş sınıf + 30 dk"])].copy()
    dist["durum"] = dist.scenario.map({"Beş sınıf": "Tüm kayıt", "Beş sınıf + 30 dk": "Uykunun ±30 dk'sı"})
    c1, c2, c3 = st.columns([2, 2, 2])
    for col, name in ((c1, "Tüm kayıt"), (c2, "Uykunun ±30 dk'sı")):
        part = dist[dist.durum.eq(name)]
        bars = alt.Chart(part).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("label:N", sort=LABELS, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("percent:Q", title="Bölümlerin %'si", scale=alt.Scale(domain=[0, 75])),
            color=alt.Color("label:N", scale=stage_scale(), legend=None),
            tooltip=["label", alt.Tooltip("percent:Q", format=".1f"), "epochs"])
        txt = alt.Chart(part).mark_text(dy=-12, fontSize=17, color="#000000").encode(
            x=alt.X("label:N", sort=LABELS), y="percent:Q", text=alt.Text("percent:Q", format=".0f"))
        with col:
            st.altair_chart(chart((bars + txt).properties(title=name), 340), use_container_width=True)
    with c3:
        st.markdown("""
**Sınıf dengesizliği büyük sorun.**

- Tüm kayıtta bölümlerin **%69'u uyanıklık (W)**: kayıtlar uykudan saatler önce başlıyor.
- Eğitimde uykunun 30 dk öncesi/sonrası dışındaki W kırpıldı (**Wake30**).
- **N1** ve **N3** az ve öğrenmesi zor evreler.
""")
    ex = eeg_examples()
    if ex is not None:
        st.subheader("Her evreden bir 30 saniyelik EEG örneği")
        line = alt.Chart(ex).mark_line(strokeWidth=1).encode(
            x=alt.X("saniye:Q", title="saniye"), y=alt.Y("µV:Q", title="µV"),
            color=alt.Color("evre:N", scale=stage_scale(), legend=None),
            row=alt.Row("evre:N", sort=LABELS, title=None, header=alt.Header(labelFontSize=19, labelColor="#000000")))
        st.altair_chart(chart(line.properties(width=820, height=85), None))


def preprocessing():
    st.header("Ön işleme ve veri ayrımı")
    c1, c2, c3 = st.columns(3)
    with c1: card("54 kişi", "eğitim · 133.309 hedef bölüm (Wake30)")
    with c2: card("12 kişi", "doğrulama · 65.082 bölüm · model seçimi", "sky")
    with c3: card("12 kişi", "test · 65.377 bölüm · yalnız bir kez", "pink")
    st.markdown("""
**Kişi bazlı ayrım.** Aynı kişinin iki gecesi asla farklı kümelere düşmez → model, **tanımadığı insanlarda** ölçülür (veri sızıntısı yok).

**Adımlar**
1. EDF okunur, SHA-256 ile dosyalar doğrulanır, etiketler 30 sn'lik bölümlere hizalanır.
2. **Kalite kapısı:** sabit/kırpılmış sinyal, kayıt dışı ve geçersiz bölümler işaretlenir.
3. **Normalizasyon:** ortalama ve standart sapma **yalnız eğitim kişilerinden** hesaplanır, doğrulama ve teste aynen uygulanır.
4. **Nedensel bağlam:** her hedef bölüm için aynı gecenin **önceki 4 bölümü** de modele verilir (toplam 150 sn). Gece başında eksik bağlam maskelenir; **gelecek bölüm hiç kullanılmaz**.
""")
    st.info("Test kümesi, model ve protokol kilitlenene kadar tamamen kapalı tutuldu (Aşama 07).")
    with st.expander("Neden 12 kişilik tek test kümesi, neden çapraz doğrulama (k-fold) yok?"):
        st.markdown("""
- **Ayrım rastgele değil, dengeli:** 54/12/12 kişiler yaş grubu, gece sayısı ve evre dağılımı dengelenecek şekilde
  6.000 denemeyle seçildi; 12 kişi verinin ≈ %15'i (24 gece, 65.377 bölüm).
- **Hesaplama bütçesi:** her eğitim dizüstü CPU'da ≈ 20–60 dk; her karar zaten 3 seed ile verildi.
  4 katlı çapraz doğrulama bunu 4 ile çarpardı. Planda "bütçe uygunsa 4 dış kat" seçeneği vardı, bütçe yetmediği için yapılmadı.
- **Seed tekrarı** modelin rastgele başlangıca duyarlılığını ölçüyor (test SS ±0,003), fakat **kişi seçimine
  duyarlılığı ölçmüyor**: kişi bazında test Macro-F1 0,54–0,83 arasında değişiyor.
- Bu yüzden test sonucunu tek bir tahmin olarak raporluyoruz; kişi bazlı çapraz doğrulama ilk gelecek çalışma maddesi.
""")


def architecture():
    st.header("Model: CNN + LSTM (E06)")
    steps = [("1 · Giriş", "5 bölüm × 30 sn<br>5 × 3.000 örnek<br>(şimdiki + önceki 4)", "#FFF4E8", "#FF8C42"),
             ("2 · 1D-CNN", "her bölüme aynı filtreler<br>3 evrişim katmanı (12→16→24)<br>BatchNorm · ReLU · MaxPool<br>→ 48 özellik", "#E9F8F2", "#22A884"),
             ("3 · LSTM", "32 gizli birim<br>bölümleri sırayla okur<br>yalnız geçmiş (nedensel)", "#EAF6FE", "#3FA9F5"),
             ("4 · Çıkış", "Dropout 0,15<br>Lineer 32 → 5<br>Softmax", "#FDEAF3", "#DC267F"),
             ("5 · Tahmin", "W · N1 · N2<br>N3 · REM<br>+ olasılıklar", "#FFF8D6", "#FFB000")]
    html = '<div style="display:flex;align-items:stretch;gap:6px;margin:8px 0 18px 0">'
    for k, (title, body, bg, line) in enumerate(steps):
        if k:
            html += '<div style="align-self:center;font-size:40px;font-weight:700;color:#FF8C42">➜</div>'
        html += (f'<div style="flex:1;background:{bg};border:3px solid {line};border-radius:16px;padding:14px">'
                 f'<div style="font-size:24px;font-weight:700">{title}</div>'
                 f'<div style="font-size:19px;line-height:1.35;margin-top:6px">{body}</div></div>')
    st.markdown(html + "</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
**Neden CNN?** Ham EEG'den uyku iğcikleri, K-kompleksleri, yavaş dalgalar ve alfa ritmi gibi
**yerel dalga biçimlerini** filtreler kendisi öğrenir; elle özellik çıkarmaya gerek kalmaz.

**Neden LSTM?** Uzmanlar da önceki bölümlere bakar: evreler **geçiş kuralları** izler (ör. W → N1 → N2).
LSTM bu sıralı bağlamı taşır.
""")
    with c2:
        st.markdown("""
**Boyut:** toplam **15.605 parametre** — CNN 4.944, LSTM 10.496, çıkış 165.
Küçük model → dizüstü CPU'da eğitildi; bir gecenin tahmini saniyeler sürer.

**Ağırlıklar:** tüm ağ rastgele başlatıldı ve **uçtan uca** birlikte eğitildi (E06).

**Nedensellik:** model yalnız şimdiki ve önceki 4 bölümü görür, yani kayıt sürerken
(çevrimiçi) de kullanılabilir.
""")


def training():
    st.header("Modeli nasıl eğittik?")
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("AdamW", "öğrenme oranı 0,001 · weight decay 0,0001")
    with c2: card("32", "bölüm/batch · epoch başına 4.166 adım", "sky")
    with c3: card("Patience 3", "3 epoch iyileşme yoksa dur", "green")
    with c4: card("CPU", "GPU yok · dizüstü bilgisayarda eğitildi", "pink")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
**Eğitim döngüsü**
- Her adımda 32 bölümlük batch → tahmin → çapraz entropi kaybı → **geri yayılım** ile tüm ağ (CNN + LSTM) birlikte güncellendi.
- Patlamayı önlemek için gradyan normu 1 ile sınırlandı.
- Her deney **3 farklı seed** ile tekrarlandı; sonuçlar tekrarlanabilir (deterministik).
""")
    with c2:
        st.markdown("""
**Erken durdurma ve model seçimi**
- Her epoch sonunda 12 doğrulama kişisinde **Macro-F1** ölçüldü.
- En iyi skor `best.pt` olarak saklandı; son epoch değil **en iyi epoch** kullanıldı.
- 3 epoch üst üste iyileşme olmayınca eğitim durdu → ezberlemeye (overfitting) karşı koruma.
""")
    hist = read_json("experiments/cnn_lstm_stage06_3/E06_s20261212/evaluation.json")["history"]
    rows = [{"epoch": h["epoch"], "Macro-F1": h["macro_f1"], "kayıp": h["loss"]} for h in hist if h["kind"] == "epoch"]
    extra = read_csv("experiments/cnn_lstm_stage06_6/E06_c5_s20261212/history.csv")
    start = rows[-1]["epoch"]
    rows += [{"epoch": start + int(r.extra_epoch), "Macro-F1": r.macro_f1, "kayıp": r.loss} for r in extra.itertuples()]
    curve = pd.DataFrame(rows)
    best = curve.loc[curve["Macro-F1"].idxmax()]
    st.subheader(f"Nihai modelin eğitim seyri (seed 20261212): en iyi epoch {int(best.epoch)}, "
                 f"sonraki 3 epoch iyileşmedi → durdu")
    base = alt.Chart(curve).encode(x=alt.X("epoch:O", title="epoch", axis=alt.Axis(labelAngle=0)))
    f1 = base.mark_line(point=alt.OverlayMarkDef(size=130, filled=True, color=ORANGE), color=ORANGE, strokeWidth=4).encode(
        y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[0.70, 0.79]), title="Doğrulama Macro-F1"),
        tooltip=["epoch", alt.Tooltip("Macro-F1:Q", format=".4f")])
    star = alt.Chart(pd.DataFrame([best])).mark_point(shape="diamond", size=650, filled=True, color=MAGENTA).encode(
        x="epoch:O", y="Macro-F1:Q")
    text = alt.Chart(pd.DataFrame([best])).mark_text(dy=-28, fontSize=19, color="#000000").encode(
        x="epoch:O", y="Macro-F1:Q", text=alt.value(f"best.pt  {best['Macro-F1']:.4f}"))
    st.altair_chart(chart(f1 + star + text, 360))


EXPERIMENTS = [
    ("05", "Tek bölüm CNN: tüm veri (E01) / Wake kırpma (E02) / sınıf ağırlığı (E03)", "0,696 / 0,705 / 0,684",
     "E02 seçildi", "Fazla W kırpılınca az görülen evreler daha iyi öğrenildi; sınıf ağırlığı W ve N2'yi bozdu"),
    ("06.1", "Bağlamsız (E04-A) / 5 bölüm LSTM bağlamı (E04-B)", "0,702 / 0,750", "Bağlam eklendi",
     "+0,048; 12 doğrulama kişisinin 12'sinde de iyileşme"),
    ("06.3", "Dondurulmuş CNN + LSTM (E04-B) / tüm ağ uçtan uca (E06)", "0,762 / 0,768", "E06 seçildi",
     "Uçtan uca eğitim daha yüksek; 3 seed'in 2'sinde önde"),
    ("06.4", "Ek eğitim: sabit LR / ReduceLROnPlateau", "0,768 → 0,772", "Ek eğitim tutuldu",
     "Bir seed iyileşti; iki kol aynı ağırlıkları seçti → LR zamanlayıcı elendi"),
    ("06.5", "İkinci kanal Pz–Oz eklendi", "0,767", "Elendi", "Genel skor artmadı, N3 recall düştü, eğitim yavaşladı"),
    ("06.6", "Bağlam 150 sn → 300 sn (10 bölüm)", "0,7734 / 0,7726", "5 bölüm korundu",
     "+0,0008 fark gürültü içinde; eğitim 2,4× yavaş; N1 üç seed'de de düştü"),
    ("06.7-A", "Sınıf ağırlıklı çapraz entropi", "0,765", "Elendi", "N1 recall ↑, precision ↓; aday geçilemedi"),
    ("06.7-B", "Focal Loss (γ = 2)", "0,767", "Elendi", "Aday geçilemedi"),
]


def experiments():
    st.header("Deneyler: neyi denedik, neyi neden eledik?")
    st.markdown("Her deney **3 seed** (20261210–20261212) ve **aynı 12 doğrulama kişisi** ile yapıldı. "
                "Karar ölçütü: ortalama doğrulama Macro-F1. Test kümesi hiçbir kararda kullanılmadı.")
    head = "".join(f'<th style="text-align:left;padding:8px 10px;border-bottom:3px solid #FF8C42">{h}</th>'
                   for h in ("Aşama", "Ne denendi", "Doğrulama Macro-F1", "Karar", "Neden"))
    body = ""
    for k, (stage, what, score, decision, why) in enumerate(EXPERIMENTS):
        kept = decision != "Elendi"
        pill = (f'<span class="pill" style="background:{"#E9F8F2" if kept else "#FDEAF3"};'
                f'border:2px solid {GREEN if kept else MAGENTA}">{"✅" if kept else "❌"} {decision}</span>')
        bg = "#FFFFFF" if k % 2 else "#FFF9F2"
        body += (f'<tr style="background:{bg}"><td style="padding:8px 10px;font-weight:700">{stage}</td>'
                 f'<td style="padding:8px 10px">{what}</td><td style="padding:8px 10px;white-space:nowrap">{score}</td>'
                 f'<td style="padding:8px 10px;white-space:nowrap">{pill}</td><td style="padding:8px 10px">{why}</td></tr>')
    st.markdown(f'<table style="width:100%;border-collapse:collapse;font-size:18px">'
                f'<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>', unsafe_allow_html=True)
    steps = pd.DataFrame([
        ("CNN (E02)", 0.7053, "doğrulama"), ("+ LSTM bağlamı (06.1)", 0.7497, "doğrulama"),
        ("E04-B (06.3)", 0.7617, "doğrulama"), ("E06 uçtan uca", 0.7681, "doğrulama"),
        ("E06 c5 · nihai aday", 0.7726, "doğrulama"),
        ("Bağımsız test", read_json("experiments/stage07_final_test/test_results.json")["final_test"]["macro_f1"], "test")],
        columns=["model", "Macro-F1", "küme"])
    bars = alt.Chart(steps).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        y2=alt.datum(0.6),
        x=alt.X("model:N", sort=list(steps.model), title=None, axis=alt.Axis(labelAngle=0, labelLimit=240)),
        y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[0.6, 0.8]), title="Macro-F1", axis=alt.Axis(format=".2f")),
        color=alt.Color("küme:N", scale=alt.Scale(domain=["doğrulama", "test"], range=[SKY, ORANGE]),
                        legend=alt.Legend(orient="top", title=None)))
    labels = alt.Chart(steps).mark_text(dy=-14, fontSize=19, color="#000000").encode(
        x=alt.X("model:N", sort=list(steps.model)), y="Macro-F1:Q", text=alt.Text("Macro-F1:Q", format=".3f"))
    st.subheader("Modelin gelişimi")
    st.altair_chart(chart(bars + labels, 380))


def final_test():
    res = read_json("experiments/stage07_final_test/test_results.json")
    seed = str(res["final_seed"])
    test, val = res["test"][seed], res["validation"][seed]
    st.header("Nihai model ve bağımsız test")
    st.markdown(f"""
**Nihai model: E06 c5, seed {seed}** — tek kanal Fpz–Cz, 150 sn nedensel bağlam.
Seçim kuralı (testten önce kilitlendi): üç adaydan **doğrulama Macro-F1'ı en yüksek** olan ({fmt(val['macro_f1'], 4)}).
Test kümesi **12 yeni kişi, 24 gece, {res['test_counts']['epochs']:,} bölüm** — yalnız bir kez değerlendirildi.
""".replace("65,377", "65.377"))
    c1, c2, c3, c4 = st.columns(4)
    with c1: card(fmt(test["macro_f1"]), "Test Macro-F1", "pink")
    with c2: card(fmt(test["accuracy"]), "Test accuracy")
    with c3: card(fmt(test["kappa"]), "Cohen κ (uzmanla uyum)", "green")
    s = res["three_seed_test_summary"]["macro_f1"]
    with c4: card(f"{fmt(s['mean'])} ± {fmt(s['sd'])}", "3 seed test ortalaması", "sky")
    c1, c2 = st.columns([1, 1])
    cm = np.asarray(test["confusion"], dtype=float)
    rates = cm / cm.sum(1, keepdims=True)
    heat = pd.DataFrame([{"uzman": LABELS[i], "tahmin": LABELS[j], "oran": rates[i, j], "adet": int(cm[i, j])}
                         for i in range(5) for j in range(5)])
    with c1:
        st.subheader("Karışıklık matrisi (satır = uzman)")
        base = alt.Chart(heat).encode(x=alt.X("tahmin:N", sort=LABELS, title="Model tahmini", axis=alt.Axis(labelAngle=0)),
                                      y=alt.Y("uzman:N", sort=LABELS, title="Uzman etiketi"))
        rect = base.mark_rect(stroke="#FFFFFF", strokeWidth=2).encode(
            color=alt.Color("oran:Q", scale=alt.Scale(domain=[0, 1], range=["#FFFFFF", "#FFE3C2", "#FFB36B", "#FF8C42"]),
                            legend=None), tooltip=["uzman", "tahmin", "adet", alt.Tooltip("oran:Q", format=".1%")])
        txt = base.mark_text(fontSize=20, color="#000000").encode(text=alt.Text("oran:Q", format=".0%"))
        st.altair_chart(chart(rect + txt, 430))
    with c2:
        st.subheader("Evre bazında F1")
        f1 = pd.DataFrame([{"evre": c["label"], "küme": k, "F1": c["f1"]}
                           for k, d in (("doğrulama", val), ("test", test)) for c in d["classes"]])
        bars = alt.Chart(f1).mark_bar().encode(
            x=alt.X("evre:N", sort=LABELS, title=None, axis=alt.Axis(labelAngle=0)), xOffset="küme:N",
            y=alt.Y("F1:Q", scale=alt.Scale(domain=[0, 1.05])),
            color=alt.Color("küme:N", scale=alt.Scale(domain=["doğrulama", "test"], range=[SKY, ORANGE]),
                            legend=alt.Legend(orient="top", title=None)))
        txt = alt.Chart(f1).mark_text(dy=-12, fontSize=14, color="#000000").encode(
            x=alt.X("evre:N", sort=LABELS), xOffset="küme:N", y="F1:Q", text=alt.Text("F1:Q", format=".2f"))
        st.altair_chart(chart(bars + txt, 430))
    st.markdown("""
- **W** neredeyse kusursuz (F1 0,98). **N2** iyi (0,81).
- **N1 en zor evre** (0,47): gerçek N1'lerin üçte biri N2 sanılıyor — N1 bir geçiş evresi, uzmanlar da en az bunda anlaşıyor.
- Doğrulamadan teste ≈ 0,04 düşüş: **yeni kişilere genellemenin** beklenen bedeli. Doğrulamada en iyi seed testte de en iyi çıktı.
""")
    people = pd.DataFrame(test["participants"])
    bars = alt.Chart(people).mark_bar(color=ORANGE).encode(
        y=alt.Y("subject:N", sort="-x", title="Test kişisi"), x=alt.X("macro_f1:Q", scale=alt.Scale(domain=[0, 1]),
        title="Macro-F1"), tooltip=["subject", "epochs", alt.Tooltip("macro_f1:Q", format=".3f")])
    rule = alt.Chart(pd.DataFrame({"x": [test["macro_f1"]]})).mark_rule(color=MAGENTA, strokeWidth=3,
                                                                       strokeDash=[8, 5]).encode(x="x:Q")
    st.subheader("Kişi bazında test skoru (kesikli çizgi: tüm test)")
    st.altair_chart(chart(bars + rule, 420))
    st.subheader("Literatürle karşılaştırma (Sleep-EDF, tek EEG kanalı)")
    lit = pd.DataFrame([
        ["DeepSleepNet (2017)", "SC39, 20 kat", "Fpz–Cz", "≈ 21 M", "%82,0", "0,769", "0,76"],
        ["U-Time (2019)", "SC153, 10 kat", "Fpz–Cz", "tam evrişimli U-Net", "—", "0,76", "—"],
        ["IITNet (2020)", "SC39, kişi bazlı ÇD", "Fpz–Cz", "ResNet-50 + LSTM", "%83,9", "0,776", "0,78"],
        ["RefineSleepNet (2026)", "SC153, 10 kat", "Fpz–Cz + EOG", "U-Net ×2", "%83,5", "0,781", "—"],
        ["**Bizim model**", "SC153, 12 kişilik tek test", "Fpz–Cz", "**15.605**", "%90,0*", "**0,737**", "0,80*"],
    ], columns=["Çalışma", "Veri / değerlendirme", "Kanal", "Parametre", "Doğruluk", "Macro-F1", "Kappa"])
    st.table(lit.set_index("Çalışma"))
    st.markdown("""
- Macro-F1'imiz yayınlanmış modellerin **≈ 0,03–0,04 altında**; buna karşılık model **binlerce kat küçük**,
  yalnız **geçmiş 5 bölüme** bakıyor (çift yönlü değil, gerçek zamanlı çalışabilir) ve dizüstü CPU'da eğitildi.
- \\* Doğruluk ve kappa doğrudan karşılaştırılamaz: biz tüm geçerli kaydı test ettik (uyanıklık çok), çalışmaların çoğu
  uykunun ±30 dk çevresini kırpıyor. Kat düzenleri de farklı; sayılar yazarların kendi protokollerine aittir.
""")


def sleep_report(stages):
    """Night summary from a per-epoch list of stage names (None = not scored)."""
    sleep = [i for i, x in enumerate(stages) if x not in ("W", None)]
    if not sleep:
        return {}
    onset = sleep[0]
    rem = next((i for i in range(onset, len(stages)) if stages[i] == "REM"), None)
    period = stages[onset:sleep[-1] + 1]
    out = {"Toplam uyku süresi (dk)": len(sleep) / 2,
           "Uykuya dalış (kayıttan itibaren, dk)": onset / 2,
           "REM gecikmesi (dk)": (rem - onset) / 2 if rem is not None else float("nan"),
           "Uyku içi uyanıklık (dk)": period.count("W") / 2}
    for k in ("N1", "N2", "N3", "REM"):
        out[f"{k} süresi (dk)"] = stages.count(k) / 2
    return out


def macro_f1(y, p):
    scores = []
    for k in range(5):
        tp, fp, fn = np.sum((y == k) & (p == k)), np.sum((y != k) & (p == k)), np.sum((y == k) & (p != k))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(scores))


@st.cache_resource(show_spinner="Model geceyi puanlıyor…", max_entries=4)
def score_night(psg_path, hyp_path):
    import time
    t = time.perf_counter()
    x, ok, labels = inference.read_night(Path(psg_path), Path(hyp_path) if hyp_path else None)
    positions = np.flatnonzero(ok)
    probs = np.full((len(x), 5), np.nan, dtype=np.float32)
    probs[positions] = inference.predict_epochs(x, ok, positions)
    return {"x": x, "ok": ok, "labels": labels, "probs": probs, "seconds": time.perf_counter() - t}


def saved_upload(upload, folder):
    import hashlib
    data = upload.getvalue()
    path = folder / hashlib.sha256(data).hexdigest()[:16] / upload.name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def demo():
    import tempfile
    st.header("Canlı demo: kaydı siz verin, model puanlasın")
    if not inference.available() and not inference.RAW.is_dir():
        st.warning("Demo için veri gerekli (kurulum rehberindeki veri indirme adımı).")
    source = st.radio("Gece kaynağı", ["📂 Kendi EDF dosyamı yükleyeceğim", "🗄️ Arşivden bir test gecesi seçeceğim"],
                      horizontal=True)
    psg = hyp = None
    if source.startswith("📂"):
        c1, c2 = st.columns(2)
        with c1: up_psg = st.file_uploader("PSG kaydı (…-PSG.edf) · zorunlu", type=["edf"])
        with c2: up_hyp = st.file_uploader("Uzman hipnogramı (…-Hypnogram.edf) · isteğe bağlı", type=["edf"])
        st.caption("Sleep-EDF biçiminde bir gece: EEG Fpz–Cz, 100 Hz. Hipnogram verilirse model uzmanla karşılaştırılır.")
        if up_psg is None:
            st.info("Bir PSG dosyası yükleyin ya da yukarıdan arşivden bir test gecesi seçin.")
            return
        folder = Path(tempfile.gettempdir()) / "uyku_demo"
        psg = saved_upload(up_psg, folder)
        if up_hyp is not None:
            hyp = saved_upload(up_hyp, folder)
    else:
        preds = read_csv(f"experiments/stage07_final_test/test_predictions_s{inference.lock()['final_seed']}.csv")
        nights = sorted(preds.recording.unique())
        rec = st.selectbox("Test gecesi (bu 12 kişi eğitimde hiç kullanılmadı)", nights,
                           format_func=lambda r: f"{r}  ·  kişi {r[:5]}")
        psg, hyp = inference.archive_pair(rec)
        if psg is None:
            st.warning("Bu gecenin EDF dosyası yerelde yok (data/raw/sleep_edf).")
            return
    try:
        night = score_night(str(psg), str(hyp) if hyp else None)
    except Exception as error:  # user files may be malformed
        st.error(f"Dosya okunamadı: {error}")
        return
    x, ok, labels, probs = night["x"], night["ok"], night["labels"], night["probs"]
    pred = np.where(ok, np.nan_to_num(probs, nan=-1).argmax(1), -1)
    model_stages = [LABELS[p] if p >= 0 else None for p in pred]
    has_expert = labels is not None
    scored = ok & (labels >= 0) if has_expert else ok

    c = st.columns(4)
    with c[0]: card(f"{len(x) * 30 / 3600:.1f} sa".replace(".", ","), f"kayıt · {len(x)} bölüm", "sky")
    with c[1]: card(f"{night['seconds']:.1f} sn".replace(".", ","), "tüm gecenin işlenme süresi (CPU)")
    if has_expert:
        y, p = labels[scored], pred[scored]
        with c[2]: card(f"%{np.mean(y == p) * 100:.1f}".replace(".", ","), "uzmanla aynı bölüm", "green")
        with c[3]: card(fmt(macro_f1(y, p)), "bu gecenin Macro-F1'ı", "pink")
    else:
        with c[2]: card(f"{int(ok.sum())}", "puanlanan bölüm", "green")
        with c[3]: card("—", "hipnogram yüklenmedi: karşılaştırma yok", "pink")

    expert_stages = [LABELS[v] if (has_expert and v >= 0 and ok[i]) else None for i, v in
                     enumerate(labels if has_expert else np.full(len(x), -1))]
    model_rep = sleep_report(model_stages)
    expert_rep = sleep_report(expert_stages) if has_expert else {}
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Otomatik uyku raporu")
        head = "<th style='text-align:left;padding:7px 10px;border-bottom:3px solid #FF8C42'>Ölçüt</th>"
        head += ("<th style='text-align:right;padding:7px 10px;border-bottom:3px solid #22A884'>Uzman</th>" if has_expert else "")
        head += "<th style='text-align:right;padding:7px 10px;border-bottom:3px solid #FF8C42'>Model</th>"
        body = ""
        for i, k in enumerate(model_rep):
            e = f"<td style='padding:7px 10px;text-align:right'>{expert_rep.get(k, float('nan')):.0f}</td>" if has_expert else ""
            body += (f"<tr style='background:{'#FFF9F2' if i % 2 == 0 else '#FFFFFF'}'><td style='padding:7px 10px'>{k}</td>"
                     f"{e}<td style='padding:7px 10px;text-align:right;font-weight:700'>{model_rep[k]:.0f}</td></tr>")
        st.markdown(f"<table style='width:100%;border-collapse:collapse;font-size:19px'><thead><tr>{head}</tr></thead>"
                    f"<tbody>{body}</tbody></table>", unsafe_allow_html=True)
    with c2:
        st.subheader("Evre süreleri (dakika)")
        srcs = (("Uzman", expert_rep), ("Model", model_rep)) if has_expert else (("Model", model_rep),)
        dur = pd.DataFrame([{"evre": k, "kaynak": s, "dk": rep[f"{k} süresi (dk)"]}
                            for k in ("N1", "N2", "N3", "REM") for s, rep in srcs])
        order = [s for s, _ in srcs]
        bars = alt.Chart(dur).mark_bar().encode(
            x=alt.X("evre:N", sort=["N1", "N2", "N3", "REM"], title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("kaynak:N", sort=order), y=alt.Y("dk:Q", title="dakika"),
            color=alt.Color("kaynak:N", scale=alt.Scale(domain=["Uzman", "Model"], range=[GREEN, ORANGE]),
                            legend=alt.Legend(orient="top", title=None)))
        txt = alt.Chart(dur).mark_text(dy=-11, fontSize=15, color="#000000").encode(
            x=alt.X("evre:N", sort=["N1", "N2", "N3", "REM"]), xOffset=alt.XOffset("kaynak:N", sort=order),
            y="dk:Q", text=alt.Text("dk:Q", format=".0f"))
        st.altair_chart(chart(bars + txt, 330))

    hours = np.arange(len(x)) * 30 / 3600
    rows = [{"saat": hours[i], "kaynak": "Model", "evre": s} for i, s in enumerate(model_stages) if s]
    if has_expert:
        rows += [{"saat": hours[i], "kaynak": "Uzman", "evre": s} for i, s in enumerate(expert_stages) if s]
    hyp_df = pd.DataFrame(rows)
    ref = [i for i, s in enumerate(expert_stages if has_expert else model_stages) if s not in ("W", None)]
    lo, hi = (hours[ref[0]] - 0.5, hours[ref[-1]] + 0.5) if ref else (0, hours[-1])
    hyp_df = hyp_df[hyp_df.saat.between(lo, hi)]
    sources = ["Uzman", "Model"] if has_expert else ["Model"]
    plot = alt.Chart(hyp_df).mark_line(interpolate="step-after", strokeWidth=2.5).encode(
        x=alt.X("saat:Q", title="kayıt başından itibaren saat (uyku dönemi ± 30 dk)", scale=alt.Scale(domain=[lo, hi], nice=False)),
        y=alt.Y("evre:N", sort=["W", "REM", "N1", "N2", "N3"], title=None), order=alt.Order("saat:Q"),
        color=alt.Color("kaynak:N", scale=alt.Scale(domain=["Uzman", "Model"], range=[GREEN, ORANGE]), legend=None),
        row=alt.Row("kaynak:N", sort=sources, title=None, header=alt.Header(labelFontSize=20, labelColor="#000000")))
    st.subheader("Hipnogram" + (": uzman (üst) ve model (alt)" if has_expert else " (model)"))
    st.altair_chart(chart(plot.properties(width=820, height=150), None))

    st.markdown("---")
    st.subheader("🎛️ Kendi değerlerinizle deneyin")
    st.markdown("Gecenin bir anını seçin, sinyali değiştirin ve modelin kararının nasıl değiştiğini görün.")
    max_min = len(x) // 2 - 1
    default = int(lo * 60 + 60) if ref else max_min // 2
    c1, c2, c3, c4 = st.columns(4)
    with c1: hh = st.number_input("Saat (kayıt başından)", 0, max_min // 60, min(default // 60, max_min // 60))
    with c2: mm = st.number_input("Dakika", 0, 59, default % 60)
    with c3: ss = st.selectbox("Saniye", [0, 30])
    with c4: context = st.slider("Bağlam: geriye kaç bölüm?", 1, 5, 5, help="5 = modelin eğitildiği ayar (150 sn)")
    c1, c2 = st.columns(2)
    with c1: gain = st.slider("Sinyal genliği (çarpan)", 0.25, 3.0, 1.0, 0.25)
    with c2: noise = st.slider("Eklenen gürültü (µV, standart sapma)", 0, 60, 0, 5)
    position = min((hh * 60 + mm) * 2 + ss // 30, len(x) - 1)
    if not ok[position]:
        st.warning("Bu anda sinyal geçersiz (kayıt dışı/kırpılmış); başka bir zaman seçin.")
        return
    rng = np.random.default_rng(position)
    jitter = {q: rng.normal(0, 1, 3000).astype(np.float32) for q in inference.context_mask(ok, position, 5)}

    def tf(sig, target):
        return sig * gain + (noise * jitter[position] if target else noise * rng.normal(0, 1, 3000).astype(np.float32))

    base = inference.predict_epochs(x, ok, [position], length=5)[0]
    mine = inference.predict_epochs(x, ok, [position], length=context, transform=tf)[0]
    truth = LABELS[labels[position]] if has_expert and labels[position] >= 0 else None
    c1, c2 = st.columns([3, 2])
    with c1:
        sig = pd.DataFrame({"saniye": np.tile(np.arange(3000) / 100, 2),
                            "µV": np.concatenate([x[position], tf(x[position], True)]),
                            "sinyal": ["Orijinal"] * 3000 + ["Sizin ayarınız"] * 3000})
        line = alt.Chart(sig).mark_line(strokeWidth=1.1).encode(
            x="saniye:Q", y="µV:Q", color=alt.Color("sinyal:N", scale=alt.Scale(domain=["Orijinal", "Sizin ayarınız"],
                                                                               range=[SKY, ORANGE]),
                                                    legend=alt.Legend(orient="top", title=None)))
        st.altair_chart(chart(line.properties(title=f"{hh:02d}:{mm:02d}:{ss:02d} · EEG Fpz–Cz"), 300))
    with c2:
        pr = pd.DataFrame({"evre": LABELS * 2, "olasılık": np.concatenate([base, mine]),
                           "durum": ["Orijinal"] * 5 + ["Sizin ayarınız"] * 5})
        bars = alt.Chart(pr).mark_bar().encode(
            x=alt.X("evre:N", sort=LABELS, title=None, axis=alt.Axis(labelAngle=0)), xOffset="durum:N",
            y=alt.Y("olasılık:Q", scale=alt.Scale(domain=[0, 1.1]), axis=alt.Axis(format="%")),
            color=alt.Color("durum:N", scale=alt.Scale(domain=["Orijinal", "Sizin ayarınız"], range=[SKY, ORANGE]),
                            legend=alt.Legend(orient="top", title=None)))
        st.altair_chart(chart(bars, 300))
    verdict = f"**Orijinal:** {NAMES[LABELS[int(base.argmax())]]} (%{base.max() * 100:.0f}) · " \
              f"**Sizin ayarınız:** {NAMES[LABELS[int(mine.argmax())]]} (%{mine.max() * 100:.0f})"
    if truth:
        verdict += f" · **Uzman:** {NAMES[truth]}"
    st.markdown(verdict)
    if noise >= 20:
        st.info("Yüksek frekanslı gürültü kas aktivitesine / uyanıklığa benzer; model bu yüzden W'ye kayabilir. "
                "Gerçek kayıtlarda elektrot teması ve artefaktlar bu yüzden önemlidir.")
    elif context < 5:
        st.info("Bağlam kısalınca model önceki bölümlerden gelen bilgiyi kaybeder; eğitimdeki ayar 5 bölümdür (150 sn).")
    elif gain != 1.0:
        st.info("Genlik değişince yavaş dalgaların büyüklüğü değişir; N3 kararı özellikle genliğe duyarlıdır.")


# ---------------------------------------------------------------- ek bölümler
def seed_chart(frame, value, arms, colors, title, domain, baseline=None, fmt_=".3f"):
    frame = frame.assign(seed=frame.seed.astype(str))
    bars = alt.Chart(frame).mark_bar().encode(
        x=alt.X("seed:N", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("kol:N", sort=arms),
        y=alt.Y(f"{value}:Q", scale=alt.Scale(domain=domain), title="Doğrulama Macro-F1"),
        y2=alt.datum(domain[0]),
        color=alt.Color("kol:N", sort=arms, scale=alt.Scale(domain=arms, range=colors),
                        legend=alt.Legend(orient="top", title=None)))
    txt = alt.Chart(frame).mark_text(dy=-11, fontSize=15, color="#000000").encode(
        x="seed:N", xOffset=alt.XOffset("kol:N", sort=arms), y=f"{value}:Q", text=alt.Text(f"{value}:Q", format=fmt_))
    layers = bars + txt
    if baseline is not None:
        layers += alt.Chart(pd.DataFrame({"y": [baseline]})).mark_rule(color=MAGENTA, strokeDash=[8, 5],
                                                                       strokeWidth=3).encode(y="y:Q")
    return chart(layers.properties(title=title), 340)


def details():
    st.header("Deney ayrıntıları: kararlar nasıl verildi?")
    tabs = st.tabs(["06.1 Bağlam", "06.3 Uçtan uca", "06.4 LR", "06.5 İkinci kanal", "06.6 Bağlam uzunluğu",
                    "06.7 Kayıp fonksiyonu"])
    with tabs[0]:
        c1, c2 = st.columns([3, 2])
        arms = ["Bağlamsız", "5 bölüm bağlam"]
        frame = pd.DataFrame({"kol": arms, "Macro-F1": [0.7018, 0.7497]})
        bars = alt.Chart(frame).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
            x=alt.X("kol:N", sort=arms, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[0.6, 0.8])),
            y2=alt.datum(0.6), color=alt.Color("kol:N", scale=alt.Scale(domain=arms, range=[GREY, SKY]), legend=None))
        txt = alt.Chart(frame).mark_text(dy=-12, fontSize=18, color="#000000").encode(
            x=alt.X("kol:N", sort=arms), y="Macro-F1:Q", text=alt.Text("Macro-F1:Q", format=".3f"))
        with c1: st.altair_chart(chart(bars + txt, 330))
        with c2: st.markdown("""
**Soru:** Önceki bölümleri görmek işe yarıyor mu?

- Aynı CNN, aynı seed ve aynı adım sayısı; tek fark LSTM'e verilen **geçmiş 4 bölüm**.
- Macro-F1 **+0,048** (3 seed ortalaması).
- **12 doğrulama kişisinin 12'sinde** de iyileşme.

**Karar:** bağlam kalıcı olarak eklendi.
""")
    with tabs[1]:
        c1, c2 = st.columns([3, 2])
        frame = pd.DataFrame({"seed": [20261210, 20261211, 20261212] * 2,
                              "kol": ["Dondurulmuş CNN (E04-B)"] * 3 + ["Uçtan uca (E06)"] * 3,
                              "Macro-F1": [0.7664, 0.7601, 0.7586, 0.7709, 0.7592, 0.7743]})
        with c1: st.altair_chart(seed_chart(frame, "Macro-F1", ["Dondurulmuş CNN (E04-B)", "Uçtan uca (E06)"],
                                            [SKY, ORANGE], "5 epoch, seed bazında", [0.74, 0.79]))
        with c2: st.markdown("""
**Soru:** Önceden eğitilmiş CNN'i dondurup yalnız LSTM'i mi eğitelim, yoksa tüm ağı birlikte mi?

- E06 ortalama **0,768**, E04-B **0,762**.
- 3 seed'in 2'sinde E06 önde (fark: +0,0045, −0,0010, +0,0158).
- E06 daha yavaş ama hâlâ dizüstünde eğitilebilir.

**Karar:** tüm ağ uçtan uca (E06).
""")
    with tabs[2]:
        runs = read_csv("experiments/cnn_lstm_stage06_4/runs.csv")
        frame = runs.assign(kol=runs.arm.map({"fixed": "Sabit LR", "plateau": "ReduceLROnPlateau"}))
        c1, c2 = st.columns([3, 2])
        with c1: st.altair_chart(seed_chart(frame, "new_f1", ["Sabit LR", "ReduceLROnPlateau"], [SKY, ORANGE],
                                            "Ek epoch'larda en iyi skor (kesikli: başlangıç ort. 0,768)",
                                            [0.74, 0.79], baseline=float(runs.baseline.mean())))
        with c2: st.markdown("""
**Soru:** Daha uzun eğitim ve öğrenme oranını düşürmek (ReduceLROnPlateau, ×0,5) skoru artırır mı?

- 06.3'ün 5. epoch ağırlıklarından en fazla 5 ek epoch eğitildi.
- Seed 20261211 iyileşti (0,759 → 0,770); diğer ikisinde başlangıç korundu → ortalama **0,768 → 0,772**.
- İki kolun seçtiği ağırlıklar **birebir aynı**: iyileşme LR düşmeden önce geldi.

**Karar:** ek eğitim tutuldu, LR zamanlayıcı elendi (faydası yok).
""")
    with tabs[3]:
        m = read_csv("experiments/cnn_lstm_stage06_5/metrics.csv")
        m = m[m.stage.eq("new")].assign(kol=lambda d: d.arm.map({"single": "Fpz–Cz", "dual": "Fpz–Cz + Pz–Oz"}))
        c1, c2 = st.columns([3, 2])
        with c1: st.altair_chart(seed_chart(m, "macro_f1", ["Fpz–Cz", "Fpz–Cz + Pz–Oz"], [SKY, AMBER],
                                            "Ek eğitimde yeni skor", [0.72, 0.79], baseline=0.7718))
        with c2: st.markdown("""
**Soru:** İkinci EEG kanalı (Pz–Oz, arka kafa) bilgi katar mı?

- Çift kanal tek kanaldan biraz iyi (0,767 vs 0,760) ama **mevcut adayı geçemedi**.
- N3 recall 0,705 → 0,651'e düştü; adım süresi %18 arttı (40 → 47 ms).

**Karar:** tek kanal korundu — daha basit cihazla da kullanılabilir.
""")
    with tabs[4]:
        m = read_csv("experiments/cnn_lstm_stage06_6/metrics.csv")
        m = m[m.stage.eq("selected")].assign(kol=lambda d: d.arm.map({"c5": "5 bölüm (150 sn)", "c10": "10 bölüm (300 sn)"}))
        c1, c2 = st.columns([3, 2])
        with c1: st.altair_chart(seed_chart(m, "macro_f1", ["5 bölüm (150 sn)", "10 bölüm (300 sn)"], [ORANGE, GREEN],
                                            "Seçilen checkpoint, seed bazında", [0.74, 0.79], fmt_=".4f"))
        with c2: st.markdown("""
**Soru:** Daha uzun geçmiş (5 dk) daha mı iyi?

- Ortalama fark yalnız **+0,0008** (0,7734 vs 0,7726); seed'ler arası oynamadan küçük.
- 3 seed'in **2'sinde 5 bölüm önde**; N1 F1 üç seed'de de 5 bölümde yüksek.
- 10 bölüm adım başına **2,4× yavaş** (41 → 98 ms).

**Karar:** 5 bölüm korundu → nihai aday **E06 c5**.
""")
    with tabs[5]:
        rows = []
        for stage, path, arm, label in (("06.7-A", "experiments/cnn_lstm_stage06_7a/metrics.csv", "weighted", "Sınıf ağırlıklı"),
                                        ("06.7-B", "experiments/cnn_lstm_stage06_7b/metrics.csv", "focal", "Focal Loss")):
            m = read_csv(path)
            for a, name in (("ce", "Çapraz entropi"), (arm, label)):
                sel = m[m.arm.eq(a) & m.stage.eq("new")]
                rows.append({"deney": stage, "kol": name, "Macro-F1": sel.macro_f1.mean(),
                             "N1 rec.": sel.N1_recall.mean(), "N1 prec.": sel.N1_precision.mean()})
        table = pd.DataFrame(rows)
        long = table.melt(id_vars=["deney", "kol"], value_vars=["Macro-F1", "N1 rec.", "N1 prec."],
                          var_name="ölçüt", value_name="değer")
        bars = alt.Chart(long).mark_bar().encode(
            x=alt.X("ölçüt:N", title=None, sort=["Macro-F1", "N1 rec.", "N1 prec."], axis=alt.Axis(labelAngle=0)),
            xOffset="kol:N",
            y=alt.Y("değer:Q", scale=alt.Scale(domain=[0, 0.9])),
            color=alt.Color("kol:N", scale=alt.Scale(domain=["Çapraz entropi", "Sınıf ağırlıklı", "Focal Loss"],
                                                     range=[SKY, AMBER, MAGENTA]), legend=alt.Legend(orient="top", title=None)),
            column=alt.Column("deney:N", title=None, header=alt.Header(labelFontSize=19, labelColor="#000000")))
        c1, c2 = st.columns([3, 2])
        with c1: st.altair_chart(chart(bars.properties(width=185, height=300), None))
        with c2: st.markdown("""
**Soru:** Az görülen N1'e daha çok ağırlık vermek yardımcı olur mu?

- Sınıf ağırlığı N1 recall'ı **0,46 → 0,63** çıkardı ama precision 0,49 → 0,39'a düştü: W→N1 hatası **848 → 2.003**, N2→N1 626 → 1.199 (seed başına).
- Focal Loss N1'i neredeyse değiştirmedi (recall 0,46).
- İkisi de mevcut adayın (0,7726) altında kaldı.

**Karar:** ikisi de elendi; standart çapraz entropi korundu.
""")


def reproducibility():
    st.header("Tekrarlanabilirlik ve hesaplama maliyeti")
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("306 / 306", "EDF dosyası SHA-256 ile doğrulandı")
    with c2: card("100 / 100", "06.3 ağırlık özeti yeniden üretildi", "green")
    with c3: card("3 / 3", "nihai aday doğrulama skoru birebir aynı", "sky")
    with c4: card("2.700 / 2.700", "EDF'den canlı tahmin = kayıtlı test tahmini", "pink")
    st.markdown("""
**Bağımsız tekrar.** Veriyi ham EDF'lerden yeniden indirip hazırladık ve LR deneyini (06.4) **sıfırdan, başka bir
bilgisayarda** 10 epoch'a kadar yeniden koşturduk. Kontrol ettiğimiz seed'lerde (20261211, 20261212) ilk 5 epoch'un doğrulama skorları önceki koşularla **birebir aynı** çıktı
(deterministik eğitim).
""")
    rep = pd.DataFrame({"Seed": ["20261210", "20261211", "20261212", "Ortalama"],
                        "Sabit LR (C10)": ["0,7630", "0,7689", "0,7743", "0,7687 ± 0,0057"],
                        "ReduceLROnPlateau (P10)": ["0,7676", "0,7689", "0,7743", "0,7703 ± 0,0036"]})
    st.table(rep.set_index("Seed"))
    st.markdown("""
Sonuç aynı: plateau ile sabit LR arasındaki fark (0,7703 vs 0,7687) seed'ler arası oynamanın içinde →
LR zamanlayıcının belirgin bir faydası yok; 06.4 kararı bağımsız olarak doğrulandı.

**Maliyet.** Tüm eğitimler GPU olmadan, dizüstü CPU'da (4 iş parçacığı) yapıldı. Bir E06 epoch'u ≈ 3–4 dakika;
06.6'daki bağlam karşılaştırması tek başına ≈ 2 saat CPU sürdü. Model küçük olduğu için bir gecenin
tamamı **≈ 10 saniyede** puanlanıyor.
""")


def conclusion():
    st.header("Sonuç ve sınırlılıklar")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("✅ Ne başardık")
        st.markdown("""
- Tek EEG kanalından 5 evreyi tahmin eden **15.605 parametreli nedensel CNN–LSTM**.
- Hiç görülmemiş 12 kişide **Macro-F1 0,737, accuracy 0,90, κ 0,80**.
- Her karar 3 seed ile, **yalnız doğrulamada** verildi; test bir kez kullanıldı.
- LR zamanlayıcı, ikinci kanal, uzun bağlam, sınıf ağırlığı ve Focal Loss denendi; fayda göstermedikleri için gerekçesiyle elendi.
- Tüm sonuçlar başka bir bilgisayarda **birebir yeniden üretildi**.
""")
    with c2:
        st.subheader("⚠️ Sınırlılıklar")
        st.markdown("""
- **N1** hâlâ zayıf (F1 0,47).
- Tek kanal ve tek veri seti (Sleep Cassette, sağlıklı yetişkinler).
- Test yalnız 12 kişi; Macro-F1 kişiye göre 0,54–0,83 arasında değişiyor.
- **Klinik kullanım için değil**, ders/araştırma gösterimi.

**Gelecek:** kişi bazlı çapraz doğrulama, daha çok kanal ve veri seti, N1 için hedefli yöntemler, gerçek zamanlı akış.
""")
    st.success("Teşekkürler · Sorular?")


SECTIONS = [("1 · Problem ve amaç", problem), ("2 · Veri seti", dataset),
            ("3 · Ön işleme ve ayrım", preprocessing), ("4 · Model mimarisi", architecture),
            ("5 · Eğitim ve erken durdurma", training), ("6 · Deneyler ve elenenler", experiments),
            ("7 · Deney ayrıntıları", details), ("8 · Nihai model ve test", final_test),
            ("9 · Tekrarlanabilirlik", reproducibility), ("10 · Canlı demo", demo), ("11 · Sonuç", conclusion)]
names = [n for n, _ in SECTIONS]
st.session_state.setdefault("section", names[0])


def move(step):
    k = names.index(st.session_state.section) + step
    st.session_state.section = names[max(0, min(len(names) - 1, k))]


with st.sidebar:
    st.markdown("## 🌙 Sunum")
    st.radio("Bölüm", names, key="section", label_visibility="collapsed")
current = names.index(st.session_state.section)
SECTIONS[current][1]()
st.markdown("---")
p, _, n = st.columns([1, 4, 1])
p.button("◀ Önceki", use_container_width=True, disabled=current == 0, on_click=move, args=(-1,))
n.button("Sonraki ▶", use_container_width=True, disabled=current == len(names) - 1, on_click=move, args=(1,))
if st.session_state.get("_shown_section") != st.session_state.section:
    st.session_state._shown_section = st.session_state.section
    import streamlit.components.v1 as components
    components.html(
        "<script>/* " + str(current) + " */ const d = window.parent.document;"
        "for (const sel of ['[data-testid=\"stMain\"]', '[data-testid=\"stAppViewContainer\"]', 'section.main', '.main'])"
        "{ const e = d.querySelector(sel); if (e) { e.scrollTop = 0; } } window.parent.scrollTo(0, 0);</script>",
        height=0)
