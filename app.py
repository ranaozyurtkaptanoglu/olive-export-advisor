# Streamlit Cloud ships an old sqlite3; swap in pysqlite3 (only needed in the cloud)
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import os
import pandas as pd
import streamlit as st
import chromadb
from openai import OpenAI
from gtts import gTTS
from io import BytesIO
from dotenv import load_dotenv

load_dotenv()  # local .env; on Streamlit Cloud the key comes from Secrets

st.set_page_config(page_title="Olive Export Advisor", page_icon="🫒", layout="wide")

# ---------- LANGUAGE ----------
lang = st.sidebar.radio("Language / Dil", ["Türkçe", "English"])
TR = lang == "Türkçe"
T = {
    "title": ("🫒 Zeytin İhracat Danışmanı", "🫒 Olive Export Advisor"),
    "caption": ("Zeytinyağı (HS 1509) ve sofralık zeytin (HS 200570) için ihracat pazarı seçimi. Veri: BM Comtrade 2019–2025.",
                "Export market selection for olive oil (HS 1509) and table olives (HS 200570). Data: UN Comtrade 2019–2025."),
    "top10": ("En çekici 10 pazar (skor / 100)", "Top 10 most attractive markets (score / 100)"),
    "country": ("Ülke seç", "Select a country"),
    "imports": ("2024 ithalat (milyon $)", "2024 imports (million $)"),
    "from_tr": ("Türkiye'den (milyon $)", "From Türkiye (million $)"),
    "share": ("Türkiye payı", "Türkiye share"),
    "growth": ("3 yıllık büyüme", "3-year growth"),
    "score": ("Çekicilik skoru", "Attractiveness score"),
    "fc": ("2026 tahmini (milyon $)", "2026 forecast (million $)"),
    "segment": ("Segment", "Segment"),
    "ask": ("Danışmana sor", "Ask the advisor"),
    "ph": ("Örn: Gemlik zeytinyağı için ilk hangi 3 ülkeye ihracat yapmalıyım?",
           "e.g. Which 3 countries should a Gemlik olive cooperative export to first?"),
    "thinking": ("Danışman düşünüyor...", "The advisor is thinking..."),
    "table": ("Tüm pazarlar", "All markets"),
    "nokey": ("OPENROUTER_API_KEY bulunamadı.", "OPENROUTER_API_KEY not found."),
}
def t(k):
    return T[k][0] if TR else T[k][1]

SEG = {
    0: ("Hızlı büyüyenler", "Fast-growing"),
    1: ("Olgun pazarlar", "Mature markets"),
    2: ("Türk ürününe açık", "Open to Turkish products"),
    3: ("Devler", "Giants"),
}

# ---------- DATA ----------
df = pd.read_csv("market_results.csv")
df["segment_name"] = df["segment"].map(lambda s: SEG[s][0] if TR else SEG[s][1])

# ---------- VECTOR DB (built in memory from the CSV) ----------
@st.cache_resource
def build_collection():
    col = chromadb.Client().get_or_create_collection("olive_markets")
    docs = df.apply(lambda r: f"{r.reporterDesc}: olive oil and table olive imports in 2024 {r.dunya:.1f} million USD, "
                              f"from Turkey {r.turkiye:.1f} million USD (Turkey share {r.tr_pay:.1f}%), "
                              f"3-year growth {r.buyume_3y:.1f}%, segment {SEG[r.segment][1]}, "
                              f"attractiveness score {r.skor:.1f}/100, 2026 forecast {r.tahmin_2026:.1f} million USD", axis=1).tolist()
    col.add(ids=[str(i) for i in df.index], documents=docs)
    return col, docs

col, docs = build_collection()
top10_text = "\n".join(docs[i] for i in df.sort_values("skor", ascending=False).head(10).index)

# ---------- AGENT ----------
def advisor(question):
    context = "\n".join(col.query(query_texts=[question], n_results=5)["documents"][0])
    language = "Turkish" if TR else "English"
    prompt = (f"You are an export advisor for an olive cooperative in Gemlik, Türkiye. Use ONLY the context. "
              f"Answer in {language}. Be concise. Format: ## Heading, **Bold**, Bullets.\n\n"
              f"Top 10 markets:\n{top10_text}\n\nRelevant countries:\n{context}\n\nQuestion: {question}")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENROUTER_API_KEY"))
    response = client.chat.completions.create(
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response.choices[0].message.content
    audio = None
    try:
        buf = BytesIO()
        gTTS(answer.replace("#", "").replace("*", ""), lang="tr" if TR else "en").write_to_fp(buf)
        audio = buf.getvalue()
    except Exception:
        pass
    return answer, audio

# ---------- UI ----------
st.title(t("title"))
st.caption(t("caption"))

left, right = st.columns([3, 2])

with left:
    st.subheader(t("top10"))
    top = df.sort_values("skor", ascending=False).head(10)
    st.bar_chart(top.set_index("reporterDesc")["skor"], horizontal=True, color="#808000")

with right:
    country = st.selectbox(t("country"), df.sort_values("skor", ascending=False)["reporterDesc"])
    r = df[df["reporterDesc"] == country].iloc[0]
    a, b = st.columns(2)
    a.metric(t("imports"), f"{r.dunya:,.1f}")
    b.metric(t("from_tr"), f"{r.turkiye:,.1f}")
    a.metric(t("share"), f"%{r.tr_pay:.1f}")
    b.metric(t("growth"), f"%{r.buyume_3y:.0f}")
    a.metric(t("score"), f"{r.skor:.1f}")
    b.metric(t("fc"), f"{r.tahmin_2026:,.1f}", f"{r.degisim:+.1f}%" if r.tahmin_2026 > 0 else None)
    st.write(f"**{t('segment')}:** {r.segment_name}")

st.divider()
st.subheader(t("ask"))
question = st.text_input(t("ask"), placeholder=t("ph"), label_visibility="collapsed")
if question:
    if not os.getenv("OPENROUTER_API_KEY"):
        st.error(t("nokey"))
    else:
        with st.spinner(t("thinking")):
            answer, audio = advisor(question)
        st.markdown(answer)
        if audio:
            st.audio(audio, format="audio/mp3")

with st.expander(t("table")):
    st.dataframe(df.drop(columns=["segment"]), hide_index=True, width="stretch")
