import streamlit as st
import json
import os
import re
import tempfile
from datetime import datetime, date

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    import google.generativeai as _genai_lib
    from google.api_core import exceptions as _gapi_exc
    _HAS_AI = True
except ImportError:
    _HAS_AI = False

st.set_page_config(page_title="HousemanHelper MY", page_icon="🏥", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.pt-header{background:linear-gradient(135deg,#1565c0,#0d47a1);color:#fff;padding:12px 18px;border-radius:10px;margin-bottom:10px}
.flag-chip{display:inline-block;padding:3px 10px;border-radius:20px;font-size:12px;font-weight:600;margin:2px}
.flag-dc{background:#c8e6c9;color:#1b5e20}.flag-ot{background:#fff3e0;color:#e65100}
.flag-high{background:#ffcdd2;color:#b71c1c}.flag-iso{background:#f3e5f5;color:#4a148c}
.flag-npo{background:#e3f2fd;color:#0d47a1}.flag-other{background:#e0e0e0;color:#333}
.sum-card{border-left:4px solid #1565c0;background:#f8f9fa;padding:10px 14px;border-radius:0 8px 8px 0;margin:5px 0}
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
POSTINGS = ["Medical","Surgery","O&G","Paediatrics","Orthopaedics","Emergency (ED)","Psychiatry","Others"]
P_FLAGS  = ["For d/c","For OT","Awaiting specialist","High risk","Isolation","NPO","For transfer","Comfort care"]
MY_INV   = ["FBC","BUSE/RP","LFT","PT/APTT","GXM","UFEME","UFEME+C&S","Blood C&S","Sputum C&S",
            "CXR","ECG","ABG","Serum lactate","CRP","ESR","HbA1c","Fasting lipid","TFT",
            "Random blood glucose","Urine pregnancy test (UPT)","CT head","CT thorax",
            "CT abdomen/pelvis","MRI brain","Ultrasound abdomen","Echocardiogram",
            "OGDS","Colonoscopy","Wound swab C&S","Pleural fluid analysis","Ascitic tap",
            "CSF analysis","Others"]
QUICK_PLANS = {
    "FBC+BUSE tmr":"- FBC + BUSE tomorrow AM\n",
    "Repeat ECG":"- Repeat ECG\n",
    "IV→Oral Abx":"- Step down to oral antibiotics\n",
    "Refer MO":"- For MO review\n",
    "Refer specialist":"- For specialist review\n",
    "For d/c":"- For discharge if stable\n",
    "Strict I&O":"- Strict intake & output monitoring\n",
    "NBM/NPO":"- Nil by mouth\n",
    "Daily wt":"- Daily weight\n",
    "Repeat CXR":"- Repeat CXR tomorrow\n",
}
FLAG_CSS = {"For d/c":"dc","For OT":"ot","High risk":"high","Isolation":"iso","NPO":"npo"}

# ── Whisper model (cached — loads once, reused across all patients) ───────────
@st.cache_resource(show_spinner=False)
def get_whisper_model():
    try:
        from faster_whisper import WhisperModel
        # "base" model: ~145 MB download, handles EN/BM/ZH well, fast on CPU
        return WhisperModel("base", device="cpu", compute_type="int8")
    except Exception:
        return None

LANG_NAMES = {
    "en": "English", "ms": "Malay", "zh": "Chinese (Mandarin)",
    "yue": "Cantonese", "id": "Indonesian", "ta": "Tamil", "ja": "Japanese",
}

# ── Data helpers ───────────────────────────────────────────────────────────────
DATA_FILE = "houseman_data.json"

def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"patients": {}, "settings": {"posting": "Medical", "ward": "", "dr_name": ""}}

def save_data(d):
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)

def parse_soap(text):
    result = {"subjective": "", "objective": "", "assessment": "", "plan": ""}
    markers = [
        ("subjective", r"subjective[:\s]+"),
        ("objective",  r"objective[:\s]+|on examination[:\s]+"),
        ("assessment", r"assessment[:\s]+|impression[:\s]+"),
        ("plan",       r"plan[:\s]+"),
    ]
    positions = {}
    for key, pat in markers:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            positions[key] = m.start()
    if positions:
        sorted_keys = sorted(positions, key=lambda k: positions[k])
        for i, key in enumerate(sorted_keys):
            pat = dict(markers)[key]
            start = positions[key]
            m2 = re.search(pat, text[start:], re.IGNORECASE)
            content_start = start + m2.end()
            end = positions[sorted_keys[i+1]] if i+1 < len(sorted_keys) else len(text)
            result[key] = text[content_start:end].strip()
        return result
    result["subjective"] = text.strip()
    return result

def check_vitals(bp, hr, temp, spo2, rr):
    flags = []
    try:
        if hr and int(hr) > 100: flags.append("⚠️ Tachycardia")
        if hr and int(hr) < 60:  flags.append("⚠️ Bradycardia")
        if temp and float(temp) >= 38.3: flags.append("🌡️ Fever")
        elif temp and float(temp) >= 38.0: flags.append("🌡️ Low-grade fever")
        if spo2 and int(spo2) < 90:  flags.append("🚨 Critical SpO₂ — O₂ now")
        elif spo2 and int(spo2) < 94: flags.append("🫁 Low SpO₂")
        if bp:
            sys_bp = int(bp.split("/")[0])
            if sys_bp < 90:   flags.append("🚨 Hypotension — alert MO")
            elif sys_bp < 100: flags.append("⚠️ Low BP")
            if sys_bp > 180:  flags.append("⚠️ Hypertensive urgency")
    except: pass
    return flags

def days_admitted(admitted_str):
    try:
        return (date.today() - date.fromisoformat(admitted_str)).days + 1
    except:
        return None

def validate_api_key(api_key: str) -> str | None:
    """Returns None if key looks valid, else returns a user-friendly error string."""
    if not api_key or api_key.strip() in ("", "your-key-here", "AIza...", "your-gemini-key-here"):
        return "No API key set. Go to ⚙️ Settings in the sidebar and paste your Gemini API key (get one FREE at aistudio.google.com — no credit card needed)."
    return None

def translate_to_english(transcript: str, api_key: str) -> str:
    """Translate a multilingual [Dr]/[Pt] tagged transcript to English."""
    _genai_lib.configure(api_key=api_key, client_options={"api_endpoint": "generativelanguage.googleapis.com"})
    model = _genai_lib.GenerativeModel(
        "gemini-2.0-flash",
        system_instruction="You are a medical translator working in a Malaysian hospital. Translate transcripts to English accurately, preserving speaker tags and medical terminology."
    )
    prompt = f"""Translate the transcript below to English.

Rules:
- Keep [Dr] and [Pt] speaker tags exactly as they appear
- Translate Bahasa Malaysia, Mandarin (普通话), Cantonese (粵語), or any language to English
- Leave text already in English unchanged
- Keep medical terms accurate: demam→fever, sakit→pain, pening→dizziness, loya→nausea,
  muntah→vomiting, sesak nafas→shortness of breath, batuk→cough, bengkak→swelling,
  lebih baik→better, tiada→none/no, teruk→worse, 发烧→fever, 头痛→headache,
  胸痛→chest pain, 咳嗽→cough, 好转→improving, 头晕→dizziness
- Keep numbers, vitals, drug names, abbreviations as-is
- Preserve the informal spoken style — do not rephrase

Transcript:
{transcript}

Return ONLY the translated transcript. No explanation, no preamble."""
    response = model.generate_content(prompt)
    return response.text.strip()

def refine_with_claude(transcript: str, api_key: str) -> dict:
    """Send raw transcript to Gemini for medical note refinement. Returns SOAP dict + raw text."""
    _genai_lib.configure(api_key=api_key, client_options={"api_endpoint": "generativelanguage.googleapis.com"})

    system = """You are a clinical documentation assistant for a Malaysian government hospital houseman (junior doctor).
Your task is to refine raw spoken ward round transcripts into professional, concise English clinical progress notes.

LANGUAGE HANDLING:
- The transcript may be in English, Bahasa Malaysia, Mandarin (普通话), Cantonese (粵語), or mixed (Manglish/rojak)
- Common Malay medical terms: demam=fever, sakit=pain, pening=dizziness, loya=nausea, muntah=vomiting,
  sesak nafas=shortness of breath, batuk=cough, cirit-birit=diarrhoea, bengkak=swelling, lemah=weakness,
  pengsan=fainted/syncope, tiada=no/none, lebih baik=better, teruk=worse, makan=eating/taking (medication)
- Common Chinese medical terms: 发烧=fever, 头痛=headache, 胸痛=chest pain, 咳嗽=cough, 呼吸困难=SOB,
  恶心=nausea, 呕吐=vomiting, 好转=improving, 腹痛=abdominal pain, 头晕=dizziness
- ALWAYS write the output note in English regardless of input language

SPEAKER TAGS — CRITICAL:
- Lines tagged [Dr] = doctor's observations, examination findings, assessment, plan
- Lines tagged [Pt] = patient-reported symptoms, complaints, history — these belong in Subjective (S)
- [Pt] lines: do NOT re-word as doctor's observations; keep them patient-reported (e.g. "Patient reports...")
- [Dr] lines spoken during examination/findings → Objective (O)
- [Dr] lines stating day/impression/diagnosis → Assessment (A)
- [Dr] lines with management → Plan (P)
- If no speaker tags, use clinical context to route content appropriately

DOCUMENTATION RULES:
- Correct grammar, spelling, and sentence structure only — do NOT add clinical facts not in the transcript
- Fix medical terminology: "sats"→"SpO₂", "augmentin"→"Augmentin", "ceftri"→"Ceftriaxone", etc.
- Use standard Malaysian hospital abbreviations: FBC, BUSE/RP, LFT, PT/APTT, GXM, UFEME, CXR, ECG,
  OD, BD, TDS, QID, IV, PO, SC, IM, PRN, stat, NBM, I/O, GCS, HS dual, JVP, BS+, NT, NAD,
  CAP, URTI, LRTI, UTI, AKI, CKD, DM2, HPT, IHD, CCF, COPD, PE, DVT, CVA, D/C, OT, for review
- Keep it concise — Malaysian ward notes are brief and direct, not verbose
- Plan: bullet points starting with "-"
- Fix logical flow (vitals before examination in O; patient complaints in S not O)
- Do NOT add information not present in the transcript"""

    user = f"""Refine this raw ward round transcript into a clinical progress note.

Transcript:
{transcript}

Return ONLY the refined SOAP note in exactly this format — no preamble, no explanation:

S (Subjective):
[content]

O (Objective):
[content]

A (Assessment):
[content]

P (Plan):
[content]"""

    model = _genai_lib.GenerativeModel("gemini-2.0-flash", system_instruction=system)
    response = model.generate_content(user)
    raw = response.text

    # Parse back into SOAP sections
    result = {"subjective": "", "objective": "", "assessment": "", "plan": "", "raw": raw}
    patterns = {
        "subjective": r"S \(Subjective\):\s*\n(.*?)(?=\n\nO \(|$)",
        "objective":  r"O \(Objective\):\s*\n(.*?)(?=\n\nA \(|$)",
        "assessment": r"A \(Assessment\):\s*\n(.*?)(?=\n\nP \(|$)",
        "plan":       r"P \(Plan\):\s*\n(.*?)$",
    }
    for key, pat in patterns.items():
        m = re.search(pat, raw, re.DOTALL)
        if m:
            result[key] = m.group(1).strip()
    return result

def gen_whatsapp_handover(patients, pids, today, settings, dr_from, dr_to, shift):
    ward = settings.get("ward", "")
    posting = settings.get("posting", "Medical")
    now = datetime.now()
    lines = []
    lines.append(f"🏥 *HANDOVER* — {ward} | {posting}")
    lines.append(f"📅 {now.strftime('%d/%m/%Y')} ({shift})")
    lines.append(f"👨‍⚕️ Dr {dr_from or '______'} → Dr {dr_to or '______'}")
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    all_pending = []
    for i, pid in enumerate(pids, 1):
        pt = patients[pid]
        rd = pt.get("rounds", {}).get(today, {})
        pending = [t for t in pt.get("tasks", []) if t.get("date") == today and not t.get("done")]
        flags = pt.get("flags", [])
        d = days_admitted(pt.get("admitted", ""))
        day_str = f" | D{d}" if d else ""
        flag_str = (" | " + " · ".join(flags)) if flags else ""
        lines.append("")
        lines.append(f"*{i}. {pt['name']}* | {pt['age']}{pt['sex'][0]} | {pt['ward']}{day_str}{flag_str}")
        lines.append(f"🩺 Dx: {pt['diagnosis']}")
        if rd:
            lines.append(f"📊 BP {rd.get('bp','-')} | HR {rd.get('hr','-')} | T {rd.get('temp','-')}°C | SpO₂ {rd.get('spo2','-')}%")
            if rd.get("assessment"):
                lines.append(f"✅ {rd['assessment']}")
            if rd.get("plan"):
                lines.append(f"📋 {rd['plan'].replace(chr(10),' | ')[:130]}")
        else:
            lines.append("⚠️ *NO ROUND DOCUMENTED*")
        urgent = [t for t in pending if "Urgent" in t.get("priority","")]
        for t in urgent:
            lines.append(f"🔴 *WATCH:* {t['task']}")
            all_pending.append(f"[{pt['name']}] 🔴 {t['task']}")
        non_urg = [t for t in pending if "Urgent" not in t.get("priority","")]
        if non_urg:
            lines.append(f"⏳ Pending: {' | '.join(t['task'] for t in non_urg[:3])}" + (f" +{len(non_urg)-3}" if len(non_urg)>3 else ""))
            for t in non_urg:
                all_pending.append(f"[{pt['name']}] {t['priority'].split()[0]} {t['task']}")
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    rounded = sum(1 for pid in pids if today in patients[pid].get("rounds",{}))
    urg_ct = sum(1 for x in all_pending if "🔴" in x)
    lines.append(f"📊 *SUMMARY:* {len(pids)} patients | Rounded: {rounded}/{len(pids)} | 🔴 Urgent: {urg_ct}")
    if all_pending:
        lines.append("")
        lines.append("⏳ *ALL PENDING:*")
        for t in all_pending:
            lines.append(f"  • {t}")
    lines.append("")
    lines.append(f"_Generated {now.strftime('%d/%m/%Y %H:%M')}_")
    return "\n".join(lines)

# ── Session state ──────────────────────────────────────────────────────────────
if "data" not in st.session_state:
    st.session_state.data = load_data()
if "selected_pid" not in st.session_state:
    st.session_state.selected_pid = None
if "view" not in st.session_state:
    st.session_state.view = "patient"

data = st.session_state.data
if "settings" not in data:
    data["settings"] = {"posting": "Medical", "ward": "", "dr_name": ""}
settings = data["settings"]
today = str(date.today())
now_str = datetime.now().strftime("%d/%m/%Y")

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("🏥 HousemanHelper MY")
st.sidebar.caption(f"📅 {datetime.now().strftime('%A, %d %b %Y')}")

with st.sidebar.expander("⚙️ Settings"):
    settings["posting"]  = st.selectbox("Posting", POSTINGS, index=POSTINGS.index(settings.get("posting","Medical")))
    settings["ward"]     = st.text_input("Ward", value=settings.get("ward",""), placeholder="e.g. Ward 5B")
    settings["dr_name"]  = st.text_input("Your Name (Dr)", value=settings.get("dr_name",""), placeholder="e.g. Ahmad")
    settings["api_key"]  = st.text_input("Gemini API Key (FREE)", value=settings.get("api_key",""),
                                          type="password", placeholder="AIza...")
    st.caption("Free key from aistudio.google.com — no credit card needed. Used for AI translation & SOAP refinement.")
    if st.button("Save Settings"):
        save_data(data)
        st.success("Saved")

with st.sidebar.expander("➕ Add Patient", expanded=False):
    with st.form("add_pt", clear_on_submit=True):
        p_name  = st.text_input("Full Name *")
        c1, c2  = st.columns(2)
        p_age   = c1.number_input("Age", 1, 120, 50)
        p_sex   = c2.selectbox("Sex", ["Male","Female"])
        p_ward  = st.text_input("Ward / Bed *", placeholder="e.g. Ward 5B Bed 3")
        p_mrn   = st.text_input("MRN (optional)")
        p_dx    = st.text_input("Diagnosis *")
        p_adm   = st.text_input("Admission Date", value=today)
        p_flags = st.multiselect("Flags", P_FLAGS)
        if st.form_submit_button("Add Patient", type="primary"):
            if p_name and p_dx and p_ward:
                pid = f"{p_name.replace(' ','_')}_{datetime.now().timestamp():.0f}"
                data["patients"][pid] = {
                    "name":p_name,"age":p_age,"sex":p_sex,"ward":p_ward,"mrn":p_mrn,
                    "diagnosis":p_dx,"admitted":p_adm,"flags":p_flags,
                    "rounds":{},"tasks":[],"investigations":[]
                }
                save_data(data)
                st.session_state.selected_pid = pid
                st.session_state.view = "patient"
                st.success(f"Added {p_name}")
                st.rerun()
            else:
                st.warning("Name, Diagnosis and Ward required.")

patients = data.get("patients", {})
pids = list(patients.keys())

if pids:
    st.sidebar.markdown("---")
    sb1, sb2 = st.sidebar.columns(2)
    if sb1.button("👥 Dashboard", use_container_width=True):
        st.session_state.view = "dashboard"
        st.rerun()
    if sb2.button("🔄 Handover", use_container_width=True):
        st.session_state.view = "handover"
        st.rerun()
    st.sidebar.markdown("### 🛏 Patients")
    done_count = sum(1 for pid in pids if today in patients[pid].get("rounds",{}))
    st.sidebar.progress(done_count / len(pids))
    st.sidebar.caption(f"Rounded: {done_count}/{len(pids)}")
    for pid in pids:
        pt = patients[pid]
        has_round = today in pt.get("rounds",{})
        has_urgent = any("Urgent" in t.get("priority","") for t in pt.get("tasks",[]) if t.get("date")==today and not t.get("done"))
        icon = "✅" if has_round else "⏳"
        badge = " 🔴" if has_urgent else ""
        if st.sidebar.button(f"{icon} {pt['name']} ({pt['ward']}){badge}", key=f"sel_{pid}", use_container_width=True):
            st.session_state.selected_pid = pid
            st.session_state.view = "patient"
            st.rerun()
    st.sidebar.markdown("---")
    with st.sidebar.expander("🗑 Discharge Patient"):
        names = {patients[pid]["name"]: pid for pid in pids}
        to_rm = st.selectbox("Select", [""]+list(names.keys()))
        if st.button("Discharge / Remove") and to_rm:
            del data["patients"][names[to_rm]]
            if st.session_state.selected_pid == names[to_rm]:
                st.session_state.selected_pid = None
            save_data(data)
            st.rerun()

# ── Empty state ────────────────────────────────────────────────────────────────
if not pids:
    st.title("🏥 HousemanHelper MY")
    st.info("👈 Add your first patient from the sidebar to begin.")
    st.markdown("""
| Tab | What it does |
|---|---|
| 📋 Ward Round | Vitals + SOAP with auto vital alerts + quick plan buttons |
| 🎤 Voice Notes | Speak your notes — auto-transcribed & parsed to SOAP |
| 📝 Progress Note | Formatted note ready to copy into HIS/EMR |
| 🔬 Investigations | Track FBC, BUSE, CXR etc. with results |
| ✅ Tasks | Per-patient urgent/today/routine task list |
| 📋 Clerking | Full new admission clerking template |
| 👥 Dashboard | All patients at a glance |
| 🔄 Handover | Malaysia-style WhatsApp handover, ready to send |
    """)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# VIEW: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.view == "dashboard":
    st.title("👥 Ward Dashboard — All Patients")
    st.caption(f"{settings.get('posting','')} | {settings.get('ward','')} | {now_str}")

    rounded = sum(1 for pid in pids if today in patients[pid].get("rounds",{}))
    total_pending = sum(len([t for t in patients[pid].get("tasks",[]) if t.get("date")==today and not t.get("done")]) for pid in pids)
    urgent_ct = sum(len([t for t in patients[pid].get("tasks",[]) if t.get("date")==today and not t.get("done") and "Urgent" in t.get("priority","")]) for pid in pids)
    for_dc = sum(1 for pid in pids if "For d/c" in patients[pid].get("flags",[]))
    for_ot = sum(1 for pid in pids if "For OT" in patients[pid].get("flags",[]))

    m1,m2,m3,m4,m5,m6 = st.columns(6)
    m1.metric("Total", len(pids))
    m2.metric("Rounded", f"{rounded}/{len(pids)}")
    m3.metric("Pending Tasks", total_pending)
    m4.metric("🔴 Urgent", urgent_ct)
    m5.metric("For d/c", for_dc)
    m6.metric("For OT", for_ot)

    st.markdown("---")
    # Table header
    hc = st.columns([0.3,2.2,1.5,2,2.5,2,0.5])
    for col, h in zip(hc, ["#","Patient","Ward/Bed","Dx","Assessment","Tasks",""]): col.markdown(f"**{h}**")
    st.markdown("<hr style='margin:4px 0'>", unsafe_allow_html=True)

    for i, pid in enumerate(pids, 1):
        pt = patients[pid]
        rd = pt.get("rounds",{}).get(today,{})
        pending = [t for t in pt.get("tasks",[]) if t.get("date")==today and not t.get("done")]
        has_urgent = any("Urgent" in t.get("priority","") for t in pending)
        flags = pt.get("flags",[])

        row_bg = "#fff5f5" if has_urgent else ("#f0fff4" if rd else "#fffde7")
        st.markdown(f'<div style="background:{row_bg};border-radius:6px;padding:2px 0">', unsafe_allow_html=True)
        rc = st.columns([0.3,2.2,1.5,2,2.5,2,0.5])
        rc[0].markdown(f"**{i}**")
        d = days_admitted(pt.get("admitted",""))
        rc[1].markdown(f"**{pt['name']}**  \n{pt['age']}y {pt['sex']}{f' | D{d}' if d else ''}")
        rc[2].markdown(pt['ward'])
        rc[3].markdown(pt['diagnosis'][:40])
        if rd:
            rc[4].markdown(f"BP `{rd.get('bp','-')}` HR `{rd.get('hr','-')}` T `{rd.get('temp','-')}` SpO₂ `{rd.get('spo2','-')}%`  \n{rd.get('assessment','')[:50]}")
        else:
            rc[4].markdown("⏳ Not rounded")
        if pending:
            for t in pending[:2]:
                px = "🔴" if "Urgent" in t["priority"] else "🟡" if "Today" in t["priority"] else "🟢"
                rc[5].markdown(f"{px} {t['task'][:30]}")
            if len(pending)>2: rc[5].caption(f"+{len(pending)-2} more")
        if rc[6].button("→", key=f"dash_{pid}"):
            st.session_state.selected_pid = pid
            st.session_state.view = "patient"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

        if flags:
            fh = "".join(f'<span class="flag-chip flag-{FLAG_CSS.get(f,"other")}">{f}</span>' for f in flags)
            st.markdown(fh, unsafe_allow_html=True)
        st.markdown("")

    # Consolidated summary for ward book
    st.markdown("---")
    with st.expander("📄 Consolidated Ward Summary (copy for ward book / morning report)"):
        summary = f"WARD SUMMARY — {settings.get('posting','')} {settings.get('ward','')}\n"
        summary += f"Date: {now_str}  |  Total: {len(pids)} patients  |  Rounded: {rounded}/{len(pids)}\n"
        summary += "="*70 + "\n"
        for i, pid in enumerate(pids, 1):
            pt = patients[pid]
            rd = pt.get("rounds",{}).get(today,{})
            pending = [t for t in pt.get("tasks",[]) if t.get("date")==today and not t.get("done")]
            d = days_admitted(pt.get("admitted",""))
            summary += f"\n{i}. {pt['name']}, {pt['age']}y {pt['sex']} | {pt['ward']}{f' | D{d}' if d else ''}\n"
            summary += f"   Dx: {pt['diagnosis']}\n"
            if rd:
                summary += f"   Vitals: BP {rd.get('bp','-')} HR {rd.get('hr','-')} T {rd.get('temp','-')} SpO₂ {rd.get('spo2','-')}%\n"
                if rd.get("assessment"): summary += f"   A: {rd['assessment']}\n"
                if rd.get("plan"):       summary += f"   P: {rd['plan']}\n"
            else:
                summary += "   ⚠️ NO ROUND\n"
            if pending:
                summary += f"   Pending: {' | '.join(t['task'] for t in pending)}\n"
        st.text_area("Ward Summary", summary, height=400, label_visibility="collapsed")
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# VIEW: HANDOVER
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.view == "handover":
    st.title("🔄 Handover — Malaysia WhatsApp Style")
    hc1, hc2, hc3 = st.columns(3)
    dr_from = hc1.text_input("From (Dr)", value=settings.get("dr_name",""), placeholder="Your name")
    dr_to   = hc2.text_input("To (Dr)", placeholder="Night/PM doctor")
    shift   = hc3.selectbox("Shift", ["Morning (AM)","Afternoon (PM)","Evening","Night (On-call)"])

    rounded = sum(1 for pid in pids if today in patients[pid].get("rounds",{}))
    not_rounded = len(pids) - rounded
    urg_total = sum(len([t for t in patients[pid].get("tasks",[]) if t.get("date")==today and not t.get("done") and "Urgent" in t.get("priority","")]) for pid in pids)

    if not_rounded: st.warning(f"⚠️ {not_rounded} patient(s) not yet rounded — complete before handover.")
    if urg_total:   st.error(f"🔴 {urg_total} urgent task(s) still pending — review before handing over!")

    if st.button("🔄 Generate WhatsApp Handover", type="primary"):
        st.session_state["hw_text"] = gen_whatsapp_handover(patients, pids, today, settings, dr_from, dr_to, shift)

    if "hw_text" in st.session_state:
        st.markdown("---")
        st.caption("Copy below and paste into WhatsApp group 👇")
        st.text_area("Handover", st.session_state["hw_text"], height=520)
        with st.expander("📄 Plain text (no emojis — for handover book / formal record)"):
            plain = re.sub(r'[^\x00-\x7F*_\n|/\-:().,&@%\w\s]', '', st.session_state["hw_text"])
            plain = re.sub(r'\*([^*]+)\*', r'\1', plain)
            st.text_area("Plain Handover", plain, height=420, label_visibility="collapsed")
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# VIEW: PATIENT
# ══════════════════════════════════════════════════════════════════════════════
selected_pid = st.session_state.selected_pid
if not selected_pid or selected_pid not in patients:
    selected_pid = pids[0]
    st.session_state.selected_pid = selected_pid

p = patients[selected_pid]
idx = pids.index(selected_pid)
flags = p.get("flags", [])

fhtml = " ".join(f'<span class="flag-chip flag-{FLAG_CSS.get(f,"other")}">{f}</span>' for f in flags)
d = days_admitted(p.get("admitted",""))

st.markdown(f"""
<div class="pt-header">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <div>
      <span style="font-size:20px;font-weight:700">{p['name']}</span>
      <span style="margin-left:12px;opacity:.9">{p['age']}y {p['sex']} | {p['ward']}{f' | D{d}' if d else ''}</span>
      {f'<span style="margin-left:10px;opacity:.8;font-size:13px">MRN: {p["mrn"]}</span>' if p.get("mrn") else ""}
    </div>
    <div style="text-align:right;opacity:.9;font-size:13px">
      Patient {idx+1}/{len(pids)}<br><em>{p['diagnosis']}</em>
    </div>
  </div>
  {f'<div style="margin-top:6px">{fhtml}</div>' if fhtml else ""}
</div>
""", unsafe_allow_html=True)

nc1, nc2, nc3, nc4, nc5 = st.columns([1,1,4,1,1])
if idx > 0 and nc1.button("⬅ Prev", use_container_width=True):
    st.session_state.selected_pid = pids[idx-1]; st.rerun()
if idx < len(pids)-1 and nc2.button("Next ➡", use_container_width=True):
    st.session_state.selected_pid = pids[idx+1]; st.rerun()
with nc3:
    new_flags = st.multiselect("Flags", P_FLAGS, default=flags, label_visibility="collapsed")
    if new_flags != flags:
        p["flags"] = new_flags; save_data(data); st.rerun()
if nc4.button("👥 Dashboard", use_container_width=True):
    st.session_state.view = "dashboard"; st.rerun()
if nc5.button("🔄 Handover", use_container_width=True):
    st.session_state.view = "handover"; st.rerun()

st.markdown("---")

tab_round, tab_voice, tab_note, tab_inv, tab_tasks, tab_clerk, tab_hist = st.tabs([
    "📋 Ward Round","🎤 Voice Notes","📝 Progress Note",
    "🔬 Investigations","✅ Tasks","📋 Clerking","📚 History"
])

# ── TAB: WARD ROUND ────────────────────────────────────────────────────────────
with tab_round:
    existing = p.get("rounds",{}).get(today,{})
    if existing:
        st.success(f"✅ Rounded at {existing.get('time','')} | MO: {existing.get('mo','—')}")

    st.markdown("#### 🔢 Vitals")
    v1,v2,v3,v4,v5 = st.columns(5)
    bp   = v1.text_input("BP (mmHg)",  value=existing.get("bp",""),   placeholder="120/80")
    hr   = v2.text_input("HR (bpm)",   value=existing.get("hr",""),   placeholder="88")
    temp = v3.text_input("Temp (°C)",  value=existing.get("temp",""), placeholder="37.2")
    spo2 = v4.text_input("SpO₂ (%)",  value=existing.get("spo2",""), placeholder="98")
    rr   = v5.text_input("RR (/min)", value=existing.get("rr",""),   placeholder="18")

    vf = check_vitals(bp, hr, temp, spo2, rr)
    crit = [f for f in vf if "🚨" in f]
    warn = [f for f in vf if "⚠️" in f or "🌡️" in f or "🫁" in f]
    if crit: st.error("  |  ".join(crit))
    if warn: st.warning("  |  ".join(warn))

    mo_name = st.text_input("MO / Specialist on round", value=existing.get("mo",""), placeholder="e.g. Dr Izzat / Dr Siti (Sp. Perubatan)")

    st.markdown("#### 📋 SOAP")
    subj = st.text_area("**S — Subjective**", value=existing.get("subjective",""), height=80,
        placeholder="e.g. Patient lebih selesa hari ini. No more chest pain. Appetite improving. Still mild SOB exertion.")
    obj  = st.text_area("**O — Objective**",  value=existing.get("objective",""),  height=90,
        placeholder="e.g. Alert, GCS 15, comfortable at rest. Afebrile. Chest clear bilaterally, no wheeze. HS I+II+0.\nFBC: Hb 10.2 WBC 9.8 PLT 220. BUSE: Na 138 K 3.9 Cr 88.")
    asse = st.text_area("**A — Assessment**", value=existing.get("assessment",""), height=70,
        placeholder="e.g. Day 3 CAP, improving on IV Augmentin. Afebrile for 24h. Safe for step-down.")
    plan_key = "plan_inject_" + selected_pid
    plan = st.text_area("**P — Plan**", value=st.session_state.get(plan_key, existing.get("plan","")), height=120,
        placeholder="- Step down to oral Augmentin\n- FBC + BUSE tomorrow AM\n- Physio review\n- For d/c if afebrile x24h")

    st.markdown("**Quick add to Plan:**")
    qp_items = list(QUICK_PLANS.items())
    for row_start in range(0, len(qp_items), 5):
        row_cols = st.columns(5)
        for j, col in enumerate(row_cols):
            idx2 = row_start + j
            if idx2 < len(qp_items):
                label, text = qp_items[idx2]
                if col.button(label, key=f"qp_{idx2}_{selected_pid}"):
                    st.session_state[plan_key] = plan + text
                    st.rerun()

    st.markdown("---")
    s1, s2 = st.columns([2,1])
    def do_save():
        if "rounds" not in p: p["rounds"] = {}
        p["rounds"][today] = {
            "bp":bp,"hr":hr,"temp":temp,"spo2":spo2,"rr":rr,
            "subjective":subj,"objective":obj,"assessment":asse,"plan":plan,
            "mo":mo_name,"time":datetime.now().strftime("%H:%M")
        }
        if plan_key in st.session_state: del st.session_state[plan_key]
        save_data(data)
    with s1:
        if st.button("💾 Save Round Entry", type="primary", use_container_width=True):
            do_save(); st.success("✅ Saved!")
    with s2:
        if idx < len(pids)-1 and st.button("Save & Next ➡", use_container_width=True):
            do_save(); st.session_state.selected_pid = pids[idx+1]; st.rerun()

# ── TAB: VOICE NOTES ───────────────────────────────────────────────────────────
with tab_voice:
    api_key = os.environ.get("GEMINI_API_KEY") or settings.get("api_key", "")

    if not _HAS_AI:
        st.error("`google-generativeai` package missing. Run: `pip install google-generativeai`")
    elif not api_key:
        st.warning("⚠️ No API key set — add it in ⚙️ Settings (sidebar). Get one FREE at aistudio.google.com.")

    st.markdown("#### 🎤 Voice-to-Note")
    st.caption(
        "Speak in **any language** — English, Bahasa Malaysia, Mandarin, Cantonese, or mixed. "
        "Whisper auto-detects the language of each recording. "
        "Tap **Doctor / Patient** to tag who is speaking, then record."
    )

    # ── Speaker toggle ────────────────────────────────────────────────────────
    if "voice_spk" not in st.session_state:
        st.session_state.voice_spk = "Dr"

    spk_col1, spk_col2, spk_col3 = st.columns([1, 1, 5])
    if spk_col1.button(
        "👨‍⚕️ Doctor",
        type="primary" if st.session_state.voice_spk == "Dr" else "secondary",
        use_container_width=True
    ):
        st.session_state.voice_spk = "Dr"; st.rerun()
    if spk_col2.button(
        "🧑 Patient",
        type="primary" if st.session_state.voice_spk == "Pt" else "secondary",
        use_container_width=True
    ):
        st.session_state.voice_spk = "Pt"; st.rerun()
    spk_col3.caption(
        f"Now tagging as: **{'👨‍⚕️ Doctor' if st.session_state.voice_spk == 'Dr' else '🧑 Patient'}** "
        "— switch before each segment"
    )

    # ── Multi-recording support ───────────────────────────────────────────────
    segs_key    = f"v_segs_{selected_pid}"
    counter_key = f"v_cnt_{selected_pid}"
    if segs_key    not in st.session_state: st.session_state[segs_key]    = []
    if counter_key not in st.session_state: st.session_state[counter_key] = 0

    spk_label  = st.session_state.voice_spk
    widget_key = f"audio_{selected_pid}_{st.session_state[counter_key]}"
    hash_key   = f"ahash_{widget_key}"

    audio_clip = st.audio_input(
        f"🎙 Record ({spk_label} speaking) — any language, auto-detected",
        key=widget_key
    )

    # ── Transcribe with Whisper ───────────────────────────────────────────────
    if audio_clip is not None:
        audio_bytes = audio_clip.read()
        clip_hash   = hash(audio_bytes)
        if clip_hash != st.session_state.get(hash_key):
            st.session_state[hash_key] = clip_hash
            model = get_whisper_model()
            if model is None:
                st.error("Whisper failed to load. Run: `pip install faster-whisper`")
            else:
                with st.spinner("Transcribing... (auto-detecting language)"):
                    tmp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                            tmp.write(audio_bytes); tmp_path = tmp.name
                        wsegs, info = model.transcribe(tmp_path, language=None, beam_size=5)
                        text = " ".join(s.text.strip() for s in wsegs).strip()
                        os.unlink(tmp_path); tmp_path = None
                        if text:
                            lang_name = LANG_NAMES.get(info.language, info.language)
                            st.session_state[segs_key].append({
                                "spk": spk_label, "text": text,
                                "lang": f"{lang_name} {info.language_probability:.0%}"
                            })
                            st.rerun()
                        else:
                            st.warning("No speech detected — speak louder or closer to mic.")
                    except Exception as e:
                        st.error(f"Transcription error: {e}")
                        if tmp_path and os.path.exists(tmp_path): os.unlink(tmp_path)

    # ── Segments list with individual delete ──────────────────────────────────
    segs = st.session_state[segs_key]

    if segs:
        st.markdown(f"**Recorded segments ({len(segs)}):**")
        for i, seg in enumerate(segs):
            icon = "👨‍⚕️" if seg["spk"] == "Dr" else "🧑"
            sc1, sc2, sc3 = st.columns([0.06, 0.84, 0.1])
            sc1.markdown(icon)
            sc2.markdown(f"**[{seg['spk']}]** {seg['text']}  \n*{seg['lang']}*")
            if sc3.button("🗑", key=f"delseg_{selected_pid}_{i}", help="Remove this segment"):
                st.session_state[segs_key].pop(i); st.rerun()

        st.markdown("")
        ab1, ab2 = st.columns(2)
        if ab1.button("➕ Add another recording", use_container_width=True):
            st.session_state[counter_key] += 1; st.rerun()
        if ab2.button("🗑 Clear ALL segments", use_container_width=True):
            st.session_state[segs_key]    = []
            st.session_state[counter_key] = 0
            for k in ["rf_s","rf_o","rf_a","rf_p","rf_raw","v_translated"]:
                st.session_state.pop(k, None)
            st.rerun()
    else:
        st.info("No segments yet. Select speaker above, then click the mic to record.")

    # Build combined transcript from all segments
    running = "\n".join(f"[{s['spk']}] {s['text']}" for s in segs)

    # ── Step 1: Translate ──────────────────────────────────────────────────────
    st.markdown("---")

    key_err = validate_api_key(api_key) if _HAS_AI else None
    if key_err:
        st.error(f"🔑 {key_err}")

    st.markdown("**Step 2 — Translate to English**")
    st.caption("Translates Malay / Chinese / mixed speech to English while keeping speaker tags. Review before refining.")

    can_act = _HAS_AI and not key_err and bool(running.strip())

    if st.button("🌐 Translate to English", type="primary", disabled=not can_act, use_container_width=False):
        with st.spinner("Translating..."):
            try:
                translated = translate_to_english(running, api_key)
                st.session_state["v_translated"] = translated
                # clear any previous refinement so user re-refines from new translation
                for k in ["rf_s","rf_o","rf_a","rf_p","rf_raw"]:
                    st.session_state.pop(k, None)
                st.rerun()
            except _gapi_exc.PermissionDenied:
                st.error("❌ Invalid Gemini API key. Check ⚙️ Settings or your `.env` file. Get a free key at aistudio.google.com.")
            except _gapi_exc.ResourceExhausted:
                st.error("⚠️ Rate limit hit — wait a moment and try again (free tier: 15 requests/min).")
            except Exception as e:
                st.error(f"Translation failed: {e}")

    # Editable translation
    if "v_translated" in st.session_state:
        st.session_state["v_translated"] = st.text_area(
            "English transcript (edit if needed before refining)",
            value=st.session_state["v_translated"],
            height=160,
            key="v_translated_edit"
        )

    # ── Step 2: Refine to SOAP ─────────────────────────────────────────────
    st.markdown("**Step 3 — Refine to SOAP Note**")
    st.caption("Takes the English transcript and structures it into a proper clinical SOAP note.")

    translate_done = "v_translated" in st.session_state
    refine_src = st.session_state.get("v_translated", running)

    if not translate_done:
        st.info("Complete translation first (Step 2), then refine.")

    if st.button("🧠 Refine to SOAP", type="primary",
                 disabled=not (can_act and translate_done), use_container_width=False):
        with st.spinner("Refining into SOAP note..."):
            try:
                result = refine_with_claude(refine_src, api_key)
                st.session_state.update({
                    "rf_s": result["subjective"], "rf_o": result["objective"],
                    "rf_a": result["assessment"], "rf_p": result["plan"],
                    "rf_raw": result["raw"]
                })
                st.rerun()
            except _gapi_exc.PermissionDenied:
                st.error("❌ Invalid Gemini API key. Check ⚙️ Settings or your `.env` file. Get a free key at aistudio.google.com.")
            except _gapi_exc.ResourceExhausted:
                st.error("⚠️ Rate limit — wait a moment and try again (free tier: 15 requests/min).")
            except Exception as e:
                st.error(f"Refinement failed: {e}")

    # ── Refined SOAP output ────────────────────────────────────────────────────
    if "rf_s" in st.session_state:
        st.markdown("---")
        st.markdown("**✨ Refined Note — review and edit before applying**")
        rc1, rc2 = st.columns(2)
        with rc1:
            rf_s = st.text_area("S — Subjective", value=st.session_state.get("rf_s",""), height=120, key="rfs_edit")
            rf_o = st.text_area("O — Objective",  value=st.session_state.get("rf_o",""), height=120, key="rfo_edit")
        with rc2:
            rf_a = st.text_area("A — Assessment", value=st.session_state.get("rf_a",""), height=120, key="rfa_edit")
            rf_p = st.text_area("P — Plan",        value=st.session_state.get("rf_p",""), height=120, key="rfp_edit")

        with st.expander("📄 Raw AI output"):
            st.text(st.session_state.get("rf_raw",""))

        ac1, ac2 = st.columns([1, 1])
        with ac1:
            if st.button("✅ Apply to Ward Round", type="primary", use_container_width=True):
                ex = p.get("rounds",{}).get(today,{})
                if "rounds" not in p: p["rounds"] = {}
                p["rounds"][today] = {
                    **ex,
                    "subjective": rf_s, "objective": rf_o,
                    "assessment": rf_a, "plan": rf_p,
                    "time": ex.get("time", datetime.now().strftime("%H:%M"))
                }
                save_data(data)
                for k in ["rf_s","rf_o","rf_a","rf_p","rf_raw","v_translated"]:
                    st.session_state.pop(k, None)
                st.success("✅ Applied! Go to 📋 Ward Round to add vitals and save.")
                st.rerun()
        with ac2:
            if st.button("🔁 Re-refine", use_container_width=True):
                combined = f"[Dr] Subjective: {rf_s}\n[Dr] Objective: {rf_o}\n[Dr] Assessment: {rf_a}\n[Dr] Plan: {rf_p}"
                with st.spinner("Re-refining..."):
                    try:
                        r2 = refine_with_claude(combined, api_key)
                        st.session_state.update({
                            "rf_s": r2["subjective"], "rf_o": r2["objective"],
                            "rf_a": r2["assessment"], "rf_p": r2["plan"], "rf_raw": r2["raw"]
                        })
                        st.rerun()
                    except _gapi_exc.PermissionDenied:
                        st.error("❌ Invalid Gemini API key. Check ⚙️ Settings.")
                    except Exception as e:
                        st.error(f"Error: {e}")

# ── TAB: PROGRESS NOTE ─────────────────────────────────────────────────────────
with tab_note:
    rd = p.get("rounds",{}).get(today,{})
    if not rd:
        st.warning("⚠️ No round entry today. Complete Ward Round first.")
    else:
        st.caption("Ctrl+A → Ctrl+C → paste into HIS/EMR")
        d2 = days_admitted(p.get("admitted",""))
        note = f"""PROGRESS NOTE
{"─"*60}
Date     : {now_str}   Time : {rd.get('time','')}
Patient  : {p['name']}{"  |  MRN: "+p['mrn'] if p.get('mrn') else ""}
Age/Sex  : {p['age']}y / {p['sex']}
Ward/Bed : {p['ward']}{"  |  Day "+str(d2)+" of admission" if d2 else ""}
Diagnosis: {p['diagnosis']}
{"─"*60}
VITALS:
  BP {rd.get('bp','?')} mmHg  |  HR {rd.get('hr','?')} bpm  |  Temp {rd.get('temp','?')}°C
  SpO₂ {rd.get('spo2','?')}%  |  RR {rd.get('rr','?')}/min
{"─"*60}

S (SUBJECTIVE):
{rd.get('subjective','-') or '-'}

O (OBJECTIVE):
{rd.get('objective','-') or '-'}

A (ASSESSMENT):
{rd.get('assessment','-') or '-'}

P (PLAN):
{rd.get('plan','-') or '-'}
{"─"*60}
{"MO/Specialist: "+rd['mo'] if rd.get('mo') else ""}
Documented by: Houseman  Dr {settings.get('dr_name','')}
"""
        st.text_area("Progress Note", note, height=480, label_visibility="collapsed")

# ── TAB: INVESTIGATIONS ────────────────────────────────────────────────────────
with tab_inv:
    st.markdown(f"#### 🔬 Investigations — {p['name']}")
    with st.form("add_inv", clear_on_submit=True):
        ic1,ic2,ic3 = st.columns([3,1,2])
        inv_name   = ic1.selectbox("Investigation", MY_INV)
        inv_status = ic2.selectbox("Status", ["Ordered","Sent","Resulted","Not done"])
        inv_result = ic3.text_input("Result", placeholder="e.g. Hb 10.2, WBC 9.8")
        ic4,ic5   = st.columns(2)
        inv_date   = ic4.text_input("Date ordered", value=today)
        inv_urgent = ic5.checkbox("Urgent / STAT")
        inv_remark = st.text_input("Remarks", placeholder="e.g. for AKI monitoring")
        if st.form_submit_button("➕ Add"):
            if "investigations" not in p: p["investigations"] = []
            p["investigations"].append({"name":inv_name,"status":inv_status,"result":inv_result,
                                        "date":inv_date,"urgent":inv_urgent,"remark":inv_remark})
            save_data(data); st.rerun()

    invs = p.get("investigations", [])
    if not invs:
        st.info("No investigations yet. Add from the form above.")
    else:
        def show_invs(title, statuses):
            group = [(i,v) for i,v in enumerate(invs) if v.get("status") in statuses]
            if not group: return
            st.markdown(f"**{title}** ({len(group)})")
            for i, inv in group:
                c1,c2,c3,c4,c5 = st.columns([2.5,1.5,2.5,2,0.5])
                c1.markdown(f"{'🔴 ' if inv.get('urgent') else ''}**{inv['name']}**")
                ns = c2.selectbox("", ["Ordered","Sent","Resulted","Not done"],
                    index=["Ordered","Sent","Resulted","Not done"].index(inv.get("status","Ordered")),
                    key=f"invs_{i}", label_visibility="collapsed")
                if ns != inv.get("status"):
                    p["investigations"][i]["status"] = ns; save_data(data); st.rerun()
                nr = c3.text_input("", value=inv.get("result",""), placeholder="Result",
                    key=f"invr_{i}", label_visibility="collapsed")
                if nr != inv.get("result",""):
                    p["investigations"][i]["result"] = nr; save_data(data)
                c4.caption(f"{inv.get('date','')}  {inv.get('remark','')}")
                if c5.button("🗑", key=f"invd_{i}"):
                    p["investigations"].pop(i); save_data(data); st.rerun()

        show_invs("⏳ Ordered / Sent (Pending)", ["Ordered","Sent"])
        show_invs("✅ Resulted", ["Resulted"])
        show_invs("❌ Not done / Cancelled", ["Not done"])

        resulted_with_values = [v for v in invs if v["status"]=="Resulted" and v.get("result")]
        if resulted_with_values:
            st.markdown("---")
            st.markdown("**📋 Results Summary** *(copy into O section)*")
            st.code("\n".join(f"{v['name']}: {v['result']}" for v in resulted_with_values))

# ── TAB: TASKS ─────────────────────────────────────────────────────────────────
with tab_tasks:
    st.markdown(f"#### ✅ Tasks — {p['name']}")
    with st.form("add_task", clear_on_submit=True):
        tc1,tc2,tc3 = st.columns([4,1,1])
        task_text = tc1.text_input("New task", placeholder="e.g. Order FBC, refer nephrology, CXR today")
        task_prio = tc2.selectbox("Priority", ["🔴 Urgent","🟡 Today","🟢 Routine"])
        task_cat  = tc3.selectbox("Type", ["Investigations","Referral","Medication","Procedure","Notify","Other"])
        if st.form_submit_button("Add Task", type="primary"):
            if task_text:
                if "tasks" not in p: p["tasks"] = []
                p["tasks"].append({"task":task_text,"priority":task_prio,"category":task_cat,"done":False,"date":today})
                save_data(data); st.rerun()

    today_tasks = [(i,t) for i,t in enumerate(p.get("tasks",[])) if t.get("date")==today]
    if not today_tasks:
        st.info("No tasks today.")
    else:
        def render_tasks(tlist, hdr):
            if not tlist: return
            st.markdown(f"**{hdr}**")
            for i, t in tlist:
                c1,c2,c3 = st.columns([0.07,0.73,0.2])
                nd = c1.checkbox("", value=t.get("done",False), key=f"tk_{selected_pid}_{i}")
                if nd != t.get("done"):
                    p["tasks"][i]["done"] = nd; save_data(data); st.rerun()
                c2.markdown(f"~~{t['task']}~~" if t.get("done") else t["task"])
                c3.caption(t.get("category",""))
        render_tasks([(i,t) for i,t in today_tasks if "Urgent" in t.get("priority","") and not t.get("done")], "🔴 Urgent")
        render_tasks([(i,t) for i,t in today_tasks if "Today"  in t.get("priority","") and not t.get("done")], "🟡 Today")
        render_tasks([(i,t) for i,t in today_tasks if "Routine" in t.get("priority","") and not t.get("done")], "🟢 Routine")
        done_t = [(i,t) for i,t in today_tasks if t.get("done")]
        if done_t:
            with st.expander(f"✅ Completed ({len(done_t)})"):
                render_tasks(done_t, "Done")

# ── TAB: CLERKING ──────────────────────────────────────────────────────────────
with tab_clerk:
    st.markdown("#### 📋 New Admission Clerking Template")
    ck = p.get("clerking", {})
    c1, c2 = st.columns(2)
    with c1:
        cl_pc   = st.text_area("PC — Presenting Complaint", value=ck.get("pc",""), height=60, placeholder="e.g. Chest pain 2/7, SOB 1/7")
        cl_hopi = st.text_area("HoPI — History of Presenting Illness", value=ck.get("hopi",""), height=110,
            placeholder="Mr/Ms X is a Xy/o M/F with background of... who presented with...\nOnset, character, severity, radiation, associated symptoms, progression...")
        cl_pmh  = st.text_area("PMH / PSH — Past Medical / Surgical Hx", value=ck.get("pmh",""), height=60,
            placeholder="e.g. DM2 (metformin), HPT (amlodipine), IHD (PTCA 2020)")
        cl_dh   = st.text_area("Drug Hx + Allergies", value=ck.get("dh",""), height=60,
            placeholder="e.g. Metformin 500mg BD, Amlodipine 5mg OD\nAllergy: Penicillin (rash)")
    with c2:
        cl_sh   = st.text_area("SH — Social History", value=ck.get("sh",""), height=60,
            placeholder="e.g. Married, works as clerk. Ex-smoker 20 pack-yr stopped 2015. No alcohol.")
        cl_fh   = st.text_area("FH — Family History", value=ck.get("fh",""), height=50,
            placeholder="e.g. Father: DM, HPT. Mother: Ca breast.")
        cl_ros  = st.text_area("ROS — Review of Systems", value=ck.get("ros",""), height=60,
            placeholder="CVS: palpitations (-) ankle swelling (+)\nResp: SOB (+) haemoptysis (-)\nGIT: N/V (-) diarrhoea (-)")
        cl_ex   = st.text_area("Examination Findings", value=ck.get("ex",""), height=110,
            placeholder="Alert, GCS 15, comfortable at rest.\nVitals: BP 130/80 HR 88 T 37.2 SpO₂ 98% RR 18\nCVS: HS I+II+0, no murmur. JVP not raised.\nChest: bibasal crepitations. Abd: soft, NT, BS+.")
    cl_imp  = st.text_area("Impression / DDx", value=ck.get("imp",""), height=70,
        placeholder="1. Community acquired pneumonia (CAP)\n2. Acute exacerbation of CCF\nDDx: PE")
    cl_plan = st.text_area("Initial Plan", value=ck.get("cl_plan",""), height=90,
        placeholder="- IV Augmentin 1.2g TDS\n- O2 via nasal prong 2L/min, target SpO₂ >95%\n- FBC, BUSE, LFT, PT/APTT, CXR, ECG\n- Strict I&O, input 2L/day\n- For MO review")
    if st.button("💾 Save & Generate Clerking Note", type="primary"):
        p["clerking"] = {"pc":cl_pc,"hopi":cl_hopi,"pmh":cl_pmh,"dh":cl_dh,"sh":cl_sh,
                         "fh":cl_fh,"ros":cl_ros,"ex":cl_ex,"imp":cl_imp,"cl_plan":cl_plan,
                         "time":datetime.now().strftime("%d/%m/%Y %H:%M")}
        save_data(data); st.success("Saved!"); st.rerun()
    if p.get("clerking"):
        ck2 = p["clerking"]
        st.markdown("---")
        st.caption("Copy and paste into HIS/EMR")
        note = f"""CLERKING NOTE
{"─"*60}
Date/Time : {ck2.get('time','')}
Patient   : {p['name']}  |  {p['age']}y {p['sex']}{"  |  MRN: "+p['mrn'] if p.get('mrn') else ""}
Ward/Bed  : {p['ward']}
Diagnosis : {p['diagnosis']}
{"─"*60}

PC:
{ck2.get('pc','-')}

HoPI:
{ck2.get('hopi','-')}

PMH / PSH:
{ck2.get('pmh','-')}

Drug History + Allergies:
{ck2.get('dh','-')}

Social History:
{ck2.get('sh','-')}

Family History:
{ck2.get('fh','-')}

Review of Systems:
{ck2.get('ros','-')}

Examination:
{ck2.get('ex','-')}

Impression / DDx:
{ck2.get('imp','-')}

Initial Plan:
{ck2.get('cl_plan','-')}
{"─"*60}
Clerked by: Houseman  Dr {settings.get('dr_name','')}
"""
        st.text_area("Clerking Note", note, height=520, label_visibility="collapsed")

# ── TAB: HISTORY ───────────────────────────────────────────────────────────────
with tab_hist:
    st.markdown(f"#### 📚 Round History — {p['name']}")
    rounds = p.get("rounds", {})
    if not rounds:
        st.info("No previous rounds recorded.")
    else:
        for d3 in sorted(rounds.keys(), reverse=True):
            rd2 = rounds[d3]
            label = f"📅 {d3}{'  (Today)' if d3==today else ''}  —  {rd2.get('assessment','')[:55]}"
            with st.expander(label):
                st.markdown(f"**Time:** {rd2.get('time','?')}  |  **MO:** {rd2.get('mo','—')}")
                st.markdown(f"**Vitals:** BP `{rd2.get('bp','-')}` | HR `{rd2.get('hr','-')}` | T `{rd2.get('temp','-')}°C` | SpO₂ `{rd2.get('spo2','-')}%`")
                st.markdown(f"**S:** {rd2.get('subjective','-')}")
                st.markdown(f"**O:** {rd2.get('objective','-')}")
                st.markdown(f"**A:** {rd2.get('assessment','-')}")
                st.markdown(f"**P:** {rd2.get('plan','-')}")
