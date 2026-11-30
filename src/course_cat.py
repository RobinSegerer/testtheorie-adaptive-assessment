"""Lecture-aligned formative CAT. All database calls are server-side."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import random
import secrets
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import streamlit as st
from src.scoring import estimate_theta_eap

BANK_PATH = Path(__file__).resolve().parents[1] / "data" / "course_items_hs26.json"
N_ITEMS = 20
KEY = "tt_cat_"

def setting(name, default=""):
    try:
        return str(st.secrets.get(name, os.environ.get(name, default)))
    except Exception:
        return os.environ.get(name, default)

def db(table, method="GET", payload=None, params=None, minimal=False):
    url = setting("SUPABASE_URL").rstrip("/") + "/rest/v1/" + table
    key = setting("SUPABASE_SERVER_KEY")
    if not url.startswith("https://") or not key:
        raise RuntimeError("Supabase not configured")
    if params:
        url += "?" + urlencode(params)
    headers = {"apikey": key, "Content-Type": "application/json",
               "Prefer": "return=minimal" if minimal else "return=representation"}
    # Legacy service_role JWTs require Authorization; new sb_secret keys do not.
    if key.startswith("eyJ"):
        headers["Authorization"] = "Bearer " + key
    req = Request(url, data=None if payload is None else json.dumps(payload).encode(),
                  headers=headers, method=method)
    with urlopen(req, timeout=15) as response:
        raw = response.read()
        return json.loads(raw) if raw else []

def read_all(table, params=None):
    result = []
    offset = 0
    while True:
        batch = db(table, params={**(params or {}), "limit": "500", "offset": str(offset)})
        result.extend(batch)
        if len(batch) < 500:
            return result
        offset += len(batch)

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def new_id():
    return str(uuid.uuid4())

def now():
    return datetime.now(timezone.utc).isoformat()

def bank():
    raw = BANK_PATH.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()

def version_config(bank_hash, items, version=None):
    version = version or setting("TT_CAT_CALIBRATION_VERSION", "expert-v1")
    if version == "expert-v1":
        return version, {i["item_id"]: float(i["b_value"]) for i in items}
    rows = db("tt_cat_calibrations", params={"version": "eq."+version, "bank_hash": "eq."+bank_hash})
    if len(rows) != 1:
        raise RuntimeError("Unknown calibration version or changed item bank")
    params = rows[0]["parameters"]
    if set(params) != {i["item_id"] for i in items}:
        raise RuntimeError("Incomplete calibration")
    return version, {k: float(v) for k,v in params.items()}

def estimates(responses):
    # Fixed standard-normal prior provides common scale across rounds.
    return estimate_theta_eap([{"b_value": r["beta"], "correct": r["correct"]} for r in responses],
                              theta_min=-6, theta_max=6, theta_step=.05, prior_sd=1.)

def pick(items, responses, beta, seen, mode, theta):
    counts = Counter(int(r["lecture"]) for r in responses)
    used = {r["item_id"] for r in responses}
    remaining = [i for i in items if i["item_id"] not in used and counts[i["lecture"]] < 2]
    if mode == "ranked":
        remaining = [i for i in remaining if i["item_id"] not in seen]
    if not remaining:
        raise RuntimeError("No eligible item")
    # Routing covers all lectures before any lecture appears twice.
    least = min(counts[i["lecture"]] for i in remaining)
    pool = [i for i in remaining if counts[i["lecture"]] == least]
    fresh = [i for i in pool if i["item_id"] not in seen]
    pool = fresh or pool
    if len(responses) < 10:
        rule = "routing"
        target = random.choice([-1.5, 0., 1.5])
    elif random.random() < .20:
        return random.choice(pool), "exploration"
    else:
        target, rule = theta, "adaptive"
    # In 1PL maximum information corresponds to beta nearest theta.
    top = sorted(pool, key=lambda i: abs(beta[i["item_id"]]-target))[:3]
    return random.choice(top), rule

def session_player():
    return st.session_state.get(KEY+"player")

def login():
    st.subheader("Teilnahme")
    st.caption("Pseudonyme Teilnahme. Keine Namen, E-Mail-Adressen oder Matrikelnummern eingeben. "
               "Antworten, Bearbeitungszeiten und Testwerte werden zur Itemanalyse gespeichert. "
               "Die Rangliste zeigt nur automatisch erzeugte Pseudonyme.")
    course = setting("TT_CAT_COURSE_CODE")
    if not course:
        st.warning("Der Kurszugang wurde noch nicht konfiguriert.")
        return
    code = st.text_input("Kurscode", type="password")
    token = st.text_input("Persönlicher Wiederanmeldecode (falls vorhanden)", type="password")
    consent = st.checkbox("Ich habe die Hinweise zur Datenspeicherung gelesen und möchte teilnehmen.")
    if st.button("Teilnehmen / anmelden", disabled=not consent):
        if not hmac.compare_digest(code, course):
            st.error("Kurscode ungültig.")
            return
        if token:
            rows = db("tt_cat_players", params={"token_hash": "eq."+digest(token.strip()), "select": "id,alias"})
            if len(rows) != 1:
                st.error("Wiederanmeldecode ungültig.")
                return
            st.session_state[KEY+"player"] = rows[0]
        else:
            token = secrets.token_urlsafe(32)
            pid = new_id()
            alias = "Psy-"+secrets.token_hex(5).upper()
            db("tt_cat_players", "POST", {"id":pid,"alias":alias,"token_hash":digest(token)}, minimal=True)
            st.session_state[KEY+"player"] = {"id":pid,"alias":alias}
            st.session_state[KEY+"recovery"] = token
        st.rerun()

def attempts(player):
    return read_all("tt_cat_attempts", {"player_id":"eq."+player["id"],"order":"started_at.asc,id.asc"})

def responses(attempt_id):
    return read_all("tt_cat_responses", {"attempt_id":"eq."+attempt_id,"order":"position.asc"})

def previous_items(history, current_id=None):
    seen = set()
    for a in history:
        if a["id"] != current_id:
            seen.update(r["item_id"] for r in responses(a["id"]))
    return seen

def ranking(version, round_id, bank_hash, player):
    rows = read_all("tt_cat_attempts", {"version":"eq."+version,"round_id":"eq."+round_id,
                    "bank_hash":"eq."+bank_hash,"mode":"eq.ranked","finished_at":"not.is.null",
                    "select":"player_id,score,tt_cat_players(alias)","order":"score.desc,player_id.asc"})
    st.subheader("Bestenliste – aktuelle Runde")
    st.caption("Gleiche Itembank, Kalibrierung und Testlänge. Score = 500 + 100 × η (gerundet). "
               "Bei a-priori-Parametern ist der Vergleich vorläufig; keine Prüfungsnote.")
    ranks = []
    last = None
    rank = 0
    for i,r in enumerate(rows,1):
        if r["score"] != last:
            rank = i
            last = r["score"]
        ranks.append({"Rang":rank,"Pseudonym":r["tt_cat_players"]["alias"],"Score":r["score"]})
    if ranks:
        st.dataframe(pd.DataFrame(ranks[:50]),hide_index=True,use_container_width=True)
    else:
        st.info("Noch keine abgeschlossenen gewerteten Tests.")
    own = [r["score"] for r in read_all("tt_cat_attempts",{"player_id":"eq."+player["id"],
          "version":"eq."+version,"bank_hash":"eq."+bank_hash,"mode":"eq.ranked","score":"not.is.null",
          "select":"score","order":"score.desc"})]
    if own:
        st.metric("Persönlicher Bestscore auf dieser Skala",max(own))

def run_attempt(attempt, items, bank_hash, player, history):
    version, beta = version_config(bank_hash,items,attempt["version"])
    if attempt["bank_hash"] != bank_hash:
        st.warning("Diese Itembank-Version ist nicht mehr verfügbar.")
        return
    aid = attempt["id"]
    rs = responses(aid)
    theta,se = estimates(rs)
    if attempt["mode"]=="practice" or len(rs)==N_ITEMS:
        st.metric("Fähigkeit η",f"{theta:.2f}")
        st.caption(f"Posterior-SD = {se:.2f}")
    st.caption(f"{len(rs)}/{N_ITEMS} Items · {version}")
    st.progress(len(rs)/N_ITEMS)
    if len(rs) == N_ITEMS:
        if not attempt["finished_at"]:
            payload={"finished_at":now(),"theta":theta,"se":se,
                     "score":round(500+100*theta) if attempt["mode"]=="ranked" else None,"pending":None}
            db("tt_cat_attempts","PATCH",payload,{"id":"eq."+aid,"finished_at":"is.null"},minimal=True)
        st.success("Test abgeschlossen.")
        st.metric("Testscore",round(500+100*theta))
        byid={i["item_id"]:i for i in items}
        st.dataframe(pd.DataFrame([{"Vorlesung":f"VL {v}","Richtig":sum(r["correct"] for r in rs if r["lecture"]==v),
                                    "Anzahl":sum(r["lecture"]==v for r in rs)} for v in range(1,11)]),hide_index=True)
        with st.expander("Lösungen und Begründungen"):
            for r in rs:
                it=byid[r["item_id"]]
                st.markdown("**"+it["stem"]+"**")
                st.write(("Richtig" if r["correct"] else "Falsch")+": "+it["options"][it["correct_key"]])
                st.caption(it["rationale"])
        if st.button("Zur Übersicht"):
            st.session_state.pop(KEY+"attempt",None)
            st.rerun()
        return

    if attempt["mode"]=="practice" and rs:
        last=rs[-1]; it=next(i for i in items if i["item_id"]==last["item_id"])
        st.info(("Richtig: " if last["correct"] else "Falsch: ")+it["rationale"])
    pending=attempt.get("pending")
    if not pending or pending["position"] != len(rs)+1:
        seen=previous_items(history,aid)
        item,rule=pick(items,rs,beta,seen,attempt["mode"],theta)
        order=list(item["options"]); secrets.SystemRandom().shuffle(order)
        pending={"item_id":item["item_id"],"order":order,"position":len(rs)+1,"rule":rule,"presented_at":now()}
        # Persist the actual item before showing it so a reload cannot redraw it.
        db("tt_cat_attempts","PATCH",{"pending":pending},{"id":"eq."+aid,"finished_at":"is.null"},minimal=True)
        st.rerun()
        return
    it=next(i for i in items if i["item_id"]==pending["item_id"])
    st.caption(f"Vorlesung {it['lecture']}" if attempt["mode"]=="ranked" else f"Vorlesung {it['lecture']} · {'Routing' if pending['rule']=='routing' else 'Adaptiv / Erprobung'}")
    st.write(it["stem"])
    choice=st.radio("Eine Antwort auswählen",pending["order"],format_func=lambda k:it["options"][k],
                    index=None,key=KEY+aid+str(pending["position"])+it["item_id"])
    if st.button("Antwort speichern",disabled=choice is None,type="primary"):
        row={"attempt_id":aid,"item_id":it["item_id"],"position":len(rs)+1,"lecture":it["lecture"],
             "selected_key":choice,"displayed_order":pending["order"],"correct":int(choice==it["correct_key"]),
             "beta":beta[it["item_id"]],"theta_before":theta,"selection_rule":pending["rule"],
             "elapsed_seconds":max(0.,time.time()-datetime.fromisoformat(pending["presented_at"]).timestamp())}
        new_theta,new_se=estimates(rs+[row])
        row.update(theta_after=new_theta,se_after=new_se)
        db("tt_cat_responses","POST",row,minimal=True)
        st.rerun()

def render_admin(items, bank_hash):
    from src.course_calibration import calibrate
    with st.expander("Dozierendenbereich"):
        pw=setting("TT_CAT_ADMIN_CODE")
        entered=st.text_input("Administrationscode",type="password",key=KEY+"admin")
        if not pw or not hmac.compare_digest(entered,pw):
            return
        if st.button("Antwortdaten laden und Kandidatenparameter schätzen"):
            ats=read_all("tt_cat_attempts",{"bank_hash":"eq."+bank_hash,
                         "select":"id,player_id,started_at,mode,finished_at,version","order":"started_at.asc,id.asc"})
            # First exposure is selected across all attempts, including unfinished ones.
            ats_byid={a["id"]:a for a in ats}
            rows=[{**r,**{"player_id":ats_byid[r["attempt_id"]]["player_id"],
                         "mode":ats_byid[r["attempt_id"]]["mode"]}} for r in
                  read_all("tt_cat_responses",{"select":"attempt_id,item_id,position,lecture,correct,beta,selected_key,displayed_order,theta_before,theta_after,se_after,elapsed_seconds,selection_rule,answered_at",
                            "order":"answered_at.asc,attempt_id.asc,position.asc"}) if r["attempt_id"] in ats_byid]
            st.session_state[KEY+"admin_data"]=rows
            st.session_state[KEY+"calibration"]=calibrate(items,rows)
        if KEY+"calibration" in st.session_state:
            result=st.session_state[KEY+"calibration"]
            st.download_button("Pseudonymisierte Antwortdaten (CSV)",pd.DataFrame(st.session_state[KEY+"admin_data"]).to_csv(index=False).encode(),"tt_cat_responses.csv")
            st.dataframe(pd.DataFrame(result["diagnostics"]),hide_index=True,use_container_width=True)
            st.caption(result["message"])
            if result["parameters"] is not None:
                st.download_button("Kandidatenparameter (JSON)",json.dumps(result["parameters"],indent=2),"candidate_beta.json")
                reviewed=st.checkbox("Modellpassung, Dimensionalität, lokale Abhängigkeit und Vergleichbarkeit extern geprüft; Kandidaten zur Pilotierung freigeben.")
                if st.button("Neue Kalibrierung als Version speichern",disabled=not reviewed):
                    v="pilot-"+uuid.uuid4().hex[:12]
                    db("tt_cat_calibrations","POST",{"version":v,"bank_hash":bank_hash,"parameters":result["parameters"],
                        "diagnostics":{"items":result["diagnostics"],"message":result["message"]}},minimal=True)
                    st.success("Gespeichert: "+v+". Aktivierung über TT_CAT_CALIBRATION_VERSION; neue Runde erforderlich.")

def render():
    st.title("Testtheorie · Adaptives Lernen")
    st.caption("HS 2026 · Lernplattform, keine benotete Prüfung")
    if not setting("SUPABASE_URL") or not setting("SUPABASE_SERVER_KEY"):
        st.warning("Supabase-Verbindung fehlt. Bitte die serverseitigen Streamlit-Secrets konfigurieren.")
        return
    try:
        items,bank_hash=bank()
        version,beta=version_config(bank_hash,items)
        round_id=setting("TT_CAT_ROUND","HS26-Runde-1")+"-"+version+"-"+bank_hash[:8]
        player=session_player()
        if not player:
            login()
            return
        st.caption("Dein Pseudonym: "+player["alias"])
        if KEY+"recovery" in st.session_state:
            st.warning("Bitte den persönlichen Wiederanmeldecode sicher speichern. Er wird nur hier angezeigt.")
            st.code(st.session_state[KEY+"recovery"])
            if st.button("Code gespeichert"):
                st.session_state.pop(KEY+"recovery",None); st.rerun()
        if st.button("Abmelden"):
            for k in list(st.session_state.keys()):
                if k.startswith(KEY):
                    del st.session_state[k]
            st.rerun()
        history=attempts(player)
        aid=st.session_state.get(KEY+"attempt")
        if aid:
            attempt=next((a for a in history if a["id"]==aid),None)
            if attempt:
                run_attempt(attempt,items,bank_hash,player,history)
                return
            st.session_state.pop(KEY+"attempt",None)
        st.subheader("Test auswählen")
        mode=st.radio("Modus",["practice","ranked"],format_func=lambda x:"Üben (Feedback sofort)" if x=="practice" else "Wettbewerb (Feedback am Ende)")
        ongoing=next((a for a in reversed(history) if a["mode"]==mode and not a["finished_at"] and a["bank_hash"]==bank_hash and a["version"]==version and (mode=="practice" or a["round_id"]==round_id)),None)
        used_round=any(a["mode"]=="ranked" and a["round_id"]==round_id for a in history)
        if ongoing and st.button("Offenen Test fortsetzen"):
            st.session_state[KEY+"attempt"]=ongoing["id"]; st.rerun()
        if not ongoing and not (mode=="ranked" and used_round):
            if st.button("Neuen Test starten",type="primary"):
                seen=previous_items(history)
                if mode=="ranked" and any(sum(i["lecture"]==v and i["item_id"] not in seen for i in items)<2 for v in range(1,11)):
                    st.warning("Nicht genügend bisher unbekannte Items pro Vorlesung für einen fairen Wettbewerb. Neue Items sind nötig.")
                else:
                    aid=new_id()
                    db("tt_cat_attempts","POST",{"id":aid,"player_id":player["id"],"mode":mode,"version":version,
                        "bank_hash":bank_hash,"round_id":round_id},minimal=True)
                    st.session_state[KEY+"attempt"]=aid; st.rerun()
        elif mode=="ranked" and used_round and not ongoing:
            st.info("Du hast diese Wettbewerbsrunde bereits absolviert.")
        ranking(version,round_id,bank_hash,player)
        render_admin(items,bank_hash)
    except Exception:
        # Do not show credentials, database details, or exception payloads to students.
        st.error("Der Testdienst ist momentan nicht verfügbar. Bitte erneut versuchen; gespeicherte Antworten bleiben erhalten.")
