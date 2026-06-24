
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from urllib.parse import quote_plus
import yfinance as yf
import feedparser

st.set_page_config(page_title="Pro Event Guardrail Bot", layout="wide")
JOURNAL_PATH = Path("trading_journal.csv")

WATCHLISTS = {
    "Deutschland/Europa Nebenwerte": {
        "SFC Energy":"F3C.DE","PVA TePla":"TPE.DE","Kontron":"KTN.DE","Süss MicroTec":"SMHN.DE",
        "Aixtron":"AIXA.DE","Jenoptik":"JEN.DE","Hensoldt":"HAG.DE","Deutz":"DEZ.DE",
        "Verbio":"VBK.DE","Varta":"VAR1.DE","Knaus Tabbert":"KTA.DE","Hypoport":"HYQ.DE",
        "Eckert & Ziegler":"EUZ.DE","Formycon":"FYB.DE","Evotec":"EVT.DE"},
    "Event/Spezialthemen USA": {
        "Rocket Lab":"RKLB","Archer Aviation":"ACHR","Joby Aviation":"JOBY","SoundHound AI":"SOUN",
        "BigBear.ai":"BBAI","IonQ":"IONQ","Rigetti":"RGTI","Recursion Pharma":"RXRX",
        "Intellia Therapeutics":"NTLA","Plug Power":"PLUG","Bloom Energy":"BE"},
    "Energie/Wasserstoff Europa": {"Nel ASA":"NEL.OL","ITM Power":"ITM.L","Ceres Power":"CWR.L","Hexagon Purus":"HPUR.OL","PowerCell Sweden":"PCELL.ST"}
}
POSITIVE_EVENT_KEYWORDS = ["auftrag","contract","order","partnership","kooperation","approval","zulassung","upgrade","guidance raised","raises guidance","förderung","subsidy","breakthrough","record revenue","strong demand","takeover","übernahme","merger","acquisition"]
RISK_KEYWORDS = ["insolvency","insolvenz","delisting","kapitalerhöhung","share offering","profit warning","gewinnwarnung","short seller","fraud","lawsuit","recall","bankruptcy","trading halt","dilution","verwässerung","going concern"]

def money(x): return f"{x:,.2f} €".replace(",","X").replace(".",",").replace("X",".")
@st.cache_data(ttl=300)
def load_prices(ticker, period="1y"):
    df=yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns,pd.MultiIndex): df.columns=[c[0] for c in df.columns]
    return df.dropna()
@st.cache_data(ttl=900)
def fetch_news(name,ticker,max_items=12):
    q=f'"{name}" OR "{ticker}" Aktie Börse Auftrag Übernahme Zulassung Quartalszahlen guidance'
    url=f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=de&gl=DE&ceid=DE:de"
    feed=feedparser.parse(url); rows=[]
    for e in feed.entries[:max_items]:
        title=e.get("title",""); summary=e.get("summary",""); text=f"{title} {summary}".lower()
        pos=sorted({k for k in POSITIVE_EVENT_KEYWORDS if k in text}); risk=sorted({k for k in RISK_KEYWORDS if k in text})
        rows.append({"Titel":title,"Datum":e.get("published",""),"Positive Events":", ".join(pos),"Risikowörter":", ".join(risk),"Link":e.get("link",""),"EventScore":min(100,len(pos)*22),"RisikoScore":min(100,len(risk)*35)})
    return pd.DataFrame(rows)
def indicators(df):
    out=df.copy(); out["SMA10"]=out["Close"].rolling(10).mean(); out["SMA20"]=out["Close"].rolling(20).mean(); out["SMA50"]=out["Close"].rolling(50).mean()
    prev=out["Close"].shift(1); tr=pd.concat([(out["High"]-out["Low"]),(out["High"]-prev).abs(),(out["Low"]-prev).abs()],axis=1).max(axis=1)
    out["ATR14"]=tr.rolling(14).mean(); out["Vol20"]=out["Volume"].rolling(20).mean(); out["Ret1"]=out["Close"].pct_change(1); out["Ret5"]=out["Close"].pct_change(5); out["High20"]=out["High"].rolling(20).max(); out["Low20"]=out["Low"].rolling(20).min(); return out

def calc_position(capital,max_position_pct,risk_per_trade,entry,stop,target,fee_buffer_pct,spread_buffer_pct):
    buffered_entry=entry*(1+spread_buffer_pct+fee_buffer_pct); buffered_stop=stop*(1-spread_buffer_pct-fee_buffer_pct); rps=abs(buffered_entry-buffered_stop)
    if buffered_entry<=0 or rps<=0: return 0,0,0,0,0
    shares=np.floor(min(risk_per_trade/rps,(capital*max_position_pct)/buffered_entry)); pos=shares*buffered_entry; loss=shares*rps; gain=shares*abs(target-buffered_entry); rr=gain/loss if loss else 0
    return shares,pos,loss,gain,rr

def score_candidate(row,news,min_volume,allow_extreme_vol,avoid_overheated):
    score=0; reasons=[]; blockers=[]
    close=float(row["Close"]); atr=float(row["ATR14"]); vol=float(row.get("Volume",0)); vol20=float(row.get("Vol20",0)); ret1=float(row.get("Ret1",0)); ret5=float(row.get("Ret5",0)); atr_pct=atr/close if close else 0
    if vol20>=min_volume: score+=18; reasons.append("Liquidität ok")
    else: blockers.append(f"zu wenig Ø-Volumen ({vol20:,.0f})")
    if vol20>0 and vol>1.3*vol20: score+=18; reasons.append("Volumenanstieg")
    if close>row["SMA10"]>row["SMA20"]: score+=18; reasons.append("kurzfristiger Aufwärtstrend")
    elif close<row["SMA20"]: blockers.append("unter SMA20")
    if close>=0.97*row["High20"]: score+=12; reasons.append("nahe 20-Tage-Hoch")
    if 0.02<=atr_pct<=0.09: score+=15; reasons.append(f"handelbare Event-Volatilität ({atr_pct:.1%})")
    elif atr_pct>0.12 and not allow_extreme_vol: blockers.append(f"extreme Volatilität ({atr_pct:.1%})")
    if avoid_overheated and (ret1>0.18 or ret5>0.40): blockers.append("überhitzt nach starkem Lauf")
    elif ret5>0.03: score+=8; reasons.append("positives 5-Tage-Momentum")
    if not news.empty:
        e=int(news["EventScore"].max()); r=int(news["RisikoScore"].max())
        if e>=22: score+=min(25,e); reasons.append("Event-News gefunden")
        if r>=35: score-=min(45,r); blockers.append("harte Risikonews gefunden")
    return max(0,min(100,int(score))),reasons,blockers

def backtest(df,min_score=65):
    ind=indicators(df).dropna().copy(); trades=[]
    for i in range(60,len(ind)-2):
        row=ind.iloc[i]; s,reasons,blockers=score_candidate(row,pd.DataFrame(),100000,False,True)
        if s>=min_score and not blockers:
            entry=ind.iloc[i+1]["Open"]; atr=row["ATR14"]; stop=entry-0.8*atr; target=entry+1.8*atr; nxt=ind.iloc[i+1]
            pnl=nxt["Close"]-entry; result="open"
            if nxt["Low"]<=stop: pnl=stop-entry; result="loss"
            elif nxt["High"]>=target: pnl=target-entry; result="win"
            trades.append({"Datum":ind.index[i+1],"Entry":entry,"Stop":stop,"Target":target,"PnL je Aktie":pnl,"Result":result})
    if not trades: return pd.DataFrame(),{"Trades":0,"Winrate":0,"Ø PnL":0}
    t=pd.DataFrame(trades); return t,{"Trades":len(t),"Winrate":(t["PnL je Aktie"]>0).mean(),"Ø PnL":t["PnL je Aktie"].mean()}

def load_journal():
    if JOURNAL_PATH.exists(): return pd.read_csv(JOURNAL_PATH)
    return pd.DataFrame(columns=["Datum","Ticker","Richtung","Einstieg","Stop","Ziel","Stückzahl","Risiko","Chance","Setup","Status","Notiz"])
def save_journal(row):
    df=load_journal(); pd.concat([df,pd.DataFrame([row])],ignore_index=True).to_csv(JOURNAL_PATH,index=False)

st.title("Pro Event Guardrail Bot")
st.caption("Manueller Scanner mit Event-Score, Backtest, Spread-/Gebührenpuffer und Risiko-Blockern.")
with st.sidebar:
    st.header("Setup"); selected_lists=st.multiselect("Watchlists",list(WATCHLISTS.keys()),default=list(WATCHLISTS.keys())); custom=st.text_area("Eigene Ticker, ein Yahoo-Ticker pro Zeile")
    st.header("Risiko"); capital=st.number_input("Kontokapital (€)",min_value=100.0,value=1000.0,step=50.0); daily_stop=st.number_input("Max. Tagesverlust (€)",min_value=10.0,value=150.0,step=10.0); risk_per_trade=st.number_input("Max. Risiko pro Trade (€)",min_value=5.0,value=75.0,step=5.0); max_trades=st.number_input("Max. Trades pro Tag",1,10,2); max_position_pct=st.slider("Max. Kapitalbindung pro Position",0.05,1.0,0.35,0.05); min_volume=st.number_input("Min. Ø Tagesvolumen",min_value=0,value=100000,step=25000); min_score=st.slider("Mindestscore",40,95,70,5); spread_buffer_pct=st.slider("Spread-Puffer",0.0,0.05,0.01,0.005); fee_buffer_pct=st.slider("Gebühren-/Slippage-Puffer",0.0,0.03,0.005,0.005); allow_extreme_vol=st.checkbox("Extreme Volatilität erlauben",False); avoid_overheated=st.checkbox("Überhitzte Bewegungen blockieren",True); run=st.button("Pro-Check starten",type="primary")
st.warning("Auch diese Pro-Version kann keine Gewinne garantieren. Sie ist ein Vorfilter und Risikorechner, kein sicherer Trading-Automat.")
watchlist={}
for l in selected_lists: watchlist.update(WATCHLISTS[l])
if custom.strip():
    for line in custom.splitlines():
        t=line.strip()
        if t: watchlist[t]=t

tab1,tab2,tab3,tab4=st.tabs(["Pro-Check","Backtest","Positionsrechner","Journal"])
with tab1:
    st.subheader("Kandidaten")
    if run:
        rows=[]; news_store={}
        for name,ticker in watchlist.items():
            try:
                df=load_prices(ticker)
                if len(df)<80: continue
                latest=indicators(df).dropna().iloc[-1]; news=fetch_news(name,ticker); score,reasons,blockers=score_candidate(latest,news,min_volume,allow_extreme_vol,avoid_overheated)
                close=float(latest["Close"]); atr=float(latest["ATR14"]); stop=close-0.8*atr; target=close+1.8*atr
                shares,pos,loss,gain,rr=calc_position(capital,max_position_pct,risk_per_trade,close,stop,target,fee_buffer_pct,spread_buffer_pct)
                status="OK prüfen" if score>=min_score and not blockers and shares>=1 and rr>=1.5 else "BLOCK"
                rows.append({"Name":name,"Ticker":ticker,"Status":status,"Score":score,"Kurs":round(close,3),"Stop":round(stop,3),"Ziel":round(target,3),"Stückzahl":int(shares),"Einsatz ca.":round(pos,2),"Risiko €":round(loss,2),"Chance €":round(gain,2),"CRV":round(rr,2),"EventNews":int(news["EventScore"].max()) if not news.empty else 0,"RisikoNews":int(news["RisikoScore"].max()) if not news.empty else 0,"Warum interessant":" | ".join(reasons),"Blocker":" | ".join(blockers)})
                news_store[ticker]=news
            except Exception as e: rows.append({"Name":name,"Ticker":ticker,"Status":f"Fehler: {e}","Score":0})
        res=pd.DataFrame(rows).sort_values(["Status","Score"],ascending=[False,False]); st.dataframe(res,use_container_width=True)
        ok=res[res["Status"].eq("OK prüfen")].head(int(max_trades)); c1,c2=st.columns(2); c1.metric("Risiko Auswahl",money(ok["Risiko €"].sum() if not ok.empty else 0)); c2.metric("Chance Auswahl",money(ok["Chance €"].sum() if not ok.empty else 0)); st.download_button("Kandidaten als CSV",res.to_csv(index=False),"pro_candidates.csv","text/csv")
        if not ok.empty:
            st.subheader("News der besten Kandidaten")
            for _,r in ok.iterrows(): st.markdown(f"### {r['Name']} ({r['Ticker']})"); st.dataframe(news_store.get(r["Ticker"],pd.DataFrame()),use_container_width=True)
        else: st.info("Heute kein sauberer Kandidat nach den Regeln.")
    else: st.info("Links Pro-Check starten.")
with tab2:
    st.subheader("Einfacher 1-Jahres-Backtest"); bt_ticker=st.text_input("Ticker für Backtest",value="F3C.DE")
    if st.button("Backtest starten"):
        trades,stats=backtest(load_prices(bt_ticker,"1y"),min_score); c1,c2,c3=st.columns(3); c1.metric("Trades",stats["Trades"]); c2.metric("Winrate",f"{stats['Winrate']:.1%}"); c3.metric("Ø PnL je Aktie",f"{stats['Ø PnL']:.3f}"); st.dataframe(trades,use_container_width=True)
        if stats["Trades"]<10: st.warning("Wenig Backtest-Trades. Ergebnis ist statistisch schwach.")
with tab3:
    st.subheader("Positionsrechner"); col1,col2,col3=st.columns(3); entry=col1.number_input("Einstieg",min_value=0.0001,value=10.0); stop=col2.number_input("Stop",min_value=0.0001,value=9.4); target=col3.number_input("Ziel",min_value=0.0001,value=11.2); shares,pos,loss,gain,rr=calc_position(capital,max_position_pct,risk_per_trade,entry,stop,target,fee_buffer_pct,spread_buffer_pct); c1,c2,c3,c4,c5=st.columns(5); c1.metric("Stückzahl",int(shares)); c2.metric("Einsatz",money(pos)); c3.metric("Risiko",money(loss)); c4.metric("Chance",money(gain)); c5.metric("CRV",f"{rr:.2f}")
with tab4:
    st.subheader("Journal")
    with st.form("j"):
        t=st.text_input("Ticker"); direction=st.selectbox("Richtung",["Long","Short","Kein Trade"]); entry=st.number_input("Einstieg Journal",min_value=0.0,value=0.0); stop=st.number_input("Stop Journal",min_value=0.0,value=0.0); target=st.number_input("Ziel Journal",min_value=0.0,value=0.0); shares=st.number_input("Stückzahl Journal",min_value=0,value=0); setup=st.text_input("Setup"); status=st.selectbox("Status",["geplant","ausgeführt","gewonnen","verloren","abgebrochen"]); note=st.text_area("Notiz")
        if st.form_submit_button("Speichern"): save_journal({"Datum":datetime.now().isoformat(timespec="seconds"),"Ticker":t,"Richtung":direction,"Einstieg":entry,"Stop":stop,"Ziel":target,"Stückzahl":shares,"Risiko":abs(entry-stop)*shares,"Chance":abs(target-entry)*shares,"Setup":setup,"Status":status,"Notiz":note}); st.success("Gespeichert.")
    journal=load_journal(); st.dataframe(journal,use_container_width=True); st.download_button("Journal CSV",journal.to_csv(index=False),"trading_journal.csv","text/csv")
